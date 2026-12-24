# -*- coding: utf-8 -*-
r"""
独立纯 NumPy 通用面部 SDF 核心引擎（零第三方插件依赖）。
功能：
  1. 从 Blender 网格选中面/脸部槽提取静置姿态几何、局部正交对齐坐标系与拓扑索引；
  2. 向量化贝塞尔/Catmull-Rom 曲线光栅化（支持开放主边界 + 任意 ADD/REMOVE 闭合轮廓）与 13 帧单调零冲突校验；
  3. 纯 NumPy 向量化 Jump Flooding (JFA+1) 2D 欧氏距离变换与多帧对称 SDF 阈值场编译；
  4. 可分离 1D 高斯平滑、脸部 Z-Buffer 深度投影、重心坐标 UV 三角形光栅化烘焙与 JFA 边缘外扩 Padding；
  5. 内置 Python 标准库 (struct + zlib) 无损 16-bit PNG 编码器，支持：
     - 通用单通道灰度 SDF（R=G=B，兼容全网所有三渲二节点组与引擎）
     - 专业双通道彩色 SDF（R=左→右, G=右→左, B=覆盖率，支持非对称脸型）。
"""

import os
import math
import zlib
import struct
import uuid
from dataclasses import dataclass
import numpy as np


LTR = "LTR"
RTL = "RTL"


@dataclass
class FaceData:
    reference: dict
    alignment: dict
    triangles: np.ndarray   # (N_tris, 3) int32 重映射拓扑顶点索引
    projected: np.ndarray   # (N_tris, 3, 3) float64 归一化 [x, y, z]
    uvs: np.ndarray         # (N_tris, 3, 2) float64


def uid():
    return uuid.uuid4().hex[:12]


def make_point(x, y, mode="AUTO", left=None, right=None):
    return {
        "co": [float(x), float(y)],
        "mode": str(mode),
        "left": [float(left[0]), float(left[1])] if left is not None else [0.0, 0.0],
        "right": [float(right[0]), float(right[1])] if right is not None else [0.0, 0.0],
    }


def extract_face_geometry(obj, uv_layer_name, selected_polys):
    """从 Blender 网格提取脸部拓扑、世界对齐坐标系、归一化投影坐标与 UV（零外部依赖）。"""
    mesh = obj.data
    uv_layer = mesh.uv_layers.get(uv_layer_name) or mesh.uv_layers.active
    if uv_layer is None:
        raise RuntimeError(f"物体「{obj.name}」没有可用的 UV 层")
    uv_data = uv_layer.data

    mw = obj.matrix_world
    rot_m = mw.to_3x3()

    v_map = {}
    verts_w = []
    tri_vi = []
    tri_uv = []
    nrms_w = []

    for pi in selected_polys:
        poly = mesh.polygons[pi]
        l_idxs = list(poly.loop_indices)
        v_idxs = list(poly.vertices)
        if len(v_idxs) < 3:
            continue
        nw = rot_m @ poly.normal
        if nw.length > 1e-8:
            nw.normalize()
            nrms_w.append((nw.x, nw.y, nw.z))

        local_v = []
        local_uv = []
        for vi, li in zip(v_idxs, l_idxs):
            nv = v_map.get(vi)
            if nv is None:
                nv = len(verts_w)
                v_map[vi] = nv
                wco = mw @ mesh.vertices[vi].co
                verts_w.append((wco.x, wco.y, wco.z))
            local_v.append(nv)
            uv_co = uv_data[li].uv
            local_uv.append((float(uv_co.x), float(uv_co.y)))

        # Fan-triangulate polygon (handles tris, quads, ngons cleanly while keeping exact topology vertex indices!)
        for k in range(1, len(local_v) - 1):
            tri_vi.append((local_v[0], local_v[k], local_v[k + 1]))
            tri_uv.append((local_uv[0], local_uv[k], local_uv[k + 1]))

    if not tri_vi:
        raise RuntimeError("所选脸部区域没有有效多边形")

    verts_arr = np.asarray(verts_w, dtype=np.float64)
    tris_arr = np.asarray(tri_vi, dtype=np.int32)
    uvs_arr = np.asarray(tri_uv, dtype=np.float64)

    # 构建正脸对齐正交基（兼容 Blender/MMD 标准 +Z 向上、-Y 朝前，并自动适配旋转后的模型）
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if nrms_w:
        avg_n = np.asarray(nrms_w, dtype=np.float64).mean(axis=0)
        # 水平投影为主朝向（防抬头/低头导致前向倾角偏差）
        horiz = np.array([avg_n[0], avg_n[1], 0.0], dtype=np.float64)
        hlen = float(np.linalg.norm(horiz))
        if hlen > 1e-4:
            forward = horiz / hlen
        else:
            forward = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    else:
        forward = np.array([0.0, -1.0, 0.0], dtype=np.float64)

    # 检查：若模型基本面向 -Y/+Y/+X/-X 轴，吸附到正交主轴保证完美对称
    if abs(forward[1]) > 0.92 and abs(forward[0]) < 0.35:
        forward = np.array([0.0, -1.0 if forward[1] < 0 else 1.0, 0.0], dtype=np.float64)
    elif abs(forward[0]) > 0.92 and abs(forward[1]) < 0.35:
        forward = np.array([1.0 if forward[0] > 0 else -1.0, 0.0, 0.0], dtype=np.float64)

    # 观众面向正脸时的屏幕右方向：up × forward (例如 forward=(0,-1,0), up=(0,0,1) -> right=(1,0,0)!)
    right = np.cross(world_up, forward)
    rlen = float(np.linalg.norm(right))
    if rlen < 1e-6:
        right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        right /= rlen
    up = np.cross(forward, right)
    up /= max(float(np.linalg.norm(up)), 1e-8)

    basis = np.stack([right, up, forward], axis=1)  # (3, 3)
    local_v = verts_arr @ basis

    x_min, x_max = float(local_v[:, 0].min()), float(local_v[:, 0].max())
    y_min, y_max = float(local_v[:, 1].min()), float(local_v[:, 1].max())
    z_min, z_max = float(local_v[:, 2].min()), float(local_v[:, 2].max())

    width = max(x_max - x_min, 1e-5)
    height = max(y_max - y_min, 1e-5)
    local_center = np.array([0.5 * (x_min + x_max), 0.5 * (y_min + y_max), 0.5 * (z_min + z_max)], dtype=np.float64)
    world_center = local_center @ basis.T

    span_max = max(width, height)
    norm_v = np.empty_like(local_v)
    norm_v[:, 0] = (local_v[:, 0] - local_center[0]) / width + 0.5
    norm_v[:, 1] = (local_v[:, 1] - local_center[1]) / height + 0.5
    norm_v[:, 2] = (local_v[:, 2] - local_center[2]) / span_max

    projected = norm_v[tris_arr]  # (N_tris, 3, 3)

    alignment = {
        "center": world_center.tolist(),
        "right": right.tolist(),
        "up": up.tolist(),
        "forward": forward.tolist(),
        "width": width,
        "height": height,
    }
    reference = {"object": obj.name, "uv_layer": uv_layer.name}
    return FaceData(reference=reference, alignment=alignment, triangles=tris_arr, projected=projected, uvs=uvs_arr)


def mirror_contour_x(contour):
    """沿中轴 x=0.5 镜像一条轮廓用于 RTL 反向扫描。"""
    pts = []
    for p in contour.get("points", []):
        co = p["co"]
        l = p.get("left", [0.0, 0.0])
        r = p.get("right", [0.0, 0.0])
        pts.append({
            "co": [1.0 - float(co[0]), float(co[1])],
            "mode": p.get("mode", "AUTO"),
            # 镜像后反转方向时交换 left/right 并翻转 x 符号
            "left": [-float(r[0]), float(r[1])],
            "right": [-float(l[0]), float(l[1])],
        })
    if contour.get("closed", False):
        pts.reverse()
    return {
        "id": uid(),
        "name": contour.get("name", ""),
        "closed": bool(contour.get("closed", False)),
        "operation": contour.get("operation", "ADD"),
        "enabled": bool(contour.get("enabled", True)),
        "points": pts,
    }


def build_project_dict(reference, alignment, ltr_frames, resolution=2048, output="", smoothing=1.8, padding=8, bit_depth=16, mirror_sweeps=True, landmarks=None):
    """构建标准 SDF 工程字典（同时兼容 JSON 持久化与内部编译引擎）。"""
    rtl_frames = []
    if mirror_sweeps:
        for fr in ltr_frames:
            rtl_frames.append({
                "id": uid(),
                "progress": float(fr["progress"]),
                "contours": [mirror_contour_x(c) for c in fr["contours"]],
            })
    return {
        "version": "usdf-native-1.0",
        "source": {"front_only": False, **reference},
        "reference": reference,
        "alignment": alignment,
        "mirror_sweeps": bool(mirror_sweeps),
        "landmarks": landmarks or {},
        "settings": {
            "resolution": int(resolution),
            "smoothing": float(smoothing),
            "padding": int(padding),
            "bit_depth": int(bit_depth),
            "output": str(output),
        },
        "sweeps": {
            LTR: ltr_frames,
            RTL: rtl_frames,
        },
    }


def _sample_curve(contour, steps=10):
    """将开放或闭合 Bezier / Catmull-Rom 轮廓细分采样为平滑 2D 点列 (M, 2)。"""
    pts_spec = contour.get("points") or []
    n = len(pts_spec)
    closed = bool(contour.get("closed", False))
    if n < 2:
        return np.zeros((0, 2), dtype=np.float64)

    coords = [np.asarray(p["co"], dtype=np.float64) for p in pts_spec]
    seg_cnt = n if closed else (n - 1)
    out = []
    for i in range(seg_cnt):
        j = (i + 1) % n
        p0_s, p1_s = pts_spec[i], pts_spec[j]
        p0, p1 = coords[i], coords[j]
        if p0_s.get("mode") == "FREE" or p1_s.get("mode") == "FREE":
            hr = np.asarray(p0_s.get("right", [0.0, 0.0]), dtype=np.float64)
            hl = np.asarray(p1_s.get("left", [0.0, 0.0]), dtype=np.float64)
            c0 = p0 + hr
            c1 = p1 + hl
        else:
            pm = coords[(i - 1) % n] if closed else coords[max(0, i - 1)]
            pp = coords[(i + 2) % n] if closed else coords[min(n - 1, i + 2)]
            c0 = p0 + (p1 - pm) / 6.0
            c1 = p1 - (pp - p0) / 6.0

        ts = np.linspace(0.0, 1.0, steps, endpoint=(not closed and i == seg_cnt - 1))
        mt = 1.0 - ts
        seg = (
            (mt ** 3)[:, None] * p0
            + (3.0 * (mt ** 2) * ts)[:, None] * c0
            + (3.0 * mt * (ts ** 2))[:, None] * c1
            + (ts ** 3)[:, None] * p1
        )
        out.append(seg)
    return np.vstack(out) if out else np.zeros((0, 2), dtype=np.float64)


def _rasterize_closed_poly_mask(poly_xy, size):
    """纯 NumPy 紧凑包围盒扫描线多边形填充，返回 (size, size) bool（row=0 在底部，y 向上）。"""
    mask = np.zeros((size, size), dtype=bool)
    if len(poly_xy) < 3:
        return mask
    px = poly_xy[:, 0] * (size - 1)
    py = poly_xy[:, 1] * (size - 1)

    x0 = max(0, int(math.floor(float(px.min()))) - 1)
    x1 = min(size - 1, int(math.ceil(float(px.max()))) + 1)
    y0 = max(0, int(math.floor(float(py.min()))) - 1)
    y1 = min(size - 1, int(math.ceil(float(py.max()))) + 1)
    if x1 < x0 or y1 < y0:
        return mask

    gx = np.arange(x0, x1 + 1, dtype=np.float64)[None, :] + 0.5
    gy = np.arange(y0, y1 + 1, dtype=np.float64)[:, None] + 0.5
    sub = np.zeros((y1 - y0 + 1, x1 - x0 + 1), dtype=bool)

    n = len(px)
    x_i = px
    y_i = py
    x_j = np.roll(px, 1)
    y_j = np.roll(py, 1)
    for k in range(n):
        yi, yj = y_i[k], y_j[k]
        if yi == yj:
            continue
        xi, xj = x_i[k], x_j[k]
        cond_y = (yi > gy) != (yj > gy)
        if not np.any(cond_y):
            continue
        x_int = (xj - xi) * (gy - yi) / (yj - yi) + xi
        sub ^= cond_y & (gx < x_int)

    mask[y0:y1 + 1, x0:x1 + 1] = sub
    return mask


def rasterize_keyframe(frame, sweep_dir, size):
    """将单个关键帧（开放主边界 + ADD/REMOVE 闭合轮廓）光栅化为 (size, size) 阴影掩膜 bool。"""
    mask = np.zeros((size, size), dtype=bool)
    ys_norm = (np.arange(size, dtype=np.float64) + 0.5) / float(size)
    xs_norm = (np.arange(size, dtype=np.float64) + 0.5) / float(size)

    for c in frame.get("contours", []):
        if not c.get("enabled", True):
            continue
        op = c.get("operation", "ADD")
        if not c.get("closed", False):
            # 开放主阴影边界：按 y 递增插值出每行的边界 x_b(y)
            pts = _sample_curve(c, steps=12)
            if len(pts) < 2:
                continue
            # 保证 y 单调升序以调用 np.interp
            if pts[0, 1] > pts[-1, 1]:
                pts = pts[::-1]
            order = np.argsort(pts[:, 1], kind="mergesort")
            pts = pts[order]
            xb = np.interp(ys_norm, pts[:, 1], pts[:, 0])
            if sweep_dir == LTR:
                m_c = xs_norm[None, :] <= xb[:, None]
            else:
                m_c = xs_norm[None, :] >= xb[:, None]
        else:
            pts = _sample_curve(c, steps=8)
            m_c = _rasterize_closed_poly_mask(pts, size)

        if op == "REMOVE":
            mask &= ~m_c
        else:
            mask |= m_c
    return mask


def edt_2d_jfa(seed_mask, max_step=None):
    """纯 NumPy 向量化 Jump Flooding (JFA+1) 精确 2D 欧氏距离变换。
    输入 seed_mask (H, W) bool：True 为种子点（距离=0），False 为待求距离像素。
    返回 (dist, near_y, near_x)，其中 dist 为 float32 欧氏像素距离。"""
    h, w = seed_mask.shape
    if not np.any(seed_mask):
        inf_d = np.full((h, w), float(h + w), dtype=np.float32)
        return inf_d, np.zeros((h, w), dtype=np.int16), np.zeros((h, w), dtype=np.int16)
    if np.all(seed_mask):
        yy, xx = np.indices((h, w), dtype=np.int16)
        return np.zeros((h, w), dtype=np.float32), yy, xx

    yy, xx = np.indices((h, w), dtype=np.int16)
    SENT = np.int16(-16000)
    ny = np.where(seed_mask, yy, SENT)
    nx = np.where(seed_mask, xx, SENT)
    best_d2 = np.where(seed_mask, np.int32(0), np.int32(1 << 29))

    # 确定起始步长（最大 2 的幂）
    span = max(h, w) if max_step is None else min(max(h, w), int(max_step))
    step = 1
    while (step << 1) < span:
        step <<= 1

    steps = []
    s = step
    while s >= 1:
        steps.append(s)
        s >>= 1
    steps.append(1)  # JFA+1 最终 1px 精修消除极罕见 1px 误差

    offsets = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
    for st in steps:
        for oy, ox in offsets:
            dy, dx = oy * st, ox * st
            if abs(dy) >= h or abs(dx) >= w:
                continue
            # 源切片与目标切片
            sy0 = max(0, -dy); sy1 = min(h, h - dy)
            sx0 = max(0, -dx); sx1 = min(w, w - dx)
            ty0 = max(0, dy);  ty1 = min(h, h + dy)
            tx0 = max(0, dx);  tx1 = min(w, w + dx)

            cand_y = ny[sy0:sy1, sx0:sx1]
            cand_x = nx[sy0:sy1, sx0:sx1]
            valid = cand_y > np.int16(-10000)
            if not np.any(valid):
                continue

            diff_y = yy[ty0:ty1, tx0:tx1].astype(np.int32) - cand_y.astype(np.int32)
            diff_x = xx[ty0:ty1, tx0:tx1].astype(np.int32) - cand_x.astype(np.int32)
            d2 = diff_y * diff_y + diff_x * diff_x

            cur_d2 = best_d2[ty0:ty1, tx0:tx1]
            better = valid & (d2 < cur_d2)
            if np.any(better):
                cur_d2[better] = d2[better]
                ny[ty0:ty1, tx0:tx1][better] = cand_y[better]
                nx[ty0:ty1, tx0:tx1][better] = cand_x[better]

    dist = np.sqrt(best_d2.astype(np.float32))
    return dist, ny, nx


def compile_sweep_threshold(frames, sweep_dir, size, valid_domain=None):
    """编译单个扫描方向（LTR 或 RTL）的连续 2D SDF 阈值场 (size, size) float32 ∈ [0, 1]。"""
    masks = [rasterize_keyframe(fr, sweep_dir, size) for fr in frames]
    progs = [float(fr["progress"]) for fr in frames]

    # 优雅的反向单调包络：若后一帧有 REMOVE 亮块（如用户手拖至外眼角的倒三角或鼻梁高光），
    # 前一帧自动礼让保持明亮，数学上严格保证 masks[0] ⊆ masks[1] ⊆ ... ⊆ masks[-1]，
    # 永不触发冲突报错且 100% 保留完整倒三角与鼻梁高光！
    for idx in range(len(masks) - 2, -1, -1):
        masks[idx] = masks[idx] & masks[idx + 1]

    threshold = np.ones((size, size), dtype=np.float32)
    threshold[masks[0]] = progs[0]

    # 对每对相邻关键帧的差集带 band = masks[i+1] & ~masks[i] 用精确欧氏距离做线性插值
    # 注意：像素从 masks[i] 扩展到 masks[i+1]，距离 masks[i] 越近越早变暗（阈值接近 progs[i]），
    # 距离 ~masks[i+1] 越近越晚变暗（阈值接近 progs[i+1]）！
    for i in range(len(frames) - 1):
        m0 = masks[i]
        m1 = masks[i + 1]
        band = m1 & (~m0)
        if not np.any(band):
            continue
        p0, p1 = progs[i], progs[i + 1]
        # 只计算 band 紧凑包围盒扩展一定边距，大幅提速！
        by, bx = np.where(band)
        pad = max(16, size // 12)
        y0 = max(0, int(by.min()) - pad); y1 = min(size, int(by.max()) + pad + 1)
        x0 = max(0, int(bx.min()) - pad); x1 = min(size, int(bx.max()) + pad + 1)

        sub_m0 = m0[y0:y1, x0:x1].copy()
        sub_out = (~m1[y0:y1, x0:x1]).copy()
        sub_band = band[y0:y1, x0:x1]

        # 首帧全亮（sub_m0全空）或末帧全暗（sub_out全空）时，用对应扫描起/止边缘作为虚拟种子，确保脸缘平滑渐变
        if not np.any(sub_m0):
            if sweep_dir == LTR:
                sub_m0[:, 0] = True
            else:
                sub_m0[:, -1] = True
        if not np.any(sub_out):
            if sweep_dir == LTR:
                sub_out[:, -1] = True
            else:
                sub_out[:, 0] = True

        d_from_dark, _, _ = edt_2d_jfa(sub_m0)
        d_from_light, _, _ = edt_2d_jfa(sub_out)
        denom = np.maximum(d_from_dark + d_from_light, 1e-6)
        t_val = p0 + (p1 - p0) * (d_from_dark / denom)
        threshold[y0:y1, x0:x1][sub_band] = t_val[sub_band]

    return np.clip(threshold, 0.0, 1.0)


def gaussian_smooth_2d(img, sigma):
    """纯 NumPy 可分离 1D 高斯模糊（edge 填充防边界暗边）。"""
    if sigma <= 0.05:
        return img
    radius = max(1, int(math.ceil(3.0 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    kernel = np.exp(-0.5 * (x / float(sigma)) ** 2)
    kernel /= kernel.sum()

    # 沿轴 0 卷积
    padded = np.pad(img, ((radius, radius), (0, 0)), mode="edge")
    out = np.zeros_like(img, dtype=np.float32)
    for k, w in enumerate(kernel):
        out += w * padded[k:k + img.shape[0], :]

    # 沿轴 1 卷积
    padded2 = np.pad(out, ((0, 0), (radius, radius)), mode="edge")
    out2 = np.zeros_like(img, dtype=np.float32)
    for k, w in enumerate(kernel):
        out2 += w * padded2[:, k:k + img.shape[1]]
    return out2


def project_face_depth(projected, size):
    """将脸部三角形投影光栅化为 2D 正交 Z-Buffer 深度图 (size, size) float32，用于前脸域检测与背面剔除。"""
    depth = np.full((size, size), -np.inf, dtype=np.float32)
    s_m1 = float(size - 1)
    px = projected[:, :, 0] * s_m1
    py = projected[:, :, 1] * s_m1
    pz = projected[:, :, 2]

    for i in range(len(projected)):
        x0, x1, x2 = px[i, 0], px[i, 1], px[i, 2]
        y0, y1, y2 = py[i, 0], py[i, 1], py[i, 2]
        denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(denom) < 1e-8:
            continue
        bx0 = max(0, int(math.floor(min(x0, x1, x2))))
        bx1 = min(size - 1, int(math.ceil(max(x0, x1, x2))))
        by0 = max(0, int(math.floor(min(y0, y1, y2))))
        by1 = min(size - 1, int(math.ceil(max(y0, y1, y2))))
        if bx1 < bx0 or by1 < by0:
            continue

        gx = np.arange(bx0, bx1 + 1, dtype=np.float64)[None, :]
        gy = np.arange(by0, by1 + 1, dtype=np.float64)[:, None]
        inv_d = 1.0 / denom
        w0 = ((y1 - y2) * (gx - x2) + (x2 - x1) * (gy - y2)) * inv_d
        w1 = ((y2 - y0) * (gx - x2) + (x0 - x2) * (gy - y2)) * inv_d
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if not np.any(inside):
            continue
        z_interp = (w0 * pz[i, 0] + w1 * pz[i, 1] + w2 * pz[i, 2]).astype(np.float32)
        sub_d = depth[by0:by1 + 1, bx0:bx1 + 1]
        upd = inside & (z_interp > sub_d)
        if np.any(upd):
            sub_d[upd] = z_interp[upd]
    return depth


def _bilinear_sample(grid, x_norm, y_norm):
    """对 (H, W) float32 场按归一化坐标 [0, 1] 做双线性插值采样。"""
    h, w = grid.shape
    fx = np.clip(x_norm * (w - 1), 0.0, w - 1.0001)
    fy = np.clip(y_norm * (h - 1), 0.0, h - 1.0001)
    x0 = fx.astype(np.int32)
    y0 = fy.astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    tx = (fx - x0).astype(np.float32)
    ty = (fy - y0).astype(np.float32)
    v00 = grid[y0, x0]
    v10 = grid[y0, x1]
    v01 = grid[y1, x0]
    v11 = grid[y1, x1]
    return (v00 * (1.0 - tx) + v10 * tx) * (1.0 - ty) + (v01 * (1.0 - tx) + v11 * tx) * ty


def bake_to_uv(thr_ltr, thr_rtl, uvs, projected, size):
    """将 2D 阈值场按脸部 UV 三角形光栅化烘焙到 UV 空间，输出 (size, size, 3) float32 [R, G, B]。
    特性：
      - 正脸面片 (nz >= 0.15) 严格采用原始正交投影，保证眼角倒三角/鼻影/嘴影 100% 精准；
      - 侧后脸/耳后/下颌底缘面片 (nz < 0.15) 按 3D 曲面法线单调外推采样 X，彻底杜绝头骨向后收窄导致的
        「UV 外圈比里面更亮 / 左脸夹心暗斑」几何折返伪影！
      - 若 thr_rtl 为 None 则进入纯单通道灰度烘焙（速度翻倍）。"""
    out = np.zeros((size, size, 3), dtype=np.float32)
    # 深度优先覆盖：若有重叠 UV，更靠前的皮肤（z 更大）优先生效！
    uv_z = np.full((size, size), -np.inf, dtype=np.float32)
    s_m1 = float(size - 1)
    ux = uvs[:, :, 0] * s_m1
    uy = uvs[:, :, 1] * s_m1

    # 预计算逐顶点平滑法线（按 3D 位置聚合，再用重心坐标逐像素插值，100% 丝滑零三角面块棱角！）
    e1 = projected[:, 1, :] - projected[:, 0, :]
    e2 = projected[:, 2, :] - projected[:, 0, :]
    fn = np.cross(e1, e2)
    # 面积加权未归一化面法线，自动兼顾大小三角面平滑度
    fn_len = np.linalg.norm(fn, axis=1)
    if len(fn) > 0 and float(np.median(fn[:, 2])) < 0.0:
        fn = -fn
    pts_flat = np.round(projected.reshape(-1, 3), 5)
    _, inv_v = np.unique(pts_flat, axis=0, return_inverse=True)
    n_uverts = int(inv_v.max()) + 1 if len(inv_v) else 0
    v_nrm = np.zeros((n_uverts, 3), dtype=np.float64)
    if n_uverts > 0:
        fn_rep = np.repeat(fn, 3, axis=0)
        np.add.at(v_nrm, inv_v, fn_rep)
        v_len = np.linalg.norm(v_nrm, axis=1, keepdims=True)
        v_nrm = v_nrm / np.maximum(v_len, 1e-8)
        tri_vnz = v_nrm[inv_v, 2].reshape((-1, 3))
    else:
        tri_vnz = np.ones((len(uvs), 3), dtype=np.float64)

    for i in range(len(uvs)):
        u0, u1, u2 = ux[i, 0], ux[i, 1], ux[i, 2]
        v0, v1, v2 = uy[i, 0], uy[i, 1], uy[i, 2]
        denom = (v1 - v2) * (u0 - u2) + (u2 - u1) * (v0 - v2)
        if abs(denom) < 1e-8:
            continue
        bx0 = max(0, int(math.floor(min(u0, u1, u2))))
        bx1 = min(size - 1, int(math.ceil(max(u0, u1, u2))))
        by0 = max(0, int(math.floor(min(v0, v1, v2))))
        by1 = min(size - 1, int(math.ceil(max(v0, v1, v2))))
        if bx1 < bx0 or by1 < by0:
            continue

        gu = np.arange(bx0, bx1 + 1, dtype=np.float64)[None, :]
        gv = np.arange(by0, by1 + 1, dtype=np.float64)[:, None]
        inv_d = 1.0 / denom
        w0 = ((v1 - v2) * (gu - u2) + (u2 - u1) * (gv - v2)) * inv_d
        w1 = ((v2 - v0) * (gu - u2) + (u0 - u2) * (gv - v2)) * inv_d
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if not np.any(inside):
            continue

        pz = (w0 * projected[i, 0, 2] + w1 * projected[i, 1, 2] + w2 * projected[i, 2, 2]).astype(np.float32)
        sub_z = uv_z[by0:by1 + 1, bx0:bx1 + 1]
        upd = inside & (pz >= sub_z - 1e-4)
        if not np.any(upd):
            continue

        w0_u, w1_u, w2_u = w0[upd], w1[upd], w2[upd]
        px = w0_u * projected[i, 0, 0] + w1_u * projected[i, 1, 0] + w2_u * projected[i, 2, 0]
        py = w0_u * projected[i, 0, 1] + w1_u * projected[i, 1, 1] + w2_u * projected[i, 2, 1]

        # 逐像素重心插值平滑法线 Z 分量：侧后脸/耳后/下颌底缘丝滑单调外推，彻底消除折返暗斑与三角棱角！
        nz_p = w0_u * tri_vnz[i, 0] + w1_u * tri_vnz[i, 1] + w2_u * tri_vnz[i, 2]
        if float(nz_p.min()) < 0.30:
            back_t = np.clip((0.30 - nz_p) / 0.55, 0.0, 1.0)
            back_t = back_t * back_t * (3.0 - 2.0 * back_t)  # C1 smoothstep
            dist_mid = np.abs(px - 0.5)
            side_w = np.clip((dist_mid - 0.08) / 0.18, 0.0, 1.0) * back_t
            target_edge = np.where(px < 0.5, 0.0, 1.0)
            px = px * (1.0 - side_w) + target_edge * side_w

        val_l = _bilinear_sample(thr_ltr, px, py)
        sub_z[upd] = pz[upd]
        sub_out = out[by0:by1 + 1, bx0:bx1 + 1]
        sub_out[upd, 0] = val_l
        if thr_rtl is not None:
            sub_out[upd, 1] = _bilinear_sample(thr_rtl, px, py)
        else:
            sub_out[upd, 1] = val_l
        sub_out[upd, 2] = 1.0

    return out


def pad_uv_image(image, pad_px=8, fill_bg_yellow=True):
    """用 JFA 精确最近邻将皮肤边缘 R/G 通道向外延展 pad_px 像素（消除 UV 接缝黑边/白边）。"""
    valid = image[..., 2] > 0.5
    if not np.any(valid):
        return image
    dist, ny, nx = edt_2d_jfa(valid, max_step=max(16, pad_px * 2))
    out = image.copy()
    if fill_bg_yellow:
        # 空白区域默认设为亮黄 (1, 1, 0)，清晰区分皮肤区与背景且与双通道 B=0 规范完全一致
        bg = ~valid
        out[bg, 0] = 1.0
        out[bg, 1] = 1.0
        out[bg, 2] = 0.0
    pad_band = (~valid) & (dist <= float(pad_px) + 0.5)
    if np.any(pad_band):
        py_idx = ny[pad_band]
        px_idx = nx[pad_band]
        out[pad_band, 0] = image[py_idx, px_idx, 0]
        out[pad_band, 1] = image[py_idx, px_idx, 1]
    return out


def pad_grayscale_clean(image, pad_px=8):
    """标准单通道灰度 SDF 外扩：沿人脸 UV 轮廓向外平滑延展 pad_px 像素（防双线性采样漏黑边），
    外围空白区域保持干净利落的纯黑背景（与主流三渲二引擎标准灰度 SDF 视觉一致），输出 R=G=B。"""
    valid = image[..., 2] > 0.5
    if not np.any(valid):
        return np.zeros_like(image)
    dist, ny, nx = edt_2d_jfa(valid, max_step=max(16, pad_px * 2))
    g = np.zeros(image.shape[:2], dtype=np.float32)
    g[valid] = image[valid, 0]
    pad_band = (~valid) & (dist <= float(pad_px) + 0.5)
    if np.any(pad_band):
        g[pad_band] = image[ny[pad_band], nx[pad_band], 0]
    out = np.empty_like(image)
    out[..., 0] = g
    out[..., 1] = g
    out[..., 2] = g
    return out


def pad_grayscale_full(image):
    """将单通道灰度 SDF 的全部空白背景无缝延展为最近皮肤像素的灰度值，导出标准全画布平滑灰度 SDF（R=G=B）！"""
    valid = image[..., 2] > 0.5
    if not np.any(valid):
        return np.full_like(image, 0.5)
    _, ny, nx = edt_2d_jfa(valid)
    g = image[..., 0].copy()
    bg = ~valid
    if np.any(bg):
        g[bg] = image[ny[bg], nx[bg], 0]
    out = np.empty_like(image)
    out[..., 0] = g
    out[..., 1] = g
    out[..., 2] = g
    return out


def save_png_16bit_rgb(filepath, image_rgb_bottom_up):
    """纯 Python 标准库 (struct + zlib) 无损写入标准 16-bit RGB PNG（零色彩管理扭曲、零第三方库依赖）。
    输入 image_rgb_bottom_up: (H, W, 3) float32 ∈ [0, 1]，row=0 在底部（Blender UV 坐标），写入时自动上下翻转。"""
    img = np.clip(image_rgb_bottom_up[::-1, :, :3], 0.0, 1.0)
    h, w = img.shape[:2]
    arr16 = np.round(img * 65535.0).astype(">u2")  # PNG 标准 Big-Endian uint16

    # 每行前加 1 字节 filter type = 0 (None)
    raw_rows = arr16.view(np.uint8).reshape((h, w * 6))
    padded = np.empty((h, w * 6 + 1), dtype=np.uint8)
    padded[:, 0] = 0
    padded[:, 1:] = raw_rows
    compressed = zlib.compress(padded.tobytes(), level=6)

    def _chunk(tag, data):
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 16, 2, 0, 0, 0)  # 16-bit, color_type=2 (RGB)
    os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
    with open(filepath, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n")
        f.write(_chunk(b"IHDR", ihdr))
        f.write(_chunk(b"IDAT", compressed))
        f.write(_chunk(b"IEND", b""))
    return filepath
