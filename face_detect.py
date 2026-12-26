# SPDX-License-Identifier: GPL-3.0-or-later
"""Automatic anime face mesh detection, UV health check, landmarking, and 13-frame contour synthesis."""

import os
import re
import math
import json
from collections import deque
import bpy
import bmesh
import numpy as np
from mathutils import Vector

from . import sdf_engine
from .translations import tr


def _get_sdf_engine():
    return sdf_engine


def _extract_mat_base_image_and_alpha(mat):
    """Extract primary base color texture and static alpha visibility (skips Alpha~0 hidden expression meshes)."""
    if mat is None or not mat.use_nodes or not mat.node_tree:
        return None, 1.0
    nt = mat.node_tree
    static_alpha = 1.0
    for n in nt.nodes:
        if n.type == "BSDF_PRINCIPLED":
            inp = n.inputs.get("Alpha")
            if inp and not inp.is_linked:
                static_alpha = min(static_alpha, float(inp.default_value))
        elif n.type == "GROUP" and n.node_tree and "mmd" in n.node_tree.name.lower():
            for aname in ("Alpha", "Diffuse Alpha", "Base Alpha"):
                inp = n.inputs.get(aname)
                if inp and not inp.is_linked:
                    static_alpha = min(static_alpha, float(inp.default_value))
    for n in nt.nodes:
        if n.type == "TEX_IMAGE" and n.image is not None and ("base" in n.name.lower() or "base" in n.label.lower()):
            return n.image, static_alpha
    for n in nt.nodes:
        if n.type == "TEX_IMAGE" and n.image is not None:
            nm = n.image.name.lower()
            if "sdf" not in nm and "toon" not in nm and "sph" not in nm and "spa" not in nm:
                return n.image, static_alpha
    return None, static_alpha



FACE_INCLUDE_KW = ("脸", "臉", "颜", "顏", "顔", "面", "face", "head", "skin_face")
FACE_EXCLUDE_KW = (
    "eye", "眼", "瞳", "白目", "目白", "眼白", "白眼", "しろめ", "shirome", "sclera", "黒目", "黑目", "目光", "目影", "目玉", "ハイライト", "眉", "睫", "まぶた", "まつげ", "matsuge", "mayu", "lash", "brow",
    "mouth", "口", "嘴", "舌", "牙", "齒", "齿", "歯", "teeth", "tongue", "鼻線", "鼻线", "耳", "ear", "parts",
    "shy", "腮", "红晕", "紅暈", "脸红", "臉紅", "blush", "cheek", "赤面", "颜赤", "顔赤", "顏赤", "脸赤", "臉赤", "面赤", "红潮", "紅潮", "照れ", "青ざめ", "cum", "semen",
    "tattoo", "rim", "描边", "描邊", "轮廓", "輪廓", "neck", "首", "脖子", "joint", "tear", "泪", "淚", "hl", "高光",
    "检查", "檢查", "shadow", "阴影", "陰影", "hair", "发", "髮", "飾", "饰",
    "face+", "顔+", "颜+", "顏+", "脸+", "臉+", "顔1+", "颜1+", "表情", "alpha", "透明", "transparent",
)

BAKE_FORMAT_ITEMS = [
    ("DUAL", "双通道彩色 (须搭本插件节点)", "16-bit R/G/B 双通道（免改原UV通吃大合图；注意：不可直接单独塞进普通单通道着色器，必须搭配本插件「三渲二面部」节点组使用）"),
    ("GRAYSCALE", "通用灰度 (可单独通用)", "16-bit 黑底左暗右亮标准单通道灰度图（可直接单独导出给任意外部三渲二着色器 / Unity / UE / VRChat 使用）"),
]

BAKE_RES_ITEMS = [
    ("2048", "2048 高清 (16-bit)", "2048×2048 16-bit 线性无损精度"),
    ("1024", "1024 快速 (16-bit)", "1024×1024 16-bit 轻量高速版"),
]

_active_job = None  # {"proc": Popen, "job_dir": str, "out_png": str, ...}


def _is_face_mat_name(name):
    low = name.lower()
    if any(k in low for k in FACE_EXCLUDE_KW):
        return False
    return any(k in low for k in FACE_INCLUDE_KW)


def _is_face_mouth_skin_slot(name):
    """识别部分拆脸模型中拆出的「嘴周/下巴皮肤」子槽（如 顔_口周辺 / 脸_口周 / 顎），
    属于人脸皮肤而非口腔内部（排除 Face_Mouthin 等口腔内壁）！"""
    low = name.lower()
    if any(k in low for k in ("mouthin", "mouth_in", "mouth_inside", "mouthinner", "口内", "口內", "口腔", "口球", "口枷", "口水", "口齒", "口齿")):
        return False
    clean = name.split("｜")[-1].split("|")[-1].strip("-_=+*★☆·~ \t").lower()
    if clean in ("顎", "颚", "下巴", "あご", "アゴ", "chin", "jaw"):
        return True
    return ("口周辺" in low) or ("口周" in low) or ("face_mouth" in low) or (
        any(k in low for k in ("顔_", "颜_", "顏_", "脸_", "臉_", "face_")) and ("口" in low or "顎" in low or "颚" in low)
    )


def _score_face_slot(obj, slot_idx, mat):
    if mat is None:
        return -1
    name = mat.name
    low = name.lower()
    is_mouth_skin = _is_face_mouth_skin_slot(name)
    if not is_mouth_skin and any(k in low for k in FACE_EXCLUDE_KW):
        return -1
    # 跳过默认 Alpha≈0 的隐藏表情/腮红覆盖层（如隐藏颜赤层）
    _, s_alpha = _extract_mat_base_image_and_alpha(mat)
    if s_alpha < 0.15:
        return -1
    score = 0
    if mat.use_nodes:
        for n in mat.node_tree.nodes:
            if n.type == "GROUP" and n.node_tree and ("面部" in n.node_tree.name or "face" in n.node_tree.name.lower()):
                score += 100
                break
    # Exact/short face names score highest (strip decorative dashes/symbols like "------Face------", full Simplified/Traditional/JP Kanji)
    clean = name.split("｜")[-1].split("|")[-1].strip("-_=+*★☆·~ \t").lower()
    base_imgs = [im.lower() for im in _get_mat_base_images(mat)]
    has_blush_tex = any(
        (not any(nb in im for nb in ("no blush", "no_blush", "noblush")))
        and any(k in im for k in ("颜赤", "顔赤", "顏赤", "脸赤", "赤面", "blush", "shy", "脸红", "红晕", "face+", "顔+", "颜+", "顔1+", "颜1+"))
        for im in base_imgs
    )
    has_face_tex = (not has_blush_tex) and any(
        k in im for im in base_imgs for k in ("face", "脸", "臉", "颜", "顏", "顔", "面", "kao", "head")
    )
    has_non_face_tex = any(
        k in im for im in base_imgs
        for k in ("cloth", "衣服", "服", "hair", "髪", "头发", "頭髮", "shoe", "鞋", "sock", "袜", "襪", "panty", "bra", "weapon", "body")
    )

    if clean in ("脸", "臉", "颜", "顏", "顔", "面", "face"):
        score += 80
    elif is_mouth_skin:
        score += 45
    elif any(k in clean for k in ("脸", "臉", "颜", "顏", "顔", "face")):
        score += 50
    elif "面" in clean:
        score += 35
    elif has_face_tex and not has_non_face_tex:
        # 材质名未写脸（如 Material.001 / Skin），但底色贴图明确指向人脸贴图时兜底识别
        score += 30
    else:
        return -1
    # Must have reasonable polygon count for a face
    cnt = sum(1 for p in obj.data.polygons if p.material_index == slot_idx)
    if cnt < 40:
        return -1
    if 400 <= cnt <= 20000:
        score += 20
    elif cnt < 400:
        score -= 15

    # 底色贴图语义校验：优先真脸贴图，重罚腮红覆盖层贴图与挂着衣服/头发/身体贴图的假脸槽
    if base_imgs:
        if has_blush_tex:
            score -= 70
        elif has_face_tex:
            score += 35
        elif has_non_face_tex:
            score -= 60
    return score


def _get_mat_base_images(mat):
    """获取材质引用的非 toon/sph 底色贴图名集合，用于判断两个脸皮槽是否属于同一张脸拆出来的同源子槽。"""
    imgs = set()
    if mat and mat.use_nodes and mat.node_tree:
        for n in mat.node_tree.nodes:
            if n.type == "TEX_IMAGE" and n.image:
                iname = n.image.name.lower()
                if any(k in iname for k in ("toon", "sph", "spa", "matcap", "sdf")):
                    continue
                imgs.add(n.image.name)
    return imgs


def _collect_merged_face_polys(obj, primary_slot_idx):
    """收集主脸槽多边形，并自动合并同物体上「同源」拆脸子槽：
    1. 名称匹配：嘴周/下巴/无描边/编号拆脸互补子槽（如 顔 + 顔_口周辺 / 顔 + 顎）；
    2. 拓扑缝合认亲：即便子槽起名冷门（如 唇 / 頬 / Material.05），只要非排除槽（非口腔/眼/腮红/发/衣）、
       与主脸共用同一张脸底色贴图、严格落在主脸头部 Z 区间内，且在 3D 网格上与主脸直接共享 >=4 个缝合顶点，
       即自动合为完整人脸！绝不误合并浮在脸外的表情贴片或重叠旧脸皮。"""
    slot_indices = {primary_slot_idx}
    prim_mat = obj.data.materials[primary_slot_idx] if primary_slot_idx < len(obj.data.materials) else None
    prim_imgs = _get_mat_base_images(prim_mat)
    prim_polys = [p for p in obj.data.polygons if p.material_index == primary_slot_idx]
    if prim_polys:
        prim_verts = {vi for p in prim_polys for vi in p.vertices}
        prim_coords = {
            (round(obj.data.vertices[vi].co.x, 4), round(obj.data.vertices[vi].co.y, 4), round(obj.data.vertices[vi].co.z, 4))
            for vi in prim_verts
        }
        p_zs = [obj.data.vertices[vi].co.z for vi in prim_verts]
        z_lo, z_hi = min(p_zs), max(p_zs)
        z_pad = max(0.03, (z_hi - z_lo) * 0.18)

        # 预建每槽多边形表，避免大网格重复扫描
        slot_poly_map = {}
        for p in obj.data.polygons:
            if p.material_index != primary_slot_idx:
                slot_poly_map.setdefault(p.material_index, []).append(p)

        topo_exclude_kw = (
            "mouth", "口", "嘴", "歯", "牙", "teeth", "tooth", "舌", "tongue",
            "eye", "眼", "瞳", "白目", "目白", "眼白", "白眼", "しろめ", "shirome", "sclera", "眉", "睫", "まぶた", "まつげ", "matsuge", "mayu", "lash", "brow",
            "hair", "发", "髮", "髪", "cloth", "衣", "服", "body", "体", "neck", "首", "脖",
            "blush", "shy", "腮", "红晕", "照れ", "赤面", "汗", "涙", "泪", "涎", "鼻水", "鼻線", "鼻线",
            "shadow", "影", "outline", "描边", "transparent", "alpha", "透明", "mask", "罩", "ear", "耳", "parts",
        )

        for si, m in enumerate(obj.data.materials):
            if si == primary_slot_idx or m is None:
                continue
            s_polys = slot_poly_map.get(si)
            if not s_polys or len(s_polys) > 25000:
                continue
            _, s_alpha = _extract_mat_base_image_and_alpha(m)
            if s_alpha < 0.15:
                continue

            sub_low = m.name.lower()
            sub_clean = m.name.split("｜")[-1].split("|")[-1].strip("-_=+*★☆·~ \t").lower()
            sub_imgs = _get_mat_base_images(m)
            same_tex = (bool(prim_imgs & sub_imgs)) or (not prim_imgs and not sub_imgs)

            sub_verts = {vi for p in s_polys for vi in p.vertices}
            s_zs = [obj.data.vertices[vi].co.z for vi in sub_verts]
            s_zmin, s_zmax = min(s_zs), max(s_zs)

            # 通道 A：传统名称语义匹配（脸/嘴周/下巴/无描边/编号拆脸）
            matched = False
            if _score_face_slot(obj, si, m) > 0:
                if _is_face_mouth_skin_slot(m.name) or any(k in sub_clean for k in ("脸", "臉", "颜", "顏", "顔", "face", "面")):
                    is_noline_sub = any(k in sub_low for k in ("線なし", "线なし", "无描边", "無描邊", "noline", "no_line"))
                    prim_stem = prim_mat.name.split("｜")[-1].split("|")[-1].strip("-_=+*· \t0123456789").lower() if prim_mat else ""
                    sub_stem = sub_clean.strip("0123456789")
                    is_numbered_pair = (bool(prim_stem) and prim_stem == sub_stem and prim_stem in ("face", "脸", "臉", "颜", "顏", "顔", "面"))
                    is_chin_sub = sub_clean in ("顎", "颚", "下巴", "あご", "アゴ", "chin", "jaw")
                    if (not is_chin_sub or same_tex) and (_is_face_mouth_skin_slot(m.name) or is_noline_sub or same_tex or is_numbered_pair):
                        if max(z_lo, s_zmin) <= min(z_hi, s_zmax):
                            matched = True

            # 通道 B：3D 空间边界缝合 + 同源脸底色贴图自动认亲（同时兼容共享索引与 PMX 拆分重合顶点！）
            if (not matched) and bool(prim_imgs & sub_imgs) and len(s_polys) <= 8000:
                if (sub_clean not in ("白", "目", "white", "eye_w")) and (not any(k in sub_low for k in topo_exclude_kw)):
                    # 必须严格落在头部高度区间内，且在 3D 空间上沿缝合边界与主脸重合（排除浮在脸外或整片重叠的覆盖片）
                    if s_zmin >= (z_lo - z_pad) and s_zmax <= (z_hi + z_pad):
                        sub_coords = {
                            (round(obj.data.vertices[vi].co.x, 4), round(obj.data.vertices[vi].co.y, 4), round(obj.data.vertices[vi].co.z, 4))
                            for vi in sub_verts
                        }
                        shared_c = len(sub_coords & prim_coords)
                        overlap_ratio = shared_c / max(len(sub_coords), 1)
                        if shared_c >= 4 and overlap_ratio <= 0.72:
                            matched = True

            if matched:
                slot_indices.add(si)
    polys = [p.index for p in obj.data.polygons if p.material_index in slot_indices]
    return polys, sorted(slot_indices)


def _fallback_detect_face_slot_by_head_bone(obj):
    """终极 3D 头骨空间自动选脸兜底：适配碧蓝航线/韩游/自定义材质名（如 TR_BODY_A）不含 face/脸/颜 的模型！"""
    if obj is None or obj.type != "MESH" or not obj.data.materials:
        return None
    mesh = obj.data
    mw = obj.matrix_world
    rot_m = mw.to_3x3()

    # 确定头骨基准世界坐标 hpos（优先骨架头骨，次选网格顶部 15% 处）
    hpos = None
    arm = obj.find_armature() or (obj.parent if obj.parent and obj.parent.type == "ARMATURE" else None)
    if arm is not None and arm.data.bones:
        hb = None
        for exact in ("頭", "头", "Head", "head", "Bip001 Head", "cf_J_Head", "J_Bip_C_Head", "mixamorig:Head"):
            if exact in arm.data.bones:
                hb = arm.data.bones[exact]
                break
        if hb is None:
            for b in arm.data.bones:
                low = b.name.lower()
                if (("頭" in b.name) or ("头" in b.name) or ("head" in low)) and not any(ex in low for ex in ("end", "hair", "hat", "ribbon", "acc")):
                    hb = b
                    break
        if hb is not None:
            hpos = arm.matrix_world @ hb.head_local

    bb = [mw @ Vector(c) for c in obj.bound_box]
    total_h = max(0.2, max(v.z for v in bb) - min(v.z for v in bb))
    if hpos is None:
        hpos = Vector((
            0.5 * (min(v.x for v in bb) + max(v.x for v in bb)),
            0.5 * (min(v.y for v in bb) + max(v.y for v in bb)),
            max(v.z for v in bb) - total_h * 0.16,
        ))

    skip_kw = (
        "hair", "发", "髮", "髪", "cloth", "衣", "服", "skirt", "dress", "shoe", "boot", "sock",
        "effect", "fx_", "tear", "泪", "eye", "瞳", "lash", "brow", "mouth", "teeth", "tongue",
        "weapon", "acc", "ribbon", "hat", "choker", "belt", "transparent", "alpha", "shadow", "outline",
    )
    # 预先按材质槽归组多边形
    slot_polys = {}
    for p in mesh.polygons:
        slot_polys.setdefault(p.material_index, []).append(p)

    best = None
    for si, mat in enumerate(mesh.materials):
        if mat is None:
            continue
        low = mat.name.lower()
        if any(k in low for k in skip_kw):
            continue
        _, s_alpha = _extract_mat_base_image_and_alpha(mat)
        if s_alpha < 0.15:
            continue
        ps = slot_polys.get(si)
        if not ps or len(ps) < 350 or len(ps) > 25000:
            continue
        cs = np.array([mw @ p.center for p in ps], dtype=np.float64)
        ns = np.array([rot_m @ p.normal for p in ps], dtype=np.float64)
        r_head = max(0.14, total_h * 0.11)
        in_head = (
            (np.hypot(cs[:, 0] - hpos.x, cs[:, 1] - hpos.y) < r_head)
            & (cs[:, 2] > hpos.z - total_h * 0.05)
            & (cs[:, 2] < hpos.z + total_h * 0.22)
        )
        in_ratio = float(in_head.mean())
        if in_ratio < 0.65:
            continue
        ns_h = ns[in_head, :2]
        avg_h = ns_h.mean(axis=0)
        avg_len = float(np.linalg.norm(avg_h))
        h_fwd = (avg_h / avg_len) if avg_len > 1e-4 else np.array([0.0, -1.0], dtype=np.float64)
        front_cnt = int((ns_h @ h_fwd > 0.15).sum())
        if front_cnt < 350:
            continue
        hc = cs[in_head]
        z_span = float(hc[:, 2].max() - hc[:, 2].min())
        h_right = np.array([-h_fwd[1], h_fwd[0]], dtype=np.float64)
        lat = hc[:, :2] @ h_right
        x_span = float(lat.max() - lat.min())
        # 人脸高度跨度通常占身高 9%~22%（排除高度仅 0.04~0.10m 的眼球/嘴部内腔槽！）
        z_rel = z_span / total_h
        x_rel = x_span / total_h
        if z_rel < 0.085 or x_rel < 0.065:
            continue
        # 综合打分：更接近标准人头高度比例 (~0.145) + 高居中占比 + 充沛正面面数 + 非过大碎面
        sc = (
            100.0 * in_ratio
            + 120.0 * max(0.0, 1.0 - abs(z_rel - 0.145) / 0.09)
            + 60.0 * min(1.0, x_rel / 0.10)
            + 30.0 * (front_cnt / max(len(ps), 1))
        )
        if best is None or sc > best[0]:
            best = (sc, si, mat)
    return best


def resolve_target_face_mesh_and_polys(context):
    """智能识别要烘焙的目标 Mesh、多边形索引列表与面部材质（自动合并同源拆脸子槽）。"""
    obj = context.active_object
    if obj is None or obj.type != "MESH":
        meshes = [o for o in context.selected_objects if o.type == "MESH"]
        if meshes:
            obj = meshes[0]
        else:
            # Scan scene for best mesh containing a face material
            best = None
            for o in context.scene.objects:
                if o.type != "MESH" or not o.data.materials:
                    continue
                if any(k in o.name.lower() for k in ("rigid", "joint", "collider", "cum", "semen")):
                    continue
                for si, m in enumerate(o.data.materials):
                    sc = _score_face_slot(o, si, m)
                    if sc > 0 and (best is None or sc > best[0]):
                        best = (sc, o, si, m)
            if best:
                _, obj, si, mat = best
                polys, _ = _collect_merged_face_polys(obj, si)
                return obj, polys, mat
            raise RuntimeError(tr("Please select a mesh object containing a character face", "请先选中包含角色脸部的网格物体"))

    # 1. Edit mode with selected faces -> honor user's explicit selection!
    if obj.mode == "EDIT":
        obj.update_from_editmode()
        sel_polys = [p.index for p in obj.data.polygons if p.select]
        if len(sel_polys) >= 50:
            mat_idx = obj.data.polygons[sel_polys[0]].material_index
            mat = obj.data.materials[mat_idx] if mat_idx < len(obj.data.materials) else obj.active_material
            return obj, sel_polys, mat

    # 2. Best matching face slot on active object (prefer exact main face slot over sub-slot like 顔＿線なし,
    #    and auto-merge sibling face skin slots so split-face MMD models bake as one seamless face!)
    best_slot = None
    for si, m in enumerate(obj.data.materials):
        sc = _score_face_slot(obj, si, m)
        if sc > 0 and (best_slot is None or sc > best_slot[0]):
            best_slot = (sc, si, m)

    act_idx = obj.active_material_index
    if obj.data.materials and 0 <= act_idx < len(obj.data.materials):
        act_mat = obj.data.materials[act_idx]
        act_sc = _score_face_slot(obj, act_idx, act_mat)
        # Only honor active slot over best_slot if it scores at least as high (not a minor sub-slot at index 0)
        if act_sc > 0 and (best_slot is None or act_sc >= best_slot[0]):
            polys, _ = _collect_merged_face_polys(obj, act_idx)
            if len(polys) >= 100:
                return obj, polys, act_mat

    if best_slot:
        _, si, mat = best_slot
        polys, _ = _collect_merged_face_polys(obj, si)
        return obj, polys, mat

    # 3.5 终极头骨空间几何选脸兜底（适配材质名完全不含 face/脸/颜 的解包模型，如 TR_BODY_A）
    geo_best = _fallback_detect_face_slot_by_head_bone(obj)
    if geo_best:
        _, si, mat = geo_best
        polys = [p.index for p in obj.data.polygons if p.material_index == si]
        return obj, polys, mat

    # 4. Single-material small face mesh fallback
    if len(obj.data.materials) <= 1 and 200 <= len(obj.data.polygons) <= 30000:
        mat = obj.data.materials[0] if obj.data.materials else None
        return obj, list(range(len(obj.data.polygons))), mat

    raise RuntimeError(tr(
        f"Could not auto-detect face material slot on '{obj.name}'. Select the face material slot or select face polygons in Edit Mode, then retry.",
        f"未能在「{obj.name}」自动识别面部材质槽，请在材质列表选中脸部材质，或在编辑模式框选脸部面后再点击烘焙",
    ))


def _detect_overlapping_mirror_uv(face, uvs):
    """检测原生 UV 是否存在会导致烘焙污染的自重叠：
    1. 全脸或局部（如独立嘴唇岛）左右半脸跨中轴镜像折叠重叠在同一块 UV 区域；
    2. 背面/眼窝内腔/面具内壁/口腔内衬等背向面直接叠压在前脸皮肤 UV 上。"""
    pts = face.projected.reshape(-1, 3)
    uv_flat = uvs.reshape(-1, 2)
    front = pts[:, 2] > -0.02
    left_m = front & (pts[:, 0] < 0.44) & (pts[:, 1] > 0.12) & (pts[:, 1] < 0.78)
    right_m = front & (pts[:, 0] > 0.56) & (pts[:, 1] > 0.12) & (pts[:, 1] < 0.78)
    if int(left_m.sum()) >= 30 and int(right_m.sum()) >= 30:
        uv_l = uv_flat[left_m].mean(axis=0)
        uv_r = uv_flat[right_m].mean(axis=0)
        if float(np.hypot(uv_l[0] - uv_r[0], uv_l[1] - uv_r[1])) < 0.035:
            return True

    # 像素网格级碰撞检测
    tri_c = face.projected.mean(axis=1)  # (N, 3)
    tri_uv = uvs.mean(axis=1)            # (N, 2)
    f_tri = (tri_c[:, 2] > -0.02) & (tri_c[:, 1] > 0.06) & (tri_c[:, 1] < 0.88)
    if int(f_tri.sum()) < 40:
        return False
    G = 128
    gu = np.clip((tri_uv[:, 0] * G).astype(np.int32), 0, G - 1)
    gv = np.clip((tri_uv[:, 1] * G).astype(np.int32), 0, G - 1)
    cell_id = gv * G + gu

    # 1) 跨中轴左右镜像碰撞（抓出局部岛左右重叠）
    l_mask = f_tri & (tri_c[:, 0] < 0.465)
    r_mask = f_tri & (tri_c[:, 0] > 0.535)
    if int(l_mask.sum()) >= 10 and int(r_mask.sum()) >= 10:
        l_cells = set(cell_id[l_mask].tolist())
        r_cells = set(cell_id[r_mask].tolist())
        collide = l_cells & r_cells
        if len(collide) >= 4:
            l_hits = sum(1 for c in cell_id[l_mask].tolist() if c in collide)
            r_hits = sum(1 for c in cell_id[r_mask].tolist() if c in collide)
            if l_hits >= 8 and r_hits >= 8:
                return True

    # 2) 前脸可见核心 vs 背面/内腔三角形 UV 叠压污染检测
    e1 = face.projected[:, 1] - face.projected[:, 0]
    e2 = face.projected[:, 2] - face.projected[:, 0]
    nrm = np.cross(e1, e2)
    nlen = np.linalg.norm(nrm, axis=1)
    valid_n = nlen > 1e-10
    nz_unit = np.zeros(len(tri_c), dtype=np.float64)
    nz_unit[valid_n] = nrm[valid_n, 2] / nlen[valid_n]
    # 用最靠前 25% 脸部核心面的法线符号自动校准朝前方向，不依赖绕序约定
    core_front = f_tri & valid_n & (tri_c[:, 0] > 0.25) & (tri_c[:, 0] < 0.75)
    if int(core_front.sum()) >= 20:
        z_hi = float(np.quantile(tri_c[core_front, 2], 0.75))
        front_sign = 1.0 if float(np.median(nz_unit[core_front & (tri_c[:, 2] >= z_hi)])) >= 0.0 else -1.0
        facing_z = nz_unit * front_sign
        front_vis = (
            (facing_z > 0.25) & valid_n
            & (tri_c[:, 1] > 0.08) & (tri_c[:, 1] < 0.88)
            & (tri_c[:, 0] > 0.12) & (tri_c[:, 0] < 0.88)
        )
        back_tri = (facing_z < -0.20) & valid_n
        if int(front_vis.sum()) >= 30 and int(back_tri.sum()) >= 8:
            fv_cells = set(cell_id[front_vis].tolist())
            bk_cells = set(cell_id[back_tri].tolist())
            fb_col = fv_cells & bk_cells
            if len(fb_col) >= 6:
                bk_hits = sum(1 for c in cell_id[back_tri].tolist() if c in fb_col)
                if bk_hits >= 8:
                    return True
    return False


def _build_non_overlapping_sdf_uv_layer(obj, sel_polys, face):
    """为全局或局部左右重叠 / 背面叠压 / 偏心 UV 模型无损创建第二套专属 UV 层 'SDF_UV'（保留原 UVMap 给底色贴图使用）。
    完全在 face.alignment 局部正交基 (right, up, forward) 下执行「耳后与内腔切缝 + 脑后无奇点扇形投影」，
    100% 朝向无关（原生兼容 -Y / +Y / +X / -X 及任意水平旋转朝向）：
    - 前脸/侧脸多边形独享主画布 U∈[0.08, 0.92] × V∈[0.05, 0.95]，0 极点、0 跨缝拉丝、左/右 100% 零重叠；
    - 后脑勺与眼窝/口腔等背向内腔多边形安全收拢至左右外侧窄边带 [0.01,0.05] / [0.95,0.99]，
      彻底杜绝后脑勺或眼窝内腔背面三角形压盖前脸！"""
    mesh = obj.data
    uv_layer = mesh.uv_layers.get("SDF_UV")
    if uv_layer is None:
        uv_layer = mesh.uv_layers.new(name="SDF_UV")

    al = face.alignment
    center_w = np.asarray(al["center"], dtype=np.float64)
    right_v = np.asarray(al["right"], dtype=np.float64)
    up_v = np.asarray(al["up"], dtype=np.float64)
    fwd_v = np.asarray(al["forward"], dtype=np.float64)
    right_v = right_v / max(float(np.linalg.norm(right_v)), 1e-8)
    up_v = up_v / max(float(np.linalg.norm(up_v)), 1e-8)
    fwd_v = fwd_v / max(float(np.linalg.norm(fwd_v)), 1e-8)
    basis = np.stack([right_v, up_v, fwd_v], axis=1)  # (3, 3): lx=right, ly=up, lz=forward

    mw = obj.matrix_world
    rot_m = mw.to_3x3()
    verts_set = set()
    for pi in sel_polys:
        verts_set.update(mesh.polygons[pi].vertices)
    vis = list(verts_set)

    cos_w = np.array([mw @ mesh.vertices[vi].co for vi in vis], dtype=np.float64)
    cos_l = (cos_w - center_w) @ basis
    v_loc = {vi: co for vi, co in zip(vis, cos_l)}
    lx_min, lx_max = float(cos_l[:, 0].min()), float(cos_l[:, 0].max())
    ly_min, ly_max = float(cos_l[:, 1].min()), float(cos_l[:, 1].max())
    lz_min, lz_max = float(cos_l[:, 2].min()), float(cos_l[:, 2].max())
    lxc = 0.5 * (lx_min + lx_max)
    ly_span = max(ly_max - ly_min, 1e-5)
    lz_span = max(lz_max - lz_min, 1e-5)

    # 按局部正交深度 lz 与朝前法线分量 nf 切分前脸 vs 后脑勺/背向内腔（完全与世界坐标轴解耦）
    lz_back_cut = lz_max - lz_span * 0.52
    front_polys = []
    back_polys = []
    for pi in sel_polys:
        poly = mesh.polygons[pi]
        cw = np.asarray(mw @ poly.center, dtype=np.float64)
        nw = np.asarray((rot_m @ poly.normal).normalized(), dtype=np.float64)
        clz = float(np.dot(cw - center_w, fwd_v))
        nf = float(np.dot(nw, fwd_v))
        if (clz < lz_back_cut and nf < -0.15) or (nf < -0.25):
            back_polys.append(pi)
        else:
            front_polys.append(pi)

    if not front_polys:
        front_polys = list(sel_polys)
        back_polys = []

    # 仅用前脸顶点确定扇形投影中心（严格位于前脸最后方之外，数学保证 0 极点、0 拉丝！）
    f_vis = {vi for pi in front_polys for vi in mesh.polygons[pi].vertices}
    f_cos = np.array([v_loc[vi] for vi in f_vis], dtype=np.float64)
    fz_min = float(f_cos[:, 2].min())
    fz_span = max(float(f_cos[:, 2].max()) - fz_min, 1e-5)
    zc_front = fz_min - max(fz_span * 0.35, (lx_max - lx_min) * 0.35, 0.04)

    f_thetas = {vi: math.atan2(float(v_loc[vi][0] - lxc), float(v_loc[vi][2] - zc_front)) for vi in f_vis}
    max_abs_th = max((abs(t) for t in f_thetas.values()), default=1e-4)
    if max_abs_th < 1e-4:
        max_abs_th = 1e-4

    # 写入前脸 loop UV：铺满中央主画布 U∈[0.08, 0.92] × V∈[0.05, 0.95]
    for pi in front_polys:
        poly = mesh.polygons[pi]
        for vi, li in zip(poly.vertices, poly.loop_indices):
            u = 0.5 + (f_thetas[vi] / max_abs_th) * 0.42
            v = 0.05 + ((float(v_loc[vi][1]) - ly_min) / ly_span) * 0.90
            uv_layer.data[li].uv = (float(np.clip(u, 0.08, 0.92)), float(np.clip(v, 0.04, 0.96)))

    # 写入后脑勺 loop UV：严格隔离在左右最外侧窄带 [0.01, 0.05]（左后）与 [0.95, 0.99]（右后），绝不踏入前脸区域！
    if back_polys:
        half_x = max(0.5 * (lx_max - lx_min), 1e-5)
        for pi in back_polys:
            poly = mesh.polygons[pi]
            cw = np.asarray(mw @ poly.center, dtype=np.float64)
            clx = float(np.dot(cw - center_w, right_v))
            side_right = (clx >= lxc)
            for vi, li in zip(poly.vertices, poly.loop_indices):
                co = v_loc[vi]
                t_x = min(1.0, abs(float(co[0] - lxc)) / half_x)
                u = (0.99 - 0.035 * t_x) if side_right else (0.01 + 0.035 * t_x)
                v = 0.05 + ((float(co[1]) - ly_min) / ly_span) * 0.90
                uv_layer.data[li].uv = (float(np.clip(u, 0.005, 0.995)), float(np.clip(v, 0.04, 0.96)))

    mesh.update()
    return "SDF_UV"


def _detect_offcenter_uv_for_grayscale(face, uvs):
    """检测通用灰度模式下脸部 UV 是否偏心/未关于 U=0.5 居中对称（如大合图角落 UV）。
    若中轴显著偏离 0.5 或左右跨度不对称，单通道 1-U 镜像会采样跑偏，需自动新建居中对称 SDF_UV。"""
    pts = face.projected.reshape(-1, 3)
    uv_flat = uvs.reshape(-1, 2)
    front = pts[:, 2] > -0.02
    if int(front.sum()) < 30:
        front = np.ones(len(pts), dtype=bool)
    f_pts = pts[front]
    f_uv = uv_flat[front]
    # 先把 UDIM 整数偏移归一到 [0, 1)
    u_min = float(f_uv[:, 0].min())
    u_norm = f_uv[:, 0] - float(np.floor(u_min)) if (u_min < -0.01 or float(f_uv[:, 0].max()) > 1.01) else f_uv[:, 0]
    u_lo = float(np.percentile(u_norm, 5))
    u_hi = float(np.percentile(u_norm, 95))
    u_mid = 0.5 * (u_lo + u_hi)
    # 脸部 UV 中心偏离 0.5 超过 0.045，或前脸中轴附近顶点 U 中位数偏离 0.5 超过 0.045
    if abs(u_mid - 0.5) > 0.045:
        return True
    center_m = np.abs(f_pts[:, 0] - 0.5) < 0.06
    if int(center_m.sum()) >= 8:
        if abs(float(np.median(u_norm[center_m])) - 0.5) > 0.045:
            return True
    # 检测左右脸水平镜像一致性（左右半脸到 0.5 的距离应近似对称）
    left_m = (f_pts[:, 0] > 0.15) & (f_pts[:, 0] < 0.45)
    right_m = (f_pts[:, 0] > 0.55) & (f_pts[:, 0] < 0.85)
    if int(left_m.sum()) >= 12 and int(right_m.sum()) >= 12:
        ul_med = float(np.median(u_norm[left_m]))
        ur_med = float(np.median(u_norm[right_m]))
        if abs((ul_med + ur_med) - 1.0) > 0.06:
            return True
    return False


def extract_face_data_safe(obj, sel_polys, output_mode="DUAL", read_only=False):
    """在静置姿态下用纯 NumPy 内置引擎提取面部 3D 投影与 UV（自动关修改器恢复，自动处理 UDIM/重叠UV/大合图偏心UV）。
    read_only=True 时（如视口拖调预览）绝不修改网格上的 SDF_UV 层，避免已有阴影跳变。
    返回 (face, uvs, used_uv_layer_name, auto_created_sdf_uv)。"""
    eng = _get_sdf_engine()
    uv_l = obj.data.uv_layers.get("UVMap") or obj.data.uv_layers.active
    if uv_l is None:
        raise RuntimeError(tr(f"Object '{obj.name}' has no UV layer", f"物体「{obj.name}」没有 UV 层"))
    uv_name = uv_l.name

    prev_mode = obj.mode
    if prev_mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")

    saved_mods = []
    auto_sdf_uv = False
    try:
        # Disable ALL viewport modifiers (including ARMATURE to ensure rest pose, and NODES outline)
        for mo in obj.modifiers:
            if mo.show_viewport:
                saved_mods.append((mo, mo.show_viewport))
                mo.show_viewport = False
        bpy.context.view_layer.update()
        face = eng.extract_face_geometry(obj, uv_name, sel_polys)
        if not read_only:
            need_sdf_uv = _detect_overlapping_mirror_uv(face, face.uvs)
            # 通用灰度单通道模式依赖 U=1-U 镜像，若原 UV 偏心（大合图角落等），同样无损建居中对称 SDF_UV
            if (not need_sdf_uv) and (str(output_mode).upper() == "GRAYSCALE"):
                if _detect_offcenter_uv_for_grayscale(face, face.uvs):
                    need_sdf_uv = True
            if need_sdf_uv:
                uv_name = _build_non_overlapping_sdf_uv_layer(obj, sel_polys, face)
                bpy.context.view_layer.update()
                face = eng.extract_face_geometry(obj, uv_name, sel_polys)
                auto_sdf_uv = True
    finally:
        for mo, st in saved_mods:
            mo.show_viewport = st
        bpy.context.view_layer.update()
        if prev_mode != "OBJECT":
            try:
                bpy.ops.object.mode_set(mode=prev_mode)
            except Exception:
                pass

    # Handle UDIM-shifted UVs via integer tile shift
    uvs = face.uvs.copy()
    u_min, u_max = float(uvs[..., 0].min()), float(uvs[..., 0].max())
    v_min, v_max = float(uvs[..., 1].min()), float(uvs[..., 1].max())
    if u_min < -0.01 or u_max > 1.01:
        uvs[..., 0] -= float(np.floor(u_min))
    if v_min < -0.01 or v_max > 1.01:
        uvs[..., 1] -= float(np.floor(v_min))
    if uvs[..., 0].min() < -0.01 or uvs[..., 0].max() > 1.01:
        uvs[..., 0] = np.mod(uvs[..., 0], 1.0)
    if uvs[..., 1].min() < -0.01 or uvs[..., 1].max() > 1.01:
        uvs[..., 1] = np.mod(uvs[..., 1], 1.0)

    return face, uvs, uv_name, auto_sdf_uv


MOUTH_SLOT_EXCLUDE_KW = (
    "口球", "口枷", "胸口", "袖口", "领口", "領口", "创口", "創口", "伤口", "傷口",
    "口红", "口水", "拉丝", "拉絲", "金属", "金屬", "带", "帶", "gag", "collar",
    "cuff", "band", "strap", "belt", "saliva", "drool", "plaster",
)
MOUTH_SLOT_PRIMARY_KW = ("口腔", "mouth", "口舌", "唇", "lip", "嘴")
MOUTH_SLOT_SECONDARY_KW = ("牙齿", "牙齒", "牙", "teeth", "tooth", "舌头", "舌頭", "舌", "tongue")


def _project_world_pts_to_face(world_pts, alignment):
    """使用标准化对齐 alignment 矩阵，将世界坐标 (N,3) 精确投影到 face 空间。"""
    mat = np.stack([alignment["right"], alignment["up"], alignment["forward"]], axis=1)
    local = (world_pts - np.asarray(alignment["center"], dtype=np.float64)) @ mat
    local[:, 0] = local[:, 0] / alignment["width"] + 0.5
    local[:, 1] = local[:, 1] / alignment["height"] + 0.5
    local[:, 2] /= max(alignment["width"], alignment["height"])
    return local


EYE_SLOT_PRIMARY_KW = ("白目", "眼白", "eyewhite", "sirome", "eye_white")
EYE_SLOT_SECONDARY_KW = ("eye", "瞳", "眼球", "眼珠", "iris", "hitomi", "目")
EYE_SLOT_EXCLUDE_KW = (
    "lash", "睫", "brow", "眉", "shadow", "阴影", "hl", "高光", "tear", "泪",
    "line", "线", "線", "mask", "罩", "眼罩", "镜", "鏡", "glass", "kage",
    "eyeline", "eye+", "目光", "目影",
)


def _detect_eye_bounds(face, ny, z_nose, obj=None):
    """二级物理真值眼眶定位引擎：
    1级（最高精度）：从 face.triangles 原始拓扑开放边界边提取左右眼洞（对称融合防偏斜），
                    精准拿到真实下眼眶底线 eye_bot_y 及外/内眼角 [eye_x_out, eye_x_in]；
    2级（精准兜底）：无缝闭眼网格则按 face.alignment 精确投影同物体的眼白/瞳孔材质槽；
    3级（比例兜底）：按鼻尖高度推算标准眼位。
    """
    tris = face.triangles
    proj = face.projected
    pts = proj.reshape(-1, 3)
    n_verts = int(tris.max()) + 1 if len(tris) else 0
    v_proj = np.zeros((n_verts, 3), dtype=np.float64)
    if n_verts > 0:
        v_proj[tris.ravel()] = pts

    # 预读同物体瞳孔/下睫毛材质槽的下沿作为“眼眶防拆缝孔洞围栏”（彻底免疫拆材质脸颊孔洞拉低 eye_bot_y）
    if obj is None and face.reference.get("object"):
        obj = bpy.data.objects.get(face.reference["object"])
    pupil_bot_guard = None
    pupil_mid_guard = None
    if obj is not None and obj.type == "MESH" and obj.data.materials:
        mw = obj.matrix_world
        for si, m in enumerate(obj.data.materials):
            if m is None:
                continue
            low = m.name.lower()
            if any(k in low for k in ("瞳", "iris", "hitomi", "eye_iris", "eyel", "eyer")):
                if any(k in low for k in ("hl", "高光", "shadow", "阴影", "mask", "罩", "kage", "white", "白", "まつげ", "睫")):
                    continue
                vs = {vi for p in obj.data.polygons if p.material_index == si for vi in p.vertices}
                if len(vs) >= 8:
                    w_pts = np.array([mw @ obj.data.vertices[vi].co for vi in vs], dtype=np.float64)
                    p_pts = _project_world_pts_to_face(w_pts, face.alignment)
                    lp = p_pts[(p_pts[:, 0] > 0.12) & (p_pts[:, 0] < 0.46) & (p_pts[:, 1] > ny) & (p_pts[:, 1] < 0.78)]
                    if len(lp) >= 6:
                        pb = float(np.percentile(lp[:, 1], 5))
                        pm = float(np.percentile(lp[:, 1], 50))
                        if pupil_bot_guard is None or pb < pupil_bot_guard:
                            pupil_bot_guard = pb
                            pupil_mid_guard = pm

    # === 1级：左右眼洞拓扑开放边界连通环（免疫眉毛/双眼皮/上眼影扁环高密度干扰！） ===
    if len(tris) > 0:
        from collections import defaultdict
        all_e = np.vstack((
            np.sort(tris[:, [0, 1]], axis=1),
            np.sort(tris[:, [1, 2]], axis=1),
            np.sort(tris[:, [2, 0]], axis=1),
        ))
        uniq_e, cnts = np.unique(all_e, axis=0, return_counts=True)
        b_edges = uniq_e[cnts == 1]
        if len(b_edges) > 0:
            y_floor = max(ny + 0.012, (pupil_bot_guard - 0.065) if pupil_bot_guard is not None else 0.0)
            # 1a. 先按拓扑连通分量拆分独立边界环，精准识别饱满对称的左右真实眼洞环（过滤扁平眉毛/双眼皮/外轮廓环）
            adj = defaultdict(list)
            for u, v in b_edges:
                iu, iv = int(u), int(v)
                adj[iu].append(iv)
                adj[iv].append(iu)
            vis_v = set()
            left_loops, right_loops = [], []
            for sv in adj.keys():
                if sv in vis_v:
                    continue
                q = deque([sv])
                vis_v.add(sv)
                comp = []
                while q:
                    cur = q.popleft()
                    comp.append(cur)
                    for nb in adj[cur]:
                        if nb not in vis_v:
                            vis_v.add(nb)
                            q.append(nb)
                if len(comp) < 8:
                    continue
                cp = v_proj[comp]
                x0, x1 = float(cp[:, 0].min()), float(cp[:, 0].max())
                y0, y1 = float(cp[:, 1].min()), float(cp[:, 1].max())
                zm = float(np.median(cp[:, 2]))
                lw, lh = x1 - x0, y1 - y0
                # 排除整脸大外轮廓环、耳洞(背面z太深)、扁平眉毛/双眼皮缝(lh<0.045且高宽比<0.24)
                if lw < 0.07 or lw > 0.36 or lh < 0.045 or lh > 0.30:
                    continue
                if (lh / max(lw, 1e-5)) < 0.24:
                    continue
                if zm < z_nose - 0.22:
                    continue
                if y0 < y_floor or y1 > 0.78:
                    continue
                cx = 0.5 * (x0 + x1)
                cy = 0.5 * (y0 + y1)
                item = {"pts": cp[:, :2], "x0": x0, "x1": x1, "y0": y0, "y1": y1, "cx": cx, "cy": cy, "w": lw, "h": lh, "n": len(comp)}
                if 0.13 <= cx <= 0.44 and x1 < 0.485:
                    left_loops.append(item)
                elif 0.56 <= cx <= 0.87 and x0 > 0.515:
                    right_loops.append(item)

            # 优先匹配左右高度/宽度/镜像位置对称且最饱满的真实眼洞环对（选高度大且更靠近鼻尖上方的眼洞，远离高处眉毛！）
            best_loop_pts = None
            best_pair_sc = -1e9
            for ll in left_loops:
                for rl in right_loops:
                    sym_x = abs((ll["cx"] + rl["cx"]) - 1.0)
                    sym_y = abs(ll["cy"] - rl["cy"])
                    sym_h = abs(ll["h"] - rl["h"])
                    if sym_x > 0.06 or sym_y > 0.05 or sym_h > 0.05:
                        continue
                    avg_h = 0.5 * (ll["h"] + rl["h"])
                    avg_y0 = 0.5 * (ll["y0"] + rl["y0"])
                    # 饱满高度优先，且明显偏向位于下方的真实眼洞而非上方眉毛/眼皮折痕
                    sc = avg_h * 8.0 - max(0.0, avg_y0 - (ny + 0.08)) * 3.0 - (sym_x + sym_y) * 4.0
                    if sc > best_pair_sc:
                        best_pair_sc = sc
                        rm = rl["pts"].copy()
                        rm[:, 0] = 1.0 - rm[:, 0]
                        best_loop_pts = np.vstack((ll["pts"], rm))

            if best_loop_pts is not None and len(best_loop_pts) >= 12:
                eye_x_out = float(np.percentile(best_loop_pts[:, 0], 4))
                eye_x_in = float(np.percentile(best_loop_pts[:, 0], 96))
                eye_bot_y = float(np.percentile(best_loop_pts[:, 1], 4))
                eye_top_y = float(np.percentile(best_loop_pts[:, 1], 96))
                if pupil_bot_guard is not None:
                    hi_guard = (
                        pupil_bot_guard + max(0.012, 0.55 * max(0.0, pupil_mid_guard - pupil_bot_guard))
                        if pupil_mid_guard is not None else pupil_bot_guard + 0.018
                    )
                    eye_bot_y = float(np.clip(eye_bot_y, pupil_bot_guard - 0.006, hi_guard))
                if (eye_x_in - eye_x_out) >= 0.08 and (eye_top_y - eye_bot_y) >= 0.03:
                    return {
                        "eye_x_out": eye_x_out,
                        "eye_x_in": eye_x_in,
                        "eye_bot_y": eye_bot_y,
                        "eye_top_y": eye_top_y,
                        "src": f"eye_loop({len(best_loop_pts)}v)",
                    }

            # 1b. 若眼洞未独立成环（如拆缝半开眼眶），退回原密度峰聚类
            mids = 0.5 * (v_proj[b_edges[:, 0]] + v_proj[b_edges[:, 1]])
            eye_l = mids[
                (mids[:, 0] > 0.135) & (mids[:, 0] < 0.445)
                & (mids[:, 1] > y_floor) & (mids[:, 1] < 0.76)
                & (mids[:, 2] > z_nose - 0.22)
            ]
            eye_r = mids[
                (mids[:, 0] > 0.555) & (mids[:, 0] < 0.865)
                & (mids[:, 1] > y_floor) & (mids[:, 1] < 0.76)
                & (mids[:, 2] > z_nose - 0.22)
            ]
            # 合并左右眼（右眼 X 镜像为 1 - x）
            comb = []
            if len(eye_l) >= 6:
                comb.append(eye_l[:, :2])
            if len(eye_r) >= 6:
                er_m = eye_r[:, :2].copy()
                er_m[:, 0] = 1.0 - er_m[:, 0]
                comb.append(er_m)
            if comb:
                c_pts = np.vstack(comb)
                # 密度峰聚类剔除可能混入的发际线/眉毛碎边（在 Y 上锁定最密集的眼洞主簇）
                ys = c_pts[:, 1]
                best_y, best_n = float(np.median(ys)), -1
                for yp in ys:
                    n_w = int((np.abs(ys - yp) <= 0.085).sum())
                    if n_w > best_n:
                        best_n = n_w
                        best_y = float(np.median(ys[np.abs(ys - yp) <= 0.085]))
                cl = c_pts[np.abs(ys - best_y) <= 0.11]
                if len(cl) >= 6:
                    eye_x_out = float(np.percentile(cl[:, 0], 6))
                    eye_x_in = float(np.percentile(cl[:, 0], 94))
                    eye_bot_y = float(np.percentile(cl[:, 1], 5))
                    # 双向瞳孔护栏：
                    # - 下界（pupil_bot - 0.006）：防止脸颊拆缝/孔洞拉低掉到颧骨；
                    # - 上界（pupil_bot + 0.55*(pupil_mid - pupil_bot)）：既放行「下眼皮遮住超大埋藏眼球」类模型的真实眼洞，
                    #   又能挡住把上眼眶/眼腰当成下眼眶导致倒三角冲进眼珠的异常高边！
                    if pupil_bot_guard is not None:
                        hi_guard = (
                            pupil_bot_guard + max(0.012, 0.55 * max(0.0, pupil_mid_guard - pupil_bot_guard))
                            if pupil_mid_guard is not None else pupil_bot_guard + 0.018
                        )
                        eye_bot_y = float(np.clip(eye_bot_y, pupil_bot_guard - 0.006, hi_guard))
                    eye_top_y = float(np.percentile(cl[:, 1], 95))
                    if (eye_x_in - eye_x_out) >= 0.08 and (eye_top_y - eye_bot_y) >= 0.03:
                        return {
                            "eye_x_out": eye_x_out,
                            "eye_x_in": eye_x_in,
                            "eye_bot_y": eye_bot_y,
                            "eye_top_y": eye_top_y,
                            "src": f"eye_topo({len(cl)}e)",
                        }

    # === 2级：精准 3D 投影眼白/瞳孔材质槽 ===
    if obj is None and face.reference.get("object"):
        obj = bpy.data.objects.get(face.reference["object"])
    if obj is not None and obj.type == "MESH" and obj.data.materials:
        mw = obj.matrix_world
        best_slot = None
        for si, m in enumerate(obj.data.materials):
            if m is None:
                continue
            low = m.name.lower()
            if any(k in low for k in EYE_SLOT_EXCLUDE_KW):
                continue
            tier = 2 if any(k in low for k in EYE_SLOT_PRIMARY_KW) else (1 if any(k in low for k in EYE_SLOT_SECONDARY_KW) else 0)
            if tier == 0:
                continue
            vs = set()
            for p in obj.data.polygons:
                if p.material_index == si:
                    vs.update(p.vertices)
            if len(vs) < 8:
                continue
            w_pts = np.array([mw @ obj.data.vertices[vi].co for vi in vs], dtype=np.float64)
            p_pts = _project_world_pts_to_face(w_pts, face.alignment)
            lp = p_pts[(p_pts[:, 0] > 0.12) & (p_pts[:, 0] < 0.46) & (p_pts[:, 1] > ny + 0.01) & (p_pts[:, 1] < 0.78)]
            if len(lp) >= 6:
                sc = (tier, len(lp))
                if best_slot is None or sc > best_slot[0]:
                    best_slot = (sc, lp, m.name)
        if best_slot is not None:
            _, lp, sname = best_slot
            return {
                "eye_x_out": float(np.percentile(lp[:, 0], 8)),
                "eye_x_in": float(np.percentile(lp[:, 0], 92)),
                "eye_bot_y": float(np.percentile(lp[:, 1], 8)),
                "eye_top_y": float(np.percentile(lp[:, 1], 92)),
                "src": f"eye_slot({sname})",
            }

    # === 3级：标准兜底 ===
    return {
        "eye_x_out": 0.175,
        "eye_x_in": 0.375,
        "eye_bot_y": float(np.clip(ny + 0.062, 0.31, 0.46)),
        "eye_top_y": float(np.clip(ny + 0.185, 0.43, 0.60)),
        "src": "eye_fallback",
    }


def _detect_mouth_and_lip_y(face, ny, z_nose, chin_y, obj=None):
    """三级物理真值嘴缝定位引擎：
    1级（最高精度）：从 face.triangles 原始拓扑索引中直接提取前向脸内部开放边界边（嘴缝/嘴洞环），
                    即使闭嘴上下唇坐标完全重合也能 100% 识别裂口；
    2级（精准兜底）：若脸部网格完全无缝闭合，则精确投影同物体上的真实口腔/唇/牙/舌材质槽前缘顶点；
    3级（曲线兜底）：纯闭合无口腔槽模型退回中轴深度凹槽（视为嘴缝本身）或下庭比例；
    最终统一由真实嘴缝下沿 mouth_bottom_y 向下偏移清晰的下嘴唇厚度，数学保证阴影绝不贴嘴线或跑到嘴上方。
    """
    tris = face.triangles  # (N_tris, 3) 原始拓扑重映射顶点索引
    proj = face.projected  # (N_tris, 3, 3)
    pts = proj.reshape(-1, 3)

    # 重建每个拓扑顶点的精确投影坐标 (V, 3)
    n_verts = int(tris.max()) + 1 if len(tris) else 0
    v_proj = np.zeros((n_verts, 3), dtype=np.float64)
    if n_verts > 0:
        v_proj[tris.ravel()] = pts

    mouth_y = None
    mouth_bottom_y = None
    mouth_width = None
    source_tag = "fallback"

    # === 1级：拓扑开放边界边（嘴缝/嘴洞环） ===
    if len(tris) > 0:
        e01 = np.sort(tris[:, [0, 1]], axis=1)
        e12 = np.sort(tris[:, [1, 2]], axis=1)
        e20 = np.sort(tris[:, [2, 0]], axis=1)
        all_e = np.vstack((e01, e12, e20))
        uniq_e, cnts = np.unique(all_e, axis=0, return_counts=True)
        b_edges = uniq_e[cnts == 1]
        if len(b_edges) > 0:
            mids = 0.5 * (v_proj[b_edges[:, 0]] + v_proj[b_edges[:, 1]])
            # 筛选中轴前向脸内部嘴缝（排除左右眼洞、脸外缘及后脑勺/脖子背面）
            m_mask = (
                (np.abs(mids[:, 0] - 0.5) < 0.068)
                & (mids[:, 1] > max(0.04, chin_y + 0.015))
                & (mids[:, 1] < ny - 0.042)
                & (mids[:, 2] > z_nose - 0.14)
            )
            cand = mids[m_mask]
            # 进一步确认这些边界边确实跨越中轴 |x-0.5| < 0.035（避免抓到内眼角单边碎边）
            if len(cand) >= 4 and int((np.abs(cand[:, 0] - 0.5) < 0.035).sum()) >= 2:
                # 若上下出现多簇（例如下巴-脖子材质拆缝边界边也落入搜索框），
                # 通过 1D 密度峰值锁定最密集的主嘴缝簇（排除下巴接缝/鼻孔等离群边界边）！
                in_mouth_band = cand[(cand[:, 1] >= ny - 0.19) & (cand[:, 1] <= ny - 0.052)]
                if len(in_mouth_band) >= 4:
                    cand = in_mouth_band
                ys_c = cand[:, 1]
                # 找每个候选 y 周围 ±0.012 窗内边数最多的密度峰（平局优先更靠近中轴的簇）
                best_peak_y = float(np.median(ys_c))
                best_cnt = -1
                for y_probe in ys_c:
                    in_win = cand[np.abs(ys_c - y_probe) <= 0.012]
                    c_win = len(in_win)
                    if c_win > best_cnt and int((np.abs(in_win[:, 0] - 0.5) < 0.035).sum()) >= 2:
                        best_cnt = c_win
                        best_peak_y = float(np.median(in_win[:, 1]))
                cluster = cand[np.abs(ys_c - best_peak_y) <= 0.015]
                if len(cluster) >= 4:
                    mouth_y = float(np.median(cluster[:, 1]))
                    mouth_bottom_y = max(mouth_y - 0.012, float(np.percentile(cluster[:, 1], 15)))
                    mouth_width = float(np.percentile(cluster[:, 0], 95) - np.percentile(cluster[:, 0], 5))
                    source_tag = f"topo_boundary({len(cluster)}/{len(cand)}e)"

    # === 2级：精准 3D 投影的真实口腔/唇/牙/舌材质槽 ===
    if mouth_y is None:
        if obj is None and face.reference.get("object"):
            obj = bpy.data.objects.get(face.reference["object"])
        if obj is not None and obj.type == "MESH" and obj.data.materials:
            mw = obj.matrix_world
            best_pri = None   # (priority_tier, dist_to_center, y_med, y_bot, slot_name)
            for si, m in enumerate(obj.data.materials):
                if m is None:
                    continue
                low = m.name.lower()
                if any(k in low for k in MOUTH_SLOT_EXCLUDE_KW):
                    continue
                clean = m.name.split("｜")[-1].split("|")[-1].strip().lower()
                tier = 0
                if clean == "口" or any(k in low for k in MOUTH_SLOT_PRIMARY_KW):
                    tier = 2
                elif any(k in low for k in MOUTH_SLOT_SECONDARY_KW):
                    tier = 1
                if tier == 0:
                    continue
                m_vs = set()
                for p in obj.data.polygons:
                    if p.material_index == si:
                        m_vs.update(p.vertices)
                if len(m_vs) < 6:
                    continue
                w_pts = np.array([mw @ obj.data.vertices[vi].co for vi in m_vs], dtype=np.float64)
                p_pts = _project_world_pts_to_face(w_pts, face.alignment)
                # 取最靠近嘴唇前缘的 25% 顶点（pz 最大）
                z_thr = float(np.percentile(p_pts[:, 2], 75))
                front_p = p_pts[p_pts[:, 2] >= z_thr]
                if len(front_p) < 3:
                    front_p = p_pts
                px_med = float(np.median(front_p[:, 0]))
                py_med = float(np.median(front_p[:, 1]))
                py_bot = float(np.percentile(front_p[:, 1], 25))
                # 空间合法性围栏：必须位于人脸正中轴、鼻尖以下、合理下庭范围内
                if abs(px_med - 0.5) > 0.085:
                    continue
                if not (max(0.04, ny - 0.21) <= py_med <= ny - 0.052):
                    continue
                score = (tier, -abs(px_med - 0.5))
                if best_pri is None or score > best_pri[0]:
                    best_pri = (score, py_med, py_bot, m.name)
            if best_pri is not None:
                _, mouth_y, mouth_bottom_y, sname = best_pri
                # 口腔前缘往往含一点上下牙高度，下沿贴近嘴缝中心附近，略保守取 min(py_med, py_bot + 0.004)
                mouth_bottom_y = min(mouth_y, max(mouth_y - 0.008, mouth_bottom_y))
                source_tag = f"mouth_slot({sname})"

    # === 3级：中轴 3D 凹槽（视为嘴缝本身！）+ 比例兜底 ===
    if mouth_y is None:
        c_line = pts[(np.abs(pts[:, 0] - 0.5) < 0.028) & (pts[:, 2] > z_nose - 0.14)]
        bins_y, bins_z = [], []
        step_y = 0.008
        y_cur = max(chin_y + 0.022, ny - 0.185)
        y_end = ny - 0.055
        while y_cur < y_end:
            bm = (c_line[:, 1] >= y_cur) & (c_line[:, 1] < y_cur + step_y)
            if int(bm.sum()) >= 3:
                bins_y.append(y_cur + 0.5 * step_y)
                bins_z.append(float(np.median(c_line[bm, 2])))
            y_cur += step_y
        if len(bins_y) >= 5:
            by, bz = np.array(bins_y), np.array(bins_z)
            best_dip, best_y = 0.0, None
            for i in range(2, len(by) - 2):
                dip = 0.5 * (bz[i - 2] + bz[i + 2]) - bz[i]
                if dip > best_dip and max(chin_y + 0.028, ny - 0.170) <= by[i] <= (ny - 0.075):
                    best_dip = dip
                    best_y = float(by[i])
            if best_y is not None and best_dip > 0.0020:
                mouth_y = best_y
                mouth_bottom_y = best_y
                source_tag = "depth_dip"

    if mouth_y is None:
        face_lower = max(0.11, ny - chin_y)
        mouth_y = chin_y + face_lower * 0.45
        mouth_bottom_y = mouth_y
        source_tag = "ratio_fallback"

    # === 统一由真实嘴缝下沿向下偏移清晰但紧凑的下嘴唇厚度（对齐莱万汀黄金标准！） ===
    # 让所有脸型无论鼻嘴距长短，下唇阴影中心都稳定在嘴缝下沿下方 0.0195~0.0222，
    # 配合略微扁润秀气的月牙半高（lip_ry_scale≈0.84），在阴影上沿与嘴缝间留出 ~0.013 的精致下嘴唇亮带，
    # 彻底消除偏下感与圆胖感！
    d_nm = max(0.075, ny - mouth_y)
    lip_offset = float(np.clip(d_nm * 0.175, 0.0192, 0.0222))
    lip_y = mouth_bottom_y - lip_offset

    # 下巴底缘安全护栏：防止掉到下巴尖之外（取更宽深度范围的真实下巴底缘）
    c_chin = pts[(np.abs(pts[:, 0] - 0.5) < 0.028) & (pts[:, 2] > z_nose - 0.18)]
    true_chin_y = float(np.percentile(c_chin[:, 1], 2)) if len(c_chin) > 10 else chin_y
    true_chin_y = min(true_chin_y, chin_y)
    lip_y = float(np.clip(lip_y, max(0.030, true_chin_y + 0.016), mouth_bottom_y - 0.0185))
    mouth_y = float(np.clip(mouth_y, lip_y + 0.0185, ny - 0.050))

    return mouth_y, mouth_bottom_y, lip_y, mouth_width, source_tag


def _parse_tri_v_offsets(raw):
    """解析倒三角 3 个可手捏角点（外上角/内上角/下尖）的归一化偏移 [[dx0,dy0],[dx1,dy1],[dx2,dy2]]。"""
    zero = [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]]
    if not raw:
        return zero
    if isinstance(raw, (list, tuple)) and len(raw) == 3:
        try:
            return [[float(np.clip(p[0], -0.10, 0.10)), float(np.clip(p[1], -0.10, 0.10))] for p in raw]
        except Exception:
            return zero
    if isinstance(raw, str):
        try:
            arr = json.loads(raw)
            if isinstance(arr, list) and len(arr) == 3:
                return [[float(np.clip(p[0], -0.10, 0.10)), float(np.clip(p[1], -0.10, 0.10))] for p in arr]
        except Exception:
            pass
    return zero


def _read_scene_tweaks(scene):
    """读取用户可选的五官阴影微调与手捏角点参数（UI 以直观百分比显示，内部统一换算为归一化偏移与倍率）。"""
    if scene is None:
        return {}
    return {
        "tri_dy": float(getattr(scene, "afsb_tweak_tri_dy", 0.0)) / 100.0,
        "tri_dx": float(getattr(scene, "afsb_tweak_tri_dx", 0.0)) / 100.0,
        "tri_scale": float(getattr(scene, "afsb_tweak_tri_scale", 100.0)) / 100.0,
        "tri_v_offsets": _parse_tri_v_offsets(getattr(scene, "afsb_tweak_tri_v_json", "")),
        "nose_dy": float(getattr(scene, "afsb_tweak_nose_dy", 0.0)) / 100.0,
        "nose_scale": float(getattr(scene, "afsb_tweak_nose_scale", 100.0)) / 100.0,
        "mouth_dy": float(getattr(scene, "afsb_tweak_mouth_dy", 0.0)) / 100.0,
        "mouth_scale": float(getattr(scene, "afsb_tweak_mouth_scale", 100.0)) / 100.0,
    }


def _has_active_tweaks(tw):
    if not tw:
        return False
    v_off = _parse_tri_v_offsets(tw.get("tri_v_offsets"))
    has_v = any(abs(p[0]) > 1e-4 or abs(p[1]) > 1e-4 for p in v_off)
    return (
        has_v
        or abs(tw.get("tri_dy", 0.0)) > 1e-4
        or abs(tw.get("tri_dx", 0.0)) > 1e-4
        or abs(tw.get("tri_scale", 1.0) - 1.0) > 1e-3
        or abs(tw.get("nose_dy", 0.0)) > 1e-4
        or abs(tw.get("nose_scale", 1.0) - 1.0) > 1e-3
        or abs(tw.get("mouth_dy", 0.0)) > 1e-4
        or abs(tw.get("mouth_scale", 1.0) - 1.0) > 1e-3
    )


def build_sdf_project_auto(face, out_base, resolution=2048, obj=None, tweaks=None, skip_precheck=False):
    """根据实测 3D 鼻尖高度、真实嘴缝拓扑/口腔位置与脸宽比例自适应生成通用 v4 13 帧关键帧并做零冲突预检。
    100% 纯内置 NumPy 引擎驱动，零外部插件依赖。"""
    eng = _get_sdf_engine()
    tw = tweaks or {}
    tw_tri_dy = float(tw.get("tri_dy", 0.0))
    tw_tri_dx = float(tw.get("tri_dx", 0.0))
    tw_tri_scale = float(np.clip(tw.get("tri_scale", 1.0), 0.55, 1.60))
    tw_tri_v = _parse_tri_v_offsets(tw.get("tri_v_offsets"))
    tw_nose_dy = float(tw.get("nose_dy", 0.0))
    tw_nose_scale = float(np.clip(tw.get("nose_scale", 1.0), 0.55, 1.60))
    tw_mouth_dy = float(tw.get("mouth_dy", 0.0))
    tw_mouth_scale = float(np.clip(tw.get("mouth_scale", 1.0), 0.55, 1.60))

    pts = face.projected.reshape(-1, 3)
    front_pts = pts[pts[:, 2] > -0.02]
    if len(front_pts) < 50:
        front_pts = pts
    px_min, px_max = float(front_pts[:, 0].min()), float(front_pts[:, 0].max())
    x_span = max(0.45, px_max - px_min)

    # 鼻尖搜索严格限定在中庭真实鼻区 y ∈ (0.15, 0.42)，彻底杜绝大额头角色在 y≈0.55 处比小鼻尖更前凸导致的“额头当鼻尖”误判
    c_mask = (np.abs(pts[:, 0] - 0.5) < 0.04) & (pts[:, 1] > 0.15) & (pts[:, 1] < 0.42)
    if np.any(c_mask):
        c_idx = np.where(c_mask)[0]
        bi = c_idx[int(np.argmax(pts[c_idx, 2]))]
        ny = float(np.clip(pts[bi, 1], 0.19, 0.39))
    else:
        ny = 0.32

    sx_ratio = float(np.clip(x_span / 0.914, 0.56, 1.00))
    xs_scale = 0.92 * sx_ratio
    dy = ny - 0.3295

    c_line = pts[(np.abs(pts[:, 0] - 0.5) < 0.028) & (pts[:, 2] > -0.02)]
    z_nose = float(c_line[:, 2].max()) if len(c_line) else 0.3
    front_c = c_line[c_line[:, 2] > z_nose - 0.14] if len(c_line) else c_line
    chin_y = float(np.percentile(front_c[:, 1], 3)) if len(front_c) > 10 else 0.05
    chin_y = float(np.clip(chin_y, 0.03, ny - 0.11))

    mouth_y, mouth_bottom_y, lip_y, mouth_width, mouth_src = _detect_mouth_and_lip_y(face, ny, z_nose, chin_y, obj=obj)
    eye_info = _detect_eye_bounds(face, ny, z_nose, obj=obj)
    # 对齐莱万汀的精致扁月牙形状，并按角色真实嘴宽适度自适应下唇阴影宽度（小嘴精致、宽嘴舒展）
    lip_gap = max(0.018, mouth_bottom_y - lip_y)
    lip_ry_scale = float(np.clip(lip_gap / 0.0255, 0.76, 0.88))
    if mouth_width is not None and mouth_width > 0.025:
        mw_scale = float(np.clip(mouth_width / 0.088, 0.80, 1.08))
    else:
        mw_scale = max(sx_ratio, 0.90)
    lip_rx_scale = float(np.clip(mw_scale * (0.5 + 0.5 * max(sx_ratio, 0.88)), 0.78, 1.06)) * tw_mouth_scale
    lip_y = float(np.clip(lip_y + tw_mouth_dy, 0.025, min(0.45, mouth_bottom_y + 0.12)))
    nsy = ny - 0.0205 + tw_nose_dy
    nhy = ny - 0.0085 + tw_nose_dy

    y_mid_hi = min(0.56, max(ny + 0.12, eye_info["eye_top_y"] - 0.02))
    y_nose_top = ny + 0.006
    y_under_nose = max(mouth_y + 0.020, min(ny - 0.042, 0.5 * (ny + mouth_y)))
    y_chin = max(0.015, min(chin_y + 0.01, lip_y - 0.042))
    Y_LEVELS = [1.23, 0.85, 0.58, y_mid_hi, y_nose_top, y_under_nose, mouth_y, y_chin, -0.23]

    def mp(x, y, mode="AUTO", left=None, right=None):
        return eng.make_point(x, y, mode=mode, left=left, right=right)

    def sx(base_xs):
        return [round(0.50 + (x - 0.50) * xs_scale, 4) for x in base_xs]

    def sx_one(x):
        return 0.50 + (x - 0.50) * sx_ratio

    # === 按角色真实下眼眶、眼宽、中庭高度与 3D 物理纵横比自适应生成眼角倒三角 ===
    # 关键几何修正：归一化 X/Y 分别除以 alignment["width"] 与 alignment["height"]。
    # 对精灵耳等宽包围盒角色（如 width/height > 1.3），必须乘上真实 3D 物理纵横比 aspect_wh，
    # 才能保证映射到 3D 人脸皮肤上的真实视觉高宽比恒定为通用黄金比例 [0.58, 0.66]！
    al_w = float(face.alignment.get("width", 1.0))
    al_h = max(float(face.alignment.get("height", 1.0)), 1e-5)
    aspect_wh = float(np.clip(al_w / al_h, 0.65, 1.80))

    eye_bot = eye_info["eye_bot_y"]
    eye_x_out = eye_info["eye_x_out"]
    eye_x_in = eye_info["eye_x_in"]
    eye_w = max(0.070, eye_x_in - eye_x_out)
    cheek_h = max(0.070, eye_bot - mouth_y)

    # 顶边按中庭相对比例在真实下眼眶下方留出清爽一点点间距（放宽上限至 0.54 兼容带脖子高眼位模型）
    eye_gap = float(np.clip(cheek_h * 0.055, 0.0070, 0.0120))
    tri_top_y = float(np.clip(eye_bot - eye_gap, min(eye_bot - eye_gap, mouth_y + cheek_h * 0.88), 0.54))

    # 主阴影 prog=0.35 在眼颊区间的真实内侧安全边界（随前脸宽度 xs_scale 自适应）
    safe_inner_x = 0.50 + (0.376 - 0.50) * xs_scale

    # 期望水平宽度：贴合真实眼宽（0.90x），并保证窄眼眶/长脸角色下限饱满大气
    min_w = 0.095 * sx_ratio
    max_w = 0.205 * max(sx_ratio, 0.72)
    desired_w = float(np.clip(max(eye_w * 0.90, 0.182 * sx_ratio), min_w, max_w))

    # 期望高度：按中庭高度 cheek_h 的 60% 舒展取值，并与真实 3D 物理宽度 (desired_w * aspect_wh) 联动锁黄金高宽比！
    phys_w_est = desired_w * aspect_wh
    raw_h = float(np.clip(cheek_h * 0.60, 0.054, 0.118))
    tri_h = float(np.clip(raw_h, min(raw_h, phys_w_est * 0.58), phys_w_est * 0.66))
    # 下尖距离嘴缝留出至少 24% 中庭高度（相对比例，Q版小脸不再缩水）
    tri_bot_y = max(mouth_y + cheek_h * 0.24, tri_top_y - tri_h)
    tri_h = max(0.048, tri_top_y - tri_bot_y)
    # 反向按真实 3D 物理高宽比 [0.58, 0.66] 精修归一化宽度 tri_w！
    tri_w = float(np.clip(desired_w, tri_h / (0.66 * aspect_wh), tri_h / (0.58 * aspect_wh)))

    # 让倒三角重心稳稳对准真实瞳孔略偏内（避免向鬓角外漂！）
    eye_cx = 0.5 * (eye_x_out + eye_x_in)
    target_v1 = min(safe_inner_x, max(eye_x_in - 0.01 * eye_w, eye_cx + 0.44 * tri_w))
    v1_x = float(np.clip(target_v1, 0.50 - 0.22 * sx_ratio, safe_inner_x))
    v0_x = max(0.145 * sx_ratio, v1_x - tri_w)
    tri_w = v1_x - v0_x

    # 外边舒展、内边略收的经典二次元斜倒三角重心（64% 偏内 + 外上角微垂 17%），并叠加整体微调 + 3 个可手捏角点自由偏移
    v0_x += tw_tri_dx
    v1_x += tw_tri_dx
    v2_x = v0_x + 0.64 * tri_w
    tri_top_y += tw_tri_dy
    tri_bot_y += tw_tri_dy
    v0_y = tri_top_y - min(0.019, tri_h * 0.17)
    v1_y = tri_top_y
    v2_y = tri_bot_y

    base_tri_verts = [[v0_x, v0_y], [v1_x, v1_y], [v2_x, v2_y]]
    tri_verts = [
        [float(np.clip(base_tri_verts[i][0] + tw_tri_v[i][0], 0.04, safe_inner_x + 0.055)),
         float(np.clip(base_tri_verts[i][1] + tw_tri_v[i][1], 0.08, 0.72))]
        for i in range(3)
    ]
    has_v_edit = any(abs(p[0]) > 1e-4 or abs(p[1]) > 1e-4 for p in tw_tri_v)
    if has_v_edit:
        tri_anchor = (
            float((tri_verts[0][0] + tri_verts[1][0] + tri_verts[2][0]) / 3.0),
            float((tri_verts[0][1] + tri_verts[1][1] + tri_verts[2][1]) / 3.0),
        )
    else:
        tri_anchor = (v0_x + 0.60 * tri_w, tri_top_y - tri_h * 0.28)

    def make_droplet(cx_raw, cy, rx, ry, top_shift_x=0.008, top_pinch=0.72):
        cx = sx_one(cx_raw)
        rx_s = rx * sx_ratio * tw_nose_scale
        ry_s = ry * tw_nose_scale
        ts_s = top_shift_x * sx_ratio * tw_nose_scale
        pts_l = [
            (cx + ts_s,                   cy + ry_s * 1.04),
            (cx + rx_s * 0.94,            cy + ry_s * 0.40),
            (cx + rx_s * 0.86,            cy - ry_s * 0.58),
            (cx - ts_s * 0.25,            cy - ry_s * 1.00),
            (cx - rx_s * 0.98,            cy - ry_s * 0.50),
            (cx - rx_s * 0.78 * top_pinch, cy + ry_s * 0.48),
        ]
        return {"id": eng.uid(), "name": "Nose Shadow", "closed": True, "operation": "ADD", "enabled": True,
                "points": [mp(x, y) for x, y in pts_l]}

    def make_filleted_triangle(scale=1.0, fillet=0.31):
        scale = scale * tw_tri_scale
        verts = np.array(tri_verts, dtype=float)
        ax, ay = tri_anchor
        verts = np.array([[ax + (x - ax) * scale, ay + (y - ay) * scale] for x, y in verts])
        pts_l = []
        fillets = [fillet * 0.96, fillet * 1.04, fillet * 1.08]
        n = len(verts)
        for i in range(n):
            p_prev, p_curr, p_next = verts[(i - 1) % n], verts[i], verts[(i + 1) % n]
            f = min(0.42, fillets[i])
            a = p_curr + (p_prev - p_curr) * f
            b = p_curr + (p_next - p_curr) * f
            h_a_left = (p_prev - p_curr) * (0.20 * max(0.05, 1.0 - 2.0 * f))
            h_a_right = (p_curr - a) * 0.66
            h_b_left = (p_curr - b) * 0.66
            h_b_right = (p_next - p_curr) * (0.20 * max(0.05, 1.0 - 2.0 * f))
            pts_l.append(mp(a[0], a[1], mode="FREE", left=h_a_left.tolist(), right=h_a_right.tolist()))
            pts_l.append(mp(b[0], b[1], mode="FREE", left=h_b_left.tolist(), right=h_b_right.tolist()))
        return {"id": eng.uid(), "name": "Under-Eye Triangle", "closed": True, "operation": "REMOVE", "enabled": True, "points": pts_l}

    def make_under_lip_shadow(cx_raw, cy, rx, ry):
        cx = sx_one(cx_raw)
        rx_s = rx * lip_rx_scale
        ry_s = ry * lip_ry_scale
        pts_l = [
            (cx,              cy + ry_s * 0.65),
            (cx + rx_s * 0.82, cy + ry_s * 0.48),
            (cx + rx_s * 0.96, cy - ry_s * 0.12),
            (cx + rx_s * 0.55, cy - ry_s * 0.95),
            (cx,              cy - ry_s * 1.00),
            (cx - rx_s * 0.62, cy - ry_s * 0.85),
            (cx - rx_s * 0.98, cy - ry_s * 0.08),
            (cx - rx_s * 0.80, cy + ry_s * 0.50),
        ]
        return {"id": eng.uid(), "name": "Under-Lip Shadow", "closed": True, "operation": "ADD", "enabled": True,
                "points": [mp(x, y) for x, y in pts_l]}

    def make_highlight_bean(cx_raw, cy, rx, ry):
        cx = sx_one(cx_raw)
        rx_s = rx * sx_ratio
        pts_l = [
            (cx - rx_s * 0.12, cy + ry * 1.00),
            (cx + rx_s * 0.90, cy + ry * 0.46),
            (cx + rx_s * 0.96, cy - ry * 0.48),
            (cx + rx_s * 0.04, cy - ry * 1.00),
            (cx - rx_s * 0.90, cy - ry * 0.46),
            (cx - rx_s * 0.82, cy + ry * 0.46),
        ]
        return {"id": eng.uid(), "name": "Nose Highlight", "closed": True, "operation": "REMOVE", "enabled": True,
                "points": [mp(x, y) for x, y in pts_l]}

    KF_SPECS = [
        (0.00, [-0.20]*9, []),
        (0.09, sx([-0.05, -0.02,  0.02,  0.05,  0.08,  0.11,  0.14,  0.18,  0.16]), []),
        (0.17, sx([ 0.04,  0.07,  0.10,  0.12,  0.15,  0.18,  0.22,  0.27,  0.25]), [
            make_droplet(0.471, nsy + 0.003, rx=0.018, ry=0.020, top_shift_x=0.006),
            make_under_lip_shadow(0.494, lip_y + 0.001, rx=0.016, ry=0.0065),
        ]),
        (0.26, sx([ 0.14,  0.17,  0.19,  0.20,  0.215, 0.245, 0.30,  0.35,  0.33]), [
            make_droplet(0.464, nsy, rx=0.033, ry=0.037, top_shift_x=0.010),
            make_under_lip_shadow(0.493, lip_y, rx=0.025, ry=0.0095),
        ]),
        (0.35, sx([ 0.29,  0.32,  0.36,  0.39,  0.405, 0.395, 0.405, 0.45,  0.44]), [
            make_droplet(0.462, nsy + 0.001, rx=0.039, ry=0.044, top_shift_x=0.011),
            make_under_lip_shadow(0.492, lip_y, rx=0.029, ry=0.0110),
            make_filleted_triangle(scale=1.00, fillet=0.31),
        ]),
        (0.44, sx([ 0.40,  0.42,  0.45,  0.45,  0.494, 0.494, 0.486, 0.488, 0.482]), [
            make_droplet(0.462, nsy + 0.001, rx=0.040, ry=0.045, top_shift_x=0.011),
            make_under_lip_shadow(0.492, lip_y, rx=0.031, ry=0.0115),
            make_filleted_triangle(scale=0.84, fillet=0.32),
        ]),
        (0.52, sx([ 0.46,  0.48,  0.505, 0.500, 0.508, 0.518, 0.510, 0.508, 0.502]), [
            make_under_lip_shadow(0.492, lip_y, rx=0.032, ry=0.0120),
            make_filleted_triangle(scale=0.58, fillet=0.33),
        ]),
        (0.58, sx([ 0.52,  0.535, 0.560, 0.550, 0.538, 0.562, 0.560, 0.548, 0.538]), [
            make_filleted_triangle(scale=0.28, fillet=0.34),
        ]),
        (0.65, sx([ 0.59,  0.61,  0.635, 0.615, 0.600, 0.618, 0.615, 0.592, 0.582]), [
            make_highlight_bean(0.532, nhy, rx=0.025, ry=0.027),
        ]),
        (0.73, sx([ 0.69,  0.71,  0.735, 0.710, 0.688, 0.698, 0.688, 0.655, 0.645]), [
            make_highlight_bean(0.531, nhy, rx=0.021, ry=0.023),
        ]),
        (0.82, sx([ 0.80,  0.82,  0.835, 0.820, 0.798, 0.790, 0.770, 0.730, 0.740]), [
            make_highlight_bean(0.530, nhy, rx=0.015, ry=0.017),
        ]),
        (0.90, sx([ 0.92,  0.93,  0.94,  0.93,  0.91,  0.89,  0.86,  0.82,  0.86]), []),
        (1.00, [1.20]*9, []),
    ]

    # 对窄前脸（如精灵耳）或低模脸部网格适度提高平滑度，避免倒三角边缘在稀疏多边形折弯处出现锯齿/坑洼感
    smoothing_val = 2.5 if (sx_ratio < 0.72 or len(face.triangles) < 3200) else 1.8

    ltr_frames = []
    for prog, xs, extras in KF_SPECS:
        main = {"id": eng.uid(), "name": "Main boundary", "closed": False, "operation": "ADD", "enabled": True,
                "points": [mp(x, y) for x, y in zip(xs, Y_LEVELS)]}
        ltr_frames.append({"id": eng.uid(), "progress": float(prog), "contours": [main] + extras})

    proj = eng.build_project_dict(
        face.reference, face.alignment, ltr_frames,
        resolution=int(resolution), output=out_base,
        smoothing=smoothing_val, padding=8, bit_depth=16, mirror_sweeps=True,
        landmarks={"nose": [0.5, round(ny, 4)], "mouth": [0.5, round(mouth_y, 4)], "chin": [0.5, 0.04]},
    )

    return proj, {
        "ny": round(ny, 4),
        "sx_ratio": round(sx_ratio, 3),
        "mouth_y": round(mouth_y, 4),
        "mouth_bottom_y": round(mouth_bottom_y, 4),
        "mouth_width": round(mouth_width, 4) if mouth_width is not None else None,
        "lip_y": round(lip_y, 4),
        "mouth_src": mouth_src,
        "eye_bot_y": round(eye_bot, 4),
        "tri_top_y": round(tri_top_y, 4),
        "tri_h": round(tri_h, 4),
        "tri_verts": [[round(p[0], 5), round(p[1], 5)] for p in tri_verts],
        "tri_anchor": [round(tri_anchor[0], 5), round(tri_anchor[1], 5)],
        "eye_src": eye_info["src"],
    }


def _sanitize_name(name):
    bad = '<>:"/\\|?*'
    s = "".join("_" if c in bad else c for c in name).strip(" ._-")
    return s or tr("Character", "角色")


def _infer_char_name(obj, mat):
    if obj:
        raw = obj.name
        for suf in ("_mesh", "_arm", "_三渲二", " mesh"):
            if raw.lower().endswith(suf):
                raw = raw[:-len(suf)]
        raw = raw.strip(" _.-")
        if raw and raw not in ("脸", "颜", "顔", "面", "Face", "face", "Cube"):
            return _sanitize_name(raw[:24])
    if mat and "｜" in mat.name:
        return _sanitize_name(mat.name.split("｜")[0][:24])
    return tr("NewCharacter", "新角色")

