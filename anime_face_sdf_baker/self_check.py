# SPDX-License-Identifier: GPL-3.0-or-later
"""Silent 256px orthographic EEVEE render self-check to prevent eye-corner shadow overlap."""

import os
import math
import time
import tempfile
from collections import deque
import bpy
import bmesh
import numpy as np
from mathutils import Vector, Matrix

from . import face_detect
from .face_detect import _get_sdf_engine, _is_face_mat_name


def _get_roots():
    from .bake_ops import _get_roots as _gr
    return _gr()


_VIS_EYE_INCLUDE_KW = (
    "瞳", "iris", "hitomi", "eyewhite", "sirome", "白目", "眼白",
    "eyelash", "まつげ", "睫", "lash", "eyeline", "アイライン", "眼线", "眼線", "目線",
    "eye", "眼", "目", "眼球", "眼珠",
)
_VIS_EYE_EXCLUDE_KW = (
    "mask", "罩", "眼罩", "blindfold", "glass", "镜", "鏡",
    "brow", "眉", "mayu", "tear", "泪", "涙", "sweat", "汗", "汁", "鼻",
    "hl", "高光", "highlight", "hi-light", "ハイライト", "eye_hi", "目光", "目影",
    "star", "星", "heart", "心", "love", "爱", "ハート", "きらきら", "ぐるぐる",
    "kage", "shadow", "阴影", "陰影", "影", "blush", "红晕", "頬", "脸红",
    "hair", "发", "髮", "髪", "cloth", "衣", "body", "体", "skin", "肌",
    "mouth", "口", "嘴", "唇", "lip", "tooth", "teeth", "牙", "歯", "tongue", "舌",
    "band", "ribbon", "饰", "飾", "ear", "耳", "neck", "首", "脖",
)


def _extract_mat_base_image_and_alpha(mat):
    """提取原材质主底色贴图及静态 Alpha 可见度（自动跳过 Alpha≈0 隐藏表情片）。"""
    if mat is None:
        return None, 1.0
    if not mat.use_nodes or not mat.node_tree:
        return None, float(mat.diffuse_color[3]) if hasattr(mat, "diffuse_color") else 1.0

    nt = mat.node_tree
    static_alpha = 1.0
    for n in nt.nodes:
        if n.type == "GROUP" and n.node_tree and "mmd" in n.node_tree.name.lower():
            inp = n.inputs.get("Alpha")
            if inp and not inp.is_linked:
                static_alpha = min(static_alpha, float(inp.default_value))
            base_in = n.inputs.get("Base Tex")
            if base_in and base_in.is_linked:
                fn = base_in.links[0].from_node
                if fn.type == "TEX_IMAGE" and fn.image:
                    return fn.image, static_alpha
        elif n.type == "BSDF_PRINCIPLED":
            inp = n.inputs.get("Alpha")
            if inp and not inp.is_linked:
                static_alpha = min(static_alpha, float(inp.default_value))
            bc = n.inputs.get("Base Color")
            if bc and bc.is_linked:
                fn = bc.links[0].from_node
                if fn.type == "TEX_IMAGE" and fn.image:
                    return fn.image, static_alpha
    for n in nt.nodes:
        if n.type == "TEX_IMAGE" and n.image:
            nm = n.image.name.lower()
            if not any(k in nm for k in ("toon", "sph", "spa", "matcap", "sdf", "normal", "bump")):
                return n.image, static_alpha
    return None, static_alpha


def _is_visible_eye_slot(mat_name, img, static_alpha):
    """判断材质槽是否为可见眼睛/下睫毛/眼白槽（排除眼罩、高光、杂件与隐藏表情）。"""
    if static_alpha < 0.15:
        return False
    low = (mat_name or "").lower()
    if any(k in low for k in _VIS_EYE_EXCLUDE_KW):
        return False
    if any(k in low for k in _VIS_EYE_INCLUDE_KW):
        return True
    # 仅在材质名非常泛化（如 material_01）时才参考贴图文件名，避免共用合图的鼻线/杂件误入
    clean = low.strip(" _-0123456789.")
    if img is not None and clean in ("", "mat", "material", "m", "slot"):
        iname = os.path.basename(getattr(img, "filepath", "") or img.name).lower()
        if not any(k in iname for k in _VIS_EYE_EXCLUDE_KW):
            if any(k in iname for k in ("eye", "hitomi", "sirome", "iris", "lash", "eyeline", "瞳", "眼")):
                return True
    return False


def _make_check_face_mat(sdf_img, uv_name):
    m = bpy.data.materials.new("_SRB_CHK_FACE")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    uvn = nt.nodes.new("ShaderNodeUVMap")
    uvn.uv_map = uv_name
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = sdf_img
    sep = nt.nodes.new("ShaderNodeSeparateColor")
    comb = nt.nodes.new("ShaderNodeCombineColor")
    comb.inputs["Red"].default_value = 0.0
    nt.links.new(uvn.outputs["UV"], tex.inputs["Vector"])
    nt.links.new(tex.outputs["Color"], sep.inputs["Color"])
    nt.links.new(sep.outputs["Red"], comb.inputs["Green"])
    nt.links.new(sep.outputs["Green"], comb.inputs["Blue"])
    nt.links.new(comb.outputs["Color"], em.inputs["Color"])
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return m


def _make_check_eye_mat(img, uv_name):
    m = bpy.data.materials.new("_SRB_CHK_EYE")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (1.0, 0.0, 0.0, 1.0)
    if img is not None:
        tr = nt.nodes.new("ShaderNodeBsdfTransparent")
        mix = nt.nodes.new("ShaderNodeMixShader")
        uvn = nt.nodes.new("ShaderNodeUVMap")
        uvn.uv_map = uv_name
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = img
        gt = nt.nodes.new("ShaderNodeMath")
        gt.operation = "GREATER_THAN"
        gt.inputs[1].default_value = 0.25
        nt.links.new(uvn.outputs["UV"], tex.inputs["Vector"])
        nt.links.new(tex.outputs["Alpha"], gt.inputs[0])
        nt.links.new(gt.outputs["Value"], mix.inputs["Fac"])
        nt.links.new(tr.outputs["BSDF"], mix.inputs[1])
        nt.links.new(em.outputs["Emission"], mix.inputs[2])
        nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    else:
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return m


def _make_albedo_em_mat(img, uv_name):
    m = bpy.data.materials.new("_SRB_CHK_ALB")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    if img is not None:
        uvn = nt.nodes.new("ShaderNodeUVMap")
        uvn.uv_map = uv_name
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = img
        nt.links.new(uvn.outputs["UV"], tex.inputs["Vector"])
        nt.links.new(tex.outputs["Color"], em.inputs["Color"])
    else:
        em.inputs["Color"].default_value = (0.9, 0.85, 0.82, 1.0)
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return m


def _connected_components_mask(mask):
    """返回二值掩膜的全部 4-邻域连通块 [(area, ys_arr, xs_arr), ...]，按面积降序。"""
    h, w = mask.shape
    vis = np.zeros((h, w), dtype=bool)
    comps = []
    ys_all, xs_all = np.where(mask)
    for sy, sx in zip(ys_all.tolist(), xs_all.tolist()):
        if vis[sy, sx]:
            continue
        vis[sy, sx] = True
        q = deque([(sy, sx)])
        cy_l, cx_l = [], []
        while q:
            cy, cx = q.popleft()
            cy_l.append(cy)
            cx_l.append(cx)
            for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not vis[ny, nx]:
                    vis[ny, nx] = True
                    q.append((ny, nx))
        comps.append((len(cy_l), np.array(cy_l, dtype=np.int32), np.array(cx_l, dtype=np.int32)))
    comps.sort(key=lambda t: -t[0])
    return comps


def run_render_self_check(obj, sel_polys, face, sdf_png, sdf_uv_name, meta, res=256):
    """在独立临时 Scene 中以 1:1 对齐 face.alignment 的正交相机静默渲染 256×256 自检图（约 0.5~1s，0 场景污染）：
    - 自动隔离头发/眼罩/刘海遮挡，仅渲染脸部 + 可见眼部/下睫毛材质（含原 Alpha 裁剪与贴图下眼线延伸）；
    - 直接测量实际渲染画面中「真实可见下眼眶/下睫毛底边」与「-78° 倒三角亮块顶边」的精确像素间距；
    - 仅在明显顶进眼角/贴死下睫毛或明显偏低掉到脸颊时才给出安全限幅的 delta_y 纠偏量。"""
    t0 = time.perf_counter()
    if obj is None or obj.type != "MESH" or not os.path.exists(sdf_png):
        return {"ok": False, "reason": "invalid_input"}

    orig_mesh = obj.data
    face_poly_set = set(sel_polys)
    face_mat_idxs = {orig_mesh.polygons[pi].material_index for pi in sel_polys}
    base_uv_l = orig_mesh.uv_layers.get("UVMap") or orig_mesh.uv_layers.active
    if base_uv_l is None:
        return {"ok": False, "reason": "no_uv"}
    base_uv_name = base_uv_l.name

    eye_slot_info = {}
    for si, m in enumerate(orig_mesh.materials):
        if si in face_mat_idxs or m is None:
            continue
        img, s_alpha = _extract_mat_base_image_and_alpha(m)
        if _is_visible_eye_slot(m.name, img, s_alpha):
            eye_slot_info[si] = (img, m.name)

    face_base_imgs = {}
    for si in face_mat_idxs:
        if si < len(orig_mesh.materials) and orig_mesh.materials[si]:
            img, _ = _extract_mat_base_image_and_alpha(orig_mesh.materials[si])
            face_base_imgs[si] = img

    keep_polys = [
        p.index for p in orig_mesh.polygons
        if (p.index in face_poly_set) or (p.material_index in eye_slot_info)
    ]
    if not keep_polys or not eye_slot_info:
        return {"ok": False, "reason": "no_eye_slots"}

    _, _, tmp_root = _get_roots()
    os.makedirs(tmp_root, exist_ok=True)
    stamp = int(time.time() * 1000)
    exr1 = os.path.join(tmp_root, f"_chk_mask_{stamp}.exr")
    exr2 = os.path.join(tmp_root, f"_chk_alb_{stamp}.exr")

    tmp_scene = tmp_obj = tmp_mesh = tmp_cam_data = tmp_cam = tmp_world = sdf_img = None
    tmp_mats = []
    try:
        v_map = {}
        new_verts = []
        new_faces = []
        new_mat_ids = []
        eye_idx_to_new = {si: k for k, si in enumerate(sorted(eye_slot_info.keys()), start=1)}

        mw = obj.matrix_world
        for pi in keep_polys:
            p = orig_mesh.polygons[pi]
            fv = []
            for vi in p.vertices:
                nv = v_map.get(vi)
                if nv is None:
                    nv = len(new_verts)
                    v_map[vi] = nv
                    wco = mw @ orig_mesh.vertices[vi].co
                    new_verts.append((wco.x, wco.y, wco.z))
                fv.append(nv)
            new_faces.append(fv)
            new_mat_ids.append(0 if pi in face_poly_set else eye_idx_to_new[p.material_index])

        tmp_mesh = bpy.data.meshes.new("_SRB_CHK_MESH")
        tmp_mesh.from_pydata(new_verts, [], new_faces)
        for uvn in list(dict.fromkeys([base_uv_name, sdf_uv_name])):
            src_uv = orig_mesh.uv_layers.get(uvn)
            if src_uv is None:
                continue
            dst_uv = tmp_mesh.uv_layers.new(name=uvn)
            li_dst = 0
            for pi in keep_polys:
                p = orig_mesh.polygons[pi]
                for li_src in p.loop_indices:
                    dst_uv.data[li_dst].uv = src_uv.data[li_src].uv
                    li_dst += 1
        for i, mid in enumerate(new_mat_ids):
            tmp_mesh.polygons[i].material_index = mid
        tmp_mesh.update()

        sdf_img = bpy.data.images.load(sdf_png, check_existing=False)
        sdf_img.colorspace_settings.name = "Non-Color"

        m_face = _make_check_face_mat(sdf_img, sdf_uv_name)
        tmp_mats.append(m_face)
        tmp_mesh.materials.append(m_face)
        for si in sorted(eye_slot_info.keys()):
            img, _ = eye_slot_info[si]
            me = _make_check_eye_mat(img, base_uv_name)
            tmp_mats.append(me)
            tmp_mesh.materials.append(me)

        tmp_scene = bpy.data.scenes.new("_SRB_CHK_SCENE")
        tmp_obj = bpy.data.objects.new("_SRB_CHK_OBJ", tmp_mesh)
        tmp_scene.collection.objects.link(tmp_obj)

        al = face.alignment
        center = Vector(al["center"])
        right = Vector(al["right"]).normalized()
        up = Vector(al["up"]).normalized()
        forward = Vector(al["forward"]).normalized()
        al_w = max(float(al["width"]), 1e-5)
        al_h = max(float(al["height"]), 1e-5)
        ortho_span = max(al_w, al_h) * 1.04

        tmp_cam_data = bpy.data.cameras.new("_SRB_CHK_CAM")
        tmp_cam_data.type = "ORTHO"
        tmp_cam_data.ortho_scale = ortho_span
        tmp_cam_data.clip_start = 0.001
        tmp_cam_data.clip_end = 10.0
        tmp_cam = bpy.data.objects.new("_SRB_CHK_CAM", tmp_cam_data)
        cam_pos = center + forward * (ortho_span * 2.0)
        tmp_cam.matrix_world = Matrix((
            (right.x, up.x, forward.x, cam_pos.x),
            (right.y, up.y, forward.y, cam_pos.y),
            (right.z, up.z, forward.z, cam_pos.z),
            (0.0,     0.0,  0.0,       1.0),
        ))
        tmp_scene.collection.objects.link(tmp_cam)
        tmp_scene.camera = tmp_cam

        tmp_world = bpy.data.worlds.new("_SRB_CHK_WORLD")
        if hasattr(tmp_world, "use_nodes"):
            try:
                tmp_world.use_nodes = True
            except Exception:
                pass
        if tmp_world.node_tree:
            bg = tmp_world.node_tree.nodes.get("Background")
            if bg:
                bg.inputs[0].default_value = (0.0, 0.0, 0.0, 1.0)
                bg.inputs[1].default_value = 0.0
        tmp_scene.world = tmp_world

        # Blender 4.2+/5.x EEVEE engine compatibility
        try:
            tmp_scene.render.engine = "BLENDER_EEVEE"
        except Exception:
            tmp_scene.render.engine = "BLENDER_EEVEE_NEXT"
        tmp_scene.render.resolution_x = res
        tmp_scene.render.resolution_y = res
        tmp_scene.render.resolution_percentage = 100
        if hasattr(tmp_scene, "eevee"):
            if hasattr(tmp_scene.eevee, "taa_render_samples"):
                tmp_scene.eevee.taa_render_samples = 1
            if hasattr(tmp_scene.eevee, "use_shadows"):
                tmp_scene.eevee.use_shadows = False
            if hasattr(tmp_scene.eevee, "use_raytracing"):
                tmp_scene.eevee.use_raytracing = False
        tmp_scene.view_settings.view_transform = "Raw"
        tmp_scene.render.image_settings.file_format = "OPEN_EXR"
        tmp_scene.render.image_settings.color_mode = "RGB"
        tmp_scene.render.image_settings.color_depth = "32"
        tmp_scene.render.filepath = exr1

        bpy.ops.render.render(scene=tmp_scene.name, write_still=True)

        im1 = bpy.data.images.load(exr1, check_existing=False)
        buf1 = np.empty(res * res * 4, dtype=np.float32)
        im1.pixels.foreach_get(buf1)
        arr1 = buf1.reshape((res, res, 4))
        bpy.data.images.remove(im1)

        # Pass 2: optional face albedo emission to catch painted dark lower eyelines
        face_main_img = next((v for v in face_base_imgs.values() if v is not None), None)
        arr_alb = None
        if face_main_img is not None:
            m_alb = _make_albedo_em_mat(face_main_img, base_uv_name)
            tmp_mats.append(m_alb)
            tmp_mesh.materials[0] = m_alb
            tmp_scene.render.filepath = exr2
            bpy.ops.render.render(scene=tmp_scene.name, write_still=True)
            im2 = bpy.data.images.load(exr2, check_existing=False)
            buf2 = np.empty(res * res * 4, dtype=np.float32)
            im2.pixels.foreach_get(buf2)
            arr_alb = buf2.reshape((res, res, 4))
            bpy.data.images.remove(im2)

        xs_px = np.arange(res, dtype=np.float64)
        ys_px = np.arange(res, dtype=np.float64)
        nx_grid = ((xs_px / (res - 1) - 0.5) * ortho_span) / al_w + 0.5
        ny_grid = ((ys_px / (res - 1) - 0.5) * ortho_span) / al_h + 0.5
        NX, NY = np.meshgrid(nx_grid, ny_grid)

        eye_mask = arr1[:, :, 0] > 0.5
        sdf_r = arr1[:, :, 1]
        sdf_g = arr1[:, :, 2]
        face_mask = (~eye_mask) & ((sdf_r + sdf_g) > 0.02)

        ny_nose = float(meta["ny"])
        mouth_y = float(meta["mouth_y"])

        # === 硬性健康校验 1：整脸有效像素覆盖率 & 单/双通道左右梯度单调性（拦截侧脸/错位/翻面/坏UV） ===
        from .translations import tr
        scale_area = (res / 256.0) ** 2
        if int(face_mask.sum()) < int(250 * scale_area):
            return {
                "ok": False,
                "reason": "low_face_coverage",
                "warning": tr("Too few valid face SDF pixels", "正脸有效 SDF 像素过少"),
                "sec": round(time.perf_counter() - t0, 2),
            }

        is_single_ch = float(np.percentile(np.abs(sdf_r[face_mask] - sdf_g[face_mask]), 95)) < 0.03
        l_core = face_mask & (NX > 0.14) & (NX < 0.44) & (NY > mouth_y) & (NY < 0.75)
        r_core = face_mask & (NX > 0.56) & (NX < 0.86) & (NY > mouth_y) & (NY < 0.75)
        l_cnt, r_cnt = int(l_core.sum()), int(r_core.sum())
        if l_cnt < int(35 * scale_area) or r_cnt < int(35 * scale_area):
            return {
                "ok": False,
                "reason": "incomplete_face_coverage",
                "warning": tr("Incomplete front face coverage (check facing or UV)", "正脸左右覆盖不完整（请检查朝向或UV）"),
                "sec": round(time.perf_counter() - t0, 2),
            }
        sym_cov_ratio = min(l_cnt, r_cnt) / float(max(l_cnt, r_cnt))
        if sym_cov_ratio < 0.55:
            return {
                "ok": False,
                "reason": "asymmetric_face_coverage",
                "warning": tr("Severely asymmetric face coverage (possible bake offset)", "正脸左右覆盖严重不对称（可能烘焙偏移）"),
                "sec": round(time.perf_counter() - t0, 2),
            }

        r_l_med = float(np.median(sdf_r[l_core]))
        r_r_med = float(np.median(sdf_r[r_core]))
        if not (r_l_med < 0.46 and r_r_med > 0.54 and (r_r_med - r_l_med) >= 0.22):
            return {
                "ok": False,
                "reason": "invalid_ltr_gradient",
                "warning": tr(
                    f"Abnormal face gradient (L={r_l_med:.2f}, R={r_r_med:.2f})",
                    f"正脸梯度异常 (L={r_l_med:.2f}, R={r_r_med:.2f})",
                ),
                "sec": round(time.perf_counter() - t0, 2),
            }
        if not is_single_ch:
            g_l_med = float(np.median(sdf_g[l_core]))
            g_r_med = float(np.median(sdf_g[r_core]))
            if not (g_l_med > 0.54 and g_r_med < 0.46 and (g_l_med - g_r_med) >= 0.22):
                return {
                    "ok": False,
                    "reason": "invalid_rtl_gradient",
                    "warning": tr(
                        f"Abnormal dual-channel reverse gradient (L={g_l_med:.2f}, R={g_r_med:.2f})",
                        f"双通道反向梯度异常 (L={g_l_med:.2f}, R={g_r_med:.2f})",
                    ),
                    "sec": round(time.perf_counter() - t0, 2),
                }
        else:
            # 单通道灰度：右半核心区不应出现大面积异常暗洞（如侧脸映射导致的眼窝/背景黑块）
            r_dark_ratio = float((sdf_r[r_core] < 0.30).mean())
            if r_dark_ratio > 0.12:
                return {
                    "ok": False,
                    "reason": "right_face_dark_artifact",
                    "warning": tr(
                        f"Excessive dark artifact on right cheek ({r_dark_ratio*100:.0f}%)",
                        f"右脸灰度异常暗区占比过高 ({r_dark_ratio*100:.0f}%)",
                    ),
                    "sec": round(time.perf_counter() - t0, 2),
                }

        eye_band = eye_mask & (NY > ny_nose + 0.015) & (NY < 0.78) & (NX > 0.08) & (NX < 0.92)
        left_eye = eye_band & (NX < 0.48)
        right_eye = eye_band & (NX > 0.52)

        def _eye_stats(emask):
            comps = [c for c in _connected_components_mask(emask) if c[0] >= 15]
            if not comps:
                return None
            _, my, mx = comps[0]
            all_y, all_x = [my], [mx]
            my_min, my_max = int(my.min()), int(my.max())
            mx_min, mx_max = int(mx.min()), int(mx.max())
            for _, cy, cx in comps[1:]:
                if (int(cx.max()) >= mx_min - 4 and int(cx.min()) <= mx_max + 4
                        and int(cy.max()) >= my_min - 10 and int(cy.min()) <= my_max + 6):
                    all_y.append(cy)
                    all_x.append(cx)
            ay = np.concatenate(all_y)
            ax = np.concatenate(all_x)
            py_bot = int(np.percentile(ay, 3))
            return {
                "area": len(ay),
                "bot_ny": float(ny_grid[py_bot]),
                "cx": float(nx_grid[int(np.median(ax))]),
                "py_min": py_bot,
                "px_min": int(ax.min()),
                "px_max": int(ax.max()),
            }

        def _extend_painted_eyeline(est, side_left):
            if est is None or arr_alb is None:
                return est
            luma = 0.299 * arr_alb[:, :, 0] + 0.587 * arr_alb[:, :, 1] + 0.114 * arr_alb[:, :, 2]
            cheek_m = face_mask & (NY > max(mouth_y + 0.03, est["bot_ny"] - 0.14)) & (NY < est["bot_ny"] - 0.04)
            cheek_m &= (NX < 0.46) if side_left else (NX > 0.54)
            if int(cheek_m.sum()) < 20:
                return est
            skin_l = float(np.median(luma[cheek_m]))
            if skin_l < 0.15:
                return est
            dark_thr = skin_l * 0.62
            py0 = est["py_min"]
            max_drop = max(2, int(round(0.024 * al_h / ortho_span * (res - 1))))
            eye_w_px = max(6, est["px_max"] - est["px_min"] + 1)
            new_py = py0
            for dy in range(1, max_drop + 1):
                r = py0 - dy
                if r < 0:
                    break
                row_slice = slice(max(0, est["px_min"]), min(res, est["px_max"] + 1))
                dark_cnt = int(((luma[r, row_slice] < dark_thr) & face_mask[r, row_slice]).sum())
                if dark_cnt >= max(3, int(0.22 * eye_w_px)):
                    new_py = r
                else:
                    break
            if new_py < py0:
                est = dict(est)
                est["bot_ny"] = float(ny_grid[new_py])
            return est

        le = _extend_painted_eyeline(_eye_stats(left_eye), True)
        re = _extend_painted_eyeline(_eye_stats(right_eye), False)

        min_blob_area = max(18, int(20 * scale_area))
        max_blob_area = int(1400 * scale_area)

        def _find_tri_blob(sdf_ch, side_left, eye_st):
            if eye_st is None:
                return None
            dark_half_x = (NX < 0.48) if side_left else (NX > 0.52)
            sample_m = face_mask & dark_half_x & (NY > mouth_y) & (NY < 0.72)
            if int(sample_m.sum()) < 20 or float(np.median(sdf_ch[sample_m])) > 0.5:
                return None
            for thr in (0.365, 0.385, 0.41):
                lit_in_dark = face_mask & (sdf_ch > thr) & dark_half_x & (NY > mouth_y + 0.01) & (NY < eye_st["bot_ny"] + 0.045)
                best_cand = None
                for area, cy, cx in _connected_components_mask(lit_in_dark):
                    if area < min_blob_area or area > max_blob_area:
                        continue
                    xs_n = nx_grid[cx]
                    ys_n = ny_grid[cy]
                    if side_left and float(xs_n.max()) > 0.475:
                        continue
                    if (not side_left) and float(xs_n.min()) < 0.525:
                        continue
                    tri_w = float(xs_n.max() - xs_n.min())
                    tri_h_det = float(ys_n.max() - ys_n.min())
                    if tri_w < 0.032 or tri_w > 0.30 or tri_h_det < 0.022 or tri_h_det > 0.22:
                        continue
                    tri_cx = float(np.median(xs_n))
                    dist_cx = abs(tri_cx - eye_st["cx"])
                    if dist_cx > 0.14:
                        continue
                    cand = {
                        "area": area,
                        "top_ny": float(np.percentile(ys_n, 97)),
                        "bot_ny": float(np.percentile(ys_n, 3)),
                        "cx": tri_cx,
                        "dist_cx": dist_cx,
                    }
                    if best_cand is None or dist_cx < best_cand["dist_cx"]:
                        best_cand = cand
                if best_cand is not None:
                    return best_cand
            return None

        lt = _find_tri_blob(sdf_r, True, le)
        rt = None if is_single_ch else _find_tri_blob(sdf_g, False, re)

        # === 硬性健康校验 2：双通道必须左右对称同时检出；单通道左脸必须检出 ===
        if not is_single_ch:
            if (le is not None and re is not None) and ((lt is None) != (rt is None)):
                return {
                    "ok": False,
                    "reason": "one_sided_tri_detected",
                    "warning": tr("Eye triangle detected on only one side (possible misalignment)", "仅单侧检测到眼角倒三角（可能烘焙错位）"),
                    "sec": round(time.perf_counter() - t0, 2),
                }

        gaps, eye_bots, tri_tops = [], [], []
        for e_st, t_st in ((le, lt), (re, rt)):
            if e_st and t_st:
                eye_bots.append(e_st["bot_ny"])
                tri_tops.append(t_st["top_ny"])
                gaps.append(e_st["bot_ny"] - t_st["top_ny"])

        if not gaps:
            return {
                "ok": False,
                "reason": "no_eye_or_tri_detected",
                "warning": tr("No valid under-eye triangle detected", "未检测到有效眼角倒三角"),
                "sec": round(time.perf_counter() - t0, 2),
            }
        if len(gaps) == 2 and abs(gaps[0] - gaps[1]) > 0.045:
            return {
                "ok": False,
                "reason": "asymmetric_tri_gap",
                "warning": tr(
                    f"Asymmetric left/right eye triangles ({gaps[0]:.3f} vs {gaps[1]:.3f})",
                    f"左右倒三角高度严重不对称 ({gaps[0]:.3f} vs {gaps[1]:.3f})",
                ),
                "sec": round(time.perf_counter() - t0, 2),
            }

        vis_eye_bot = float(np.mean(eye_bots))
        vis_tri_top = float(np.mean(tri_tops))
        actual_gap = float(np.mean(gaps))
        cheek_h = max(0.070, vis_eye_bot - mouth_y)
        target_gap = float(np.clip(cheek_h * 0.080, 0.011, 0.019))
        raw_dy = actual_gap - target_gap

        need_adjust = False
        delta_y = 0.0
        # 顶眼角/贴死下睫毛时灵敏下移（含穿透被遮顶边的一次到位补偿）；掉脸颊过低时保守上提
        if actual_gap < target_gap * 0.65:
            need_adjust = True
            if actual_gap <= 0.004:
                raw_dy = raw_dy * 1.20 - 0.004
            delta_y = float(np.clip(raw_dy, -0.048, -0.005))
        elif actual_gap > max(0.036, cheek_h * 0.20):
            need_adjust = True
            delta_y = float(np.clip(raw_dy, 0.005, 0.030))

        if need_adjust:
            tri_h = float(meta.get("tri_h", 0.09))
            min_dy_safe = (mouth_y + cheek_h * 0.18) - (vis_tri_top - tri_h)
            if delta_y < min_dy_safe:
                delta_y = float(min(0.0, min_dy_safe))
            if abs(delta_y) < 0.005:
                need_adjust = False
                delta_y = 0.0

        return {
            "ok": True,
            "need_adjust": need_adjust,
            "delta_y": round(delta_y, 4),
            "vis_eye_bot": round(vis_eye_bot, 4),
            "vis_tri_top": round(vis_tri_top, 4),
            "actual_gap": round(actual_gap, 4),
            "target_gap": round(target_gap, 4),
            "sec": round(time.perf_counter() - t0, 2),
        }
    except Exception as e:
        return {"ok": False, "reason": str(e), "sec": round(time.perf_counter() - t0, 2)}
    finally:
        for p_f in (exr1, exr2):
            if os.path.exists(p_f):
                try:
                    os.remove(p_f)
                except Exception:
                    pass
        if tmp_scene:
            try:
                bpy.data.scenes.remove(tmp_scene, do_unlink=True)
            except Exception:
                pass
        if tmp_obj:
            try:
                bpy.data.objects.remove(tmp_obj, do_unlink=True)
            except Exception:
                pass
        if tmp_cam:
            try:
                bpy.data.objects.remove(tmp_cam, do_unlink=True)
            except Exception:
                pass
        if tmp_cam_data:
            try:
                bpy.data.cameras.remove(tmp_cam_data, do_unlink=True)
            except Exception:
                pass
        if tmp_mesh:
            try:
                bpy.data.meshes.remove(tmp_mesh, do_unlink=True)
            except Exception:
                pass
        if tmp_world:
            try:
                bpy.data.worlds.remove(tmp_world, do_unlink=True)
            except Exception:
                pass
        for m in tmp_mats:
            try:
                bpy.data.materials.remove(m, do_unlink=True)
            except Exception:
                pass
        if sdf_img:
            try:
                bpy.data.images.remove(sdf_img)
            except Exception:
                pass

