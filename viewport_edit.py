# SPDX-License-Identifier: GPL-3.0-or-later
"""Interactive 3D viewport GPU overlay editor for dragging, scaling, and vertex-pinching SDF contours."""

import os
import math
import json
import bpy
import gpu
import blf
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from gpu_extras.batch import batch_for_shader
from bpy_extras.view3d_utils import location_3d_to_region_2d, region_2d_to_origin_3d, region_2d_to_vector_3d

from .face_detect import (
    resolve_target_face_mesh_and_polys,
    extract_face_data_safe,
    build_sdf_project_auto,
    _read_scene_tweaks,
    _has_active_tweaks,
    _parse_tri_v_offsets,
    _project_world_pts_to_face,
)

# Preview overlay state shared with bake_ops & ui
_preview_draw_handle = None
_preview_enabled = False

_preview_state = {
    "enabled": False,
    "handler_3d": None,
    "handler_2d": None,
    "obj_name": "",
    "status": "",
}

_preview_cache = {
    "obj_name": "",
    "slots_text": "",
    "face": None,
    "polys": None,
    "bvh": None,
    "base_contours": None,
    "base_tri_verts": None,
    "tweak_key": None,
    "shapes": [],
    "tri_l": [],
    "tri_r": [],
    "tri_l_verts": [],
    "tri_r_verts": [],
    "nose_l": [],
    "nose_r": [],
    "mouth": [],
}


def _format_slots_summary(obj, polys):
    from .bake_ops import _format_slots_summary as _fmt
    return _fmt(obj, polys)

_modal_state = {
    "active": False,
    "hover_part": None,
    "hover_vidx": -1,
    "drag_part": None,
    "drag_vidx": -1,
    "drag_side": 1,
    "start_mouse": (0.0, 0.0),
    "start_tweaks": {},
    "undo_stack": [],
    "redo_stack": [],
}


def _tag_all_view3d_redraw():
    try:
        for wm in bpy.data.window_managers:
            for win in wm.windows:
                for area in win.screen.areas:
                    if area.type == "VIEW_3D":
                        area.tag_redraw()
    except Exception:
        pass


def _sample_contour_2d(contour, steps=7):
    """将闭合轮廓（支持 FREE 贝塞尔手柄与 AUTO 平滑样条）精确采样为 2D (nx, ny) 闭环点列。"""
    pts_spec = contour.get("points") or []
    n = len(pts_spec)
    if n < 3:
        return []

    coords = [np.asarray(p.get("co", [0.0, 0.0]), dtype=np.float64) for p in pts_spec]
    out = []
    for i in range(n):
        p0_spec = pts_spec[i]
        p1_spec = pts_spec[(i + 1) % n]
        p0 = coords[i]
        p1 = coords[(i + 1) % n]

        if p0_spec.get("mode") == "FREE" or p1_spec.get("mode") == "FREE":
            hr = np.asarray(p0_spec.get("right") or [0.0, 0.0], dtype=np.float64)
            hl = np.asarray(p1_spec.get("left") or [0.0, 0.0], dtype=np.float64)
            c0 = p0 + hr
            c1 = p1 + hl
            for s in range(steps):
                t = s / float(steps)
                mt = 1.0 - t
                pt = (mt ** 3) * p0 + 3 * (mt ** 2) * t * c0 + 3 * mt * (t ** 2) * c1 + (t ** 3) * p1
                out.append((float(pt[0]), float(pt[1])))
        else:
            # Catmull-Rom 平滑样条插值（AUTO 平滑曲线）
            pm = coords[(i - 1) % n]
            pp = coords[(i + 2) % n]
            c0 = p0 + (p1 - pm) / 6.0
            c1 = p1 - (pp - p0) / 6.0
            for s in range(steps):
                t = s / float(steps)
                mt = 1.0 - t
                pt = (mt ** 3) * p0 + 3 * (mt ** 2) * t * c0 + 3 * mt * (t ** 2) * c1 + (t ** 3) * p1
                out.append((float(pt[0]), float(pt[1])))
    return out


def _build_face_only_bvh(obj, sel_polys, depsgraph=None):
    """仅为脸部多边形（约 1500~5000 面）构建超轻量世界空间 BVHTree，避免在 20 万+全身网格上反复射线求交。"""
    from mathutils.bvhtree import BVHTree
    eval_obj = obj.evaluated_get(depsgraph) if depsgraph is not None else obj
    mesh = eval_obj.data
    mw = eval_obj.matrix_world
    v_map = {}
    verts_w = []
    polys_l = []
    n_mesh_p = len(mesh.polygons)
    for pi in sel_polys:
        if pi >= n_mesh_p:
            continue
        p = mesh.polygons[pi]
        fv = []
        for vi in p.vertices:
            nv = v_map.get(vi)
            if nv is None:
                nv = len(verts_w)
                v_map[vi] = nv
                verts_w.append(mw @ mesh.vertices[vi].co)
            fv.append(nv)
        if len(fv) >= 3:
            polys_l.append(fv)
    if not polys_l:
        return None
    return BVHTree.FromPolygons(verts_w, polys_l)


def _project_2d_loop_to_face_3d(bvh, face, pts_2d):
    """使用轻量脸部 BVHTree 把归一化 2D 轮廓毫秒级精准吸附到 3D 脸部表面，并沿面朝外微浮极小距离避免 Z-fighting。"""
    if not pts_2d or bvh is None or face is None:
        return [], []
    al = face.alignment
    center = Vector(al["center"])
    right = Vector(al["right"]).normalized()
    up = Vector(al["up"]).normalized()
    forward = Vector(al["forward"]).normalized()
    al_w = max(float(al["width"]), 1e-5)
    al_h = max(float(al["height"]), 1e-5)
    span = max(al_w, al_h)
    push_out = span * 0.0085  # 约 1~1.5mm 微浮，防穿模闪烁
    ray_dir_w = -forward

    proj_pts = face.projected.reshape(-1, 3)
    front_p = proj_pts[proj_pts[:, 2] > -0.02]
    if len(front_p) == 0:
        front_p = proj_pts
    fallback_z = float(np.percentile(front_p[:, 2], 70)) * span

    hits = []
    hit_depths = []
    for nx, ny in pts_2d:
        p_plane = center + right * ((nx - 0.5) * al_w) + up * ((ny - 0.5) * al_h)
        ray_ori_w = p_plane + forward * (span * 1.6)
        loc_w, _nrm, _fidx, _dist = bvh.ray_cast(ray_ori_w, ray_dir_w, span * 3.2)
        if loc_w is not None:
            depth_along_fwd = (loc_w - center).dot(forward)
            hits.append(loc_w + forward * push_out)
            hit_depths.append(depth_along_fwd)
        else:
            hits.append(None)
            hit_depths.append(None)

    valid_d = [d for d in hit_depths if d is not None]
    med_d = float(np.median(valid_d)) if valid_d else fallback_z
    pts_3d = []
    for i, h in enumerate(hits):
        if h is not None:
            pts_3d.append((h.x, h.y, h.z))
        else:
            nx, ny = pts_2d[i]
            p_plane = center + right * ((nx - 0.5) * al_w) + up * ((ny - 0.5) * al_h)
            pw = p_plane + forward * (med_d + push_out)
            pts_3d.append((pw.x, pw.y, pw.z))

    if len(pts_3d) < 3:
        return [], []
    line_pts = pts_3d + [pts_3d[0]]
    cx = sum(p[0] for p in pts_3d) / len(pts_3d)
    cy = sum(p[1] for p in pts_3d) / len(pts_3d)
    cz = sum(p[2] for p in pts_3d) / len(pts_3d)
    c_pt = (cx, cy, cz)
    tri_pts = []
    for i in range(len(pts_3d)):
        tri_pts.append(c_pt)
        tri_pts.append(pts_3d[i])
        tri_pts.append(pts_3d[(i + 1) % len(pts_3d)])
    return line_pts, tri_pts


def _sample_filleted_tri_2d(verts_2d, scale=1.0, fillet=0.31, anchor=None, steps=6):
    """纯 numpy 毫秒级生成与 build_sdf_project_auto 完全一致的圆角倒三角闭环点列（支持任意手捏 3 角点）。"""
    verts = np.asarray(verts_2d, dtype=np.float64)
    if anchor is None:
        ax, ay = float(verts[:, 0].mean()), float(verts[:, 1].mean())
    else:
        ax, ay = float(anchor[0]), float(anchor[1])
    vs = np.array([[ax + (x - ax) * scale, ay + (y - ay) * scale] for x, y in verts], dtype=np.float64)
    fillets = [fillet * 0.96, fillet * 1.04, fillet * 1.08]
    pts_spec = []
    curve_corners = []
    for i in range(3):
        p_prev, p_curr, p_next = vs[(i - 1) % 3], vs[i], vs[(i + 1) % 3]
        f = min(0.42, fillets[i])
        a = p_curr + (p_prev - p_curr) * f
        b = p_curr + (p_next - p_curr) * f
        h_a_left = (p_prev - p_curr) * (0.20 * max(0.05, 1.0 - 2.0 * f))
        h_a_right = (p_curr - a) * 0.66
        h_b_left = (p_curr - b) * 0.66
        h_b_right = (p_next - p_curr) * (0.20 * max(0.05, 1.0 - 2.0 * f))
        pts_spec.append({"co": a.tolist(), "mode": "FREE", "left": h_a_left.tolist(), "right": h_a_right.tolist()})
        pts_spec.append({"co": b.tolist(), "mode": "FREE", "left": h_b_left.tolist(), "right": h_b_right.tolist()})
        # Exact cubic Bezier midpoint (t=0.5) on the filleted corner so handle sits directly ON the contour!
        p1 = a + h_a_right
        p2 = b + h_b_left
        mid_on_curve = 0.125 * a + 0.375 * p1 + 0.375 * p2 + 0.125 * b
        curve_corners.append(mid_on_curve.tolist())
    return _sample_contour_2d({"points": pts_spec}, steps=steps), curve_corners


def _project_single_2d_to_face_3d(bvh, face, nx, ny):
    """将单个归一化 2D 点吸附到 3D 人脸表面（用于可手捏角点手柄渲染）。"""
    lp, _ = _project_2d_loop_to_face_3d(bvh, face, [(nx, ny), (nx + 1e-4, ny), (nx, ny + 1e-4)])
    return lp[0] if lp else None


_modal_hud_handle = None
_hud_font_id = None
_modal_state = {
    "active": False,
    "vertex_mode": False,  # False=极简整体直拖模式，True=手捏倒三角角点改形模式（按 Tab 切换）
    "xform_mode": None,    # None / "GRAB" / "SCALE" / "ROTATE" (Blender 原生 G / S / R 模态变换)
    "hover_part": None,    # "TRI" / "NOSE" / "MOUTH" / None
    "last_part": "TRI",    # 最近一次悬停/操作的五官，空白处按 G/R/S 自动沿用
    "hover_vidx": -1,      # 0/1/2 (外上角/内上角/下尖)
    "hover_side": -1,      # -1=左脸 / +1=右脸
    "drag_part": None,
    "drag_vidx": -1,
    "drag_side": -1,
    "sun_deg": None,
    "status_msg": "",
}


def _get_hud_font_id():
    global _hud_font_id
    if _hud_font_id is not None:
        return _hud_font_id
    try:
        import blf
        for fp in (r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\msyh.ttf", r"C:\Windows\Fonts\simhei.ttf"):
            if os.path.exists(fp):
                fid = blf.load(fp)
                if fid >= 0:
                    _hud_font_id = fid
                    return _hud_font_id
    except Exception:
        pass
    _hud_font_id = 0
    return 0


def rebuild_sdf_preview_cache(context, force_face=False):
    """刷新 3D 视口实时贴脸轮廓与手捏角点缓存（拖动/捏角仅 ~2ms 完成，真 60fps 跟手，100% 与实际烘焙同源）。"""
    scene = getattr(context, "scene", None)
    if scene is None:
        return False

    obj = None
    if not force_face and _preview_cache.get("obj_name"):
        cand = bpy.data.objects.get(_preview_cache["obj_name"])
        if cand is not None and cand.type == "MESH" and cand.name in scene.objects:
            obj = cand

    need_extract = (
        force_face or (obj is None)
        or (_preview_cache.get("face") is None)
        or (_preview_cache.get("bvh") is None)
        or (_preview_cache.get("base_contours") is None)
    )
    if need_extract:
        try:
            obj, polys, _mat = resolve_target_face_mesh_and_polys(context)
            face, _uvs, _uv_name, _auto_uv = extract_face_data_safe(obj, polys, read_only=True)
            depsgraph = context.evaluated_depsgraph_get() if hasattr(context, "evaluated_depsgraph_get") else None
            bvh = _build_face_only_bvh(obj, polys, depsgraph=depsgraph)
            proj0, meta0 = build_sdf_project_auto(face, "_preview", resolution=512, obj=obj, tweaks=None, skip_precheck=True)
            frames = proj0["sweeps"].get("LTR") or proj0["sweeps"].get("ltr") or next(iter(proj0["sweeps"].values()))
            kf35 = min(frames, key=lambda fr: abs(float(fr.get("progress", 0.0)) - 0.35))
            base_contours = {}
            for c in kf35.get("contours", []):
                cname = c.get("name", "")
                if cname in ("Under-Eye Triangle", "Nose Shadow", "Under-Lip Shadow"):
                    pts_l = _sample_contour_2d(c, steps=6)
                    if pts_l:
                        xs = [p[0] for p in pts_l]
                        ys = [p[1] for p in pts_l]
                        ax = float(sum(xs) / len(xs))
                        ay = float(sum(ys) / len(ys))
                        base_contours[cname] = {"pts": pts_l, "anchor": (ax, ay)}
            base_tri_verts = meta0.get("tri_verts") or [[0.20, 0.38], [0.36, 0.39], [0.30, 0.29]]
            base_tri_anchor = meta0.get("tri_anchor") or [0.30, 0.36]
        except Exception as e:
            print("[SDF 3D预览] 无法提取当前脸部:", e)
            _preview_cache["shapes"] = []
            return False
        _preview_cache["obj_name"] = obj.name
        _preview_cache["slots_text"] = _format_slots_summary(obj, polys)
        _preview_cache["face"] = face
        _preview_cache["polys"] = polys
        _preview_cache["bvh"] = bvh
        _preview_cache["base_contours"] = base_contours
        _preview_cache["base_tri_verts"] = base_tri_verts
        _preview_cache["base_tri_anchor"] = base_tri_anchor

    face = _preview_cache["face"]
    bvh = _preview_cache["bvh"]
    base_contours = _preview_cache["base_contours"]
    base_tri_verts = _preview_cache.get("base_tri_verts")
    base_tri_anchor = _preview_cache.get("base_tri_anchor")
    tw = _read_scene_tweaks(scene)
    v_off = _parse_tri_v_offsets(tw.get("tri_v_offsets"))
    v_key = tuple((round(p[0], 4), round(p[1], 4)) for p in v_off)
    tkey = (
        _preview_cache["obj_name"],
        round(tw["tri_dy"], 5), round(tw["tri_dx"], 5), round(tw["tri_scale"], 4), v_key,
        round(tw["nose_dy"], 5), round(tw["nose_scale"], 4),
        round(tw["mouth_dy"], 5), round(tw["mouth_scale"], 4),
    )
    if (not force_face) and _preview_cache.get("tweak_key") == tkey and _preview_cache.get("shapes"):
        return True

    STYLE_MAP = {
        "Under-Eye Triangle": ("TRI",   (0.05, 0.90, 1.00, 0.96), (0.05, 0.90, 1.00, 0.16), True,  2.5),
        "Nose Shadow":        ("NOSE",  (1.00, 0.62, 0.10, 0.96), (1.00, 0.62, 0.10, 0.16), True,  2.2),
        "Under-Lip Shadow":   ("MOUTH", (1.00, 0.25, 0.72, 0.96), (1.00, 0.25, 0.72, 0.18), False, 2.2),
    }

    shapes = []
    tri_handles_3d = []  # [{"vidx": i, "side": -1/+1, "pos3d": (x,y,z)}]
    for cname, info in base_contours.items():
        part_id, line_col, fill_col, do_mirror, lw = STYLE_MAP[cname]
        ax, ay = info["anchor"]
        pts_raw = info["pts"]
        if cname == "Under-Eye Triangle" and base_tri_verts:
            sc_t = tw["tri_scale"]
            dx, dy = tw["tri_dx"], tw["tri_dy"]
            cur_v = [
                [float(np.clip(base_tri_verts[i][0] + dx + v_off[i][0], 0.04, 0.45)),
                 float(np.clip(base_tri_verts[i][1] + dy + v_off[i][1], 0.08, 0.72))]
                for i in range(3)
            ]
            has_ve = any(abs(p[0]) > 1e-4 or abs(p[1]) > 1e-4 for p in v_off)
            anc = None if has_ve else (base_tri_anchor[0] + dx, base_tri_anchor[1] + dy)
            pts_l, scaled_v = _sample_filleted_tri_2d(cur_v, scale=sc_t, fillet=0.31, anchor=anc, steps=6)
            for vi, (vx, vy) in enumerate(scaled_v):
                p3_l = _project_single_2d_to_face_3d(bvh, face, vx, vy)
                if p3_l:
                    tri_handles_3d.append({"vidx": vi, "side": -1, "pos3d": p3_l})
                p3_r = _project_single_2d_to_face_3d(bvh, face, 1.0 - vx, vy)
                if p3_r:
                    tri_handles_3d.append({"vidx": vi, "side": 1, "pos3d": p3_r})
        elif cname == "Nose Shadow":
            dy = tw["nose_dy"]
            sc_n = tw["nose_scale"]
            pts_l = [(ax + (x - ax) * sc_n, ay + (y - ay) * sc_n + dy) for (x, y) in pts_raw]
        else:  # Under-Lip Shadow
            sc_m = tw["mouth_scale"]
            dy = tw["mouth_dy"]
            pts_l = [(ax + (x - ax) * sc_m, y + dy) for (x, y) in pts_raw]

        lp, tp = _project_2d_loop_to_face_3d(bvh, face, pts_l)
        if lp:
            shapes.append({"name": cname, "part": part_id, "side": -1, "line_pts": lp, "tri_pts": tp, "line_col": line_col, "fill_col": fill_col, "lw": lw})
        if do_mirror:
            pts_r = [(1.0 - x, y) for (x, y) in reversed(pts_l)]
            lp_r, tp_r = _project_2d_loop_to_face_3d(bvh, face, pts_r)
            if lp_r:
                shapes.append({"name": cname + "_R", "part": part_id, "side": 1, "line_pts": lp_r, "tri_pts": tp_r, "line_col": line_col, "fill_col": fill_col, "lw": lw})

    _preview_cache["tweak_key"] = tkey
    _preview_cache["shapes"] = shapes
    _preview_cache["tri_handles_3d"] = tri_handles_3d
    return True


def _draw_sdf_preview_3d():
    """SpaceView3D POST_VIEW GPU 回调：绘制半透明填充 + 抗锯齿亮色五官阴影轮廓 + 交互悬停高亮与手捏角点手柄。"""
    if not _preview_cache.get("enabled"):
        return
    shapes = _preview_cache.get("shapes")
    if not shapes:
        return
    try:
        import gpu
        from gpu_extras.batch import batch_for_shader
    except Exception:
        return

    region = bpy.context.region
    vp_size = (float(region.width), float(region.height)) if region else (1920.0, 1080.0)

    try:
        sh_fill = gpu.shader.from_builtin("UNIFORM_COLOR")
    except Exception:
        return
    try:
        sh_line = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
        use_poly = True
    except Exception:
        sh_line = sh_fill
        use_poly = False

    active_part = _modal_state["drag_part"] or _modal_state["hover_part"] if _modal_state["active"] else None

    # 背面视角自动隐藏（从后脑勺看时不透出五官轮廓；正/侧脸看时关深度测试，100% 杜绝凸脸颊曲面切穿半透明填充！）
    rv3d = getattr(bpy.context, "region_data", None)
    face = _preview_cache.get("face")
    if rv3d is not None and face is not None:
        try:
            fwd = Vector(face.alignment["forward"]).normalized()
            cam_dir = (rv3d.view_matrix.inverted().to_3x3() @ Vector((0.0, 0.0, 1.0))).normalized()
            if cam_dir.dot(fwd) < -0.15:
                return
        except Exception:
            pass

    gpu.state.blend_set("ALPHA")
    gpu.state.depth_test_set("NONE")
    gpu.state.depth_mask_set(False)
    try:
        for sh in shapes:
            is_hi = (active_part is not None and sh.get("part") == active_part)
            fcol = sh["fill_col"]
            if is_hi:
                fcol = (fcol[0], fcol[1], fcol[2], min(0.38, fcol[3] + 0.18))
            if sh["tri_pts"]:
                batch_f = batch_for_shader(sh_fill, "TRIS", {"pos": sh["tri_pts"]})
                sh_fill.bind()
                sh_fill.uniform_float("color", fcol)
                batch_f.draw(sh_fill)
            if sh["line_pts"]:
                batch_l = batch_for_shader(sh_line, "LINE_STRIP", {"pos": sh["line_pts"]})
                sh_line.bind()
                sh_line.uniform_float("color", (1.0, 1.0, 1.0, 1.0) if is_hi else sh["line_col"])
                if use_poly:
                    sh_line.uniform_float("viewportSize", vp_size)
                    sh_line.uniform_float("lineWidth", float(sh.get("lw", 2.4)) + (1.8 if is_hi else 0.0))
                batch_l.draw(sh_line)

        # Vertex handles are rendered as crisp 2D TRIS circles in _draw_sdf_hud_2d (POST_PIXEL)
        # so they stay sharp across OpenGL/Vulkan/Metal and Blender 5.3+ where glPointSize is ignored.
    finally:
        gpu.state.depth_mask_set(True)
        gpu.state.depth_test_set("NONE")
        gpu.state.blend_set("NONE")


def _draw_sdf_hud_2d():
    """SpaceView3D POST_PIXEL 回调：视口左下角超轻巧单行状态微胶囊（绝不遮挡画面；完整快捷键已放至 Blender 原生底部状态栏）。"""
    if not _modal_state.get("active"):
        return
    try:
        import gpu, blf
        from gpu_extras.batch import batch_for_shader
    except Exception:
        return

    region = bpy.context.region
    if not region or region.width < 200:
        return
    fid = _get_hud_font_id()

    from .translations import tr
    xm = _modal_state.get("xform_mode")
    part_map = {
        "TRI": tr("Eye Triangle [Cyan]", "眼角倒三角 [青]"),
        "NOSE": tr("Nose Shadow [Orange]", "水滴鼻影 [橙]"),
        "MOUTH": tr("Lip Shadow [Pink]", "下唇阴影 [粉]"),
    }
    if xm == "ROTATE":
        badge = tr("● Rotate Triangle (R)  |  LMB Confirm · RMB/ESC Cancel", "● 旋转倒三角 (R)  |  左键确认 · 右键/ESC 取消")
        accent = (1.00, 0.86, 0.18, 0.96)
    elif xm == "SCALE":
        pname = part_map.get(_modal_state.get("drag_part") or "TRI", tr("Feature", "五官"))
        badge = tr(f"● Scale {pname} (S)  |  LMB Confirm · RMB/ESC Cancel", f"● 缩放 {pname} (S)  |  左键确认 · 右键/ESC 取消")
        accent = (0.35, 0.95, 0.65, 0.96)
    elif xm == "GRAB":
        pname = part_map.get(_modal_state.get("drag_part") or "TRI", tr("Feature", "五官"))
        badge = tr(f"● Move {pname} (G)  |  LMB Confirm · RMB/ESC Cancel", f"● 移动 {pname} (G)  |  左键确认 · 右键/ESC 取消")
        accent = (0.25, 0.88, 1.00, 0.96)
    elif _modal_state["vertex_mode"]:
        vnames = [tr("Outer Top", "外上角"), tr("Inner Top", "内上角"), tr("Bottom Tip", "下尖角")]
        vi = _modal_state["drag_vidx"] if _modal_state["drag_vidx"] >= 0 else _modal_state["hover_vidx"]
        detail = tr(f"Vertex: {vnames[vi]}", f"捏形：{vnames[vi]}") if 0 <= vi < 3 else tr("Drag cyan dots · R Rotate · S Scale", "拖青色角点捏形 · R旋转 · S缩放")
        badge = tr(f"● Vertex Edit  |  {detail}", f"● 手捏角点  |  {detail}")
        accent = (0.15, 0.92, 1.0, 0.95)
    else:
        cur_p = _modal_state["drag_part"] or _modal_state["hover_part"]
        detail = part_map.get(cur_p, tr("G Move · R Rotate Tri · S Scale · Tab Vertices", "G移动 · R旋转倒三角 · S缩放 · Tab角点"))
        badge = tr(f"● SDF Edit  |  {detail}", f"● SDF 拖调  |  {detail}")
        accent = (0.40, 0.85, 1.0, 0.92)

    if _modal_state.get("status_msg"):
        badge += f"  ·  {_modal_state['status_msg']}"

    blf.size(fid, 12)
    tw, _th = blf.dimensions(fid, badge)
    pad_x = 12.0
    box_w = min(float(region.width) - 36.0, tw + pad_x * 2.0)
    box_h = 28.0
    x0 = 18.0
    y0 = 16.0
    y1 = y0 + box_h

    sh = gpu.shader.from_builtin("UNIFORM_COLOR")
    bg_tris = [(x0, y0), (x0 + box_w, y0), (x0 + box_w, y1), (x0, y0), (x0 + box_w, y1), (x0, y1)]
    bar_tris = [(x0, y0), (x0 + 3.0, y0), (x0 + 3.0, y1), (x0, y0), (x0 + 3.0, y1), (x0, y1)]
    gpu.state.blend_set("ALPHA")
    try:
        # Draw crisp 2D circular vertex handles in Vertex Edit mode (Vulkan/OpenGL/Metal safe!)
        if _modal_state["vertex_mode"] and _preview_cache.get("enabled"):
            handles = _preview_cache.get("tri_handles_3d") or []
            rv3d = getattr(bpy.context, "region_data", None)
            face = _preview_cache.get("face")
            front_facing = True
            if rv3d is not None and face is not None:
                try:
                    fwd = Vector(face.alignment["forward"]).normalized()
                    cam_dir = (rv3d.view_matrix.inverted().to_3x3() @ Vector((0.0, 0.0, 1.0))).normalized()
                    if cam_dir.dot(fwd) < -0.15:
                        front_facing = False
                except Exception:
                    pass
            if handles and rv3d is not None and front_facing:
                from bpy_extras.view3d_utils import location_3d_to_region_2d
                sel_vi = _modal_state["drag_vidx"] if _modal_state["drag_vidx"] >= 0 else _modal_state["hover_vidx"]
                segs = 16
                ring_tris = []
                norm_tris = []
                hi_tris = []
                for h in handles:
                    p2 = location_3d_to_region_2d(region, rv3d, Vector(h["pos3d"]))
                    if p2 is None:
                        continue
                    cx_p, cy_p = float(p2.x), float(p2.y)
                    is_hi = (h["vidx"] == sel_vi)
                    r_out = 10.5 if is_hi else 8.0
                    r_in = 7.8 if is_hi else 5.6
                    dst_in = hi_tris if is_hi else norm_tris
                    for si in range(segs):
                        a0 = 2.0 * math.pi * si / segs
                        a1 = 2.0 * math.pi * (si + 1) / segs
                        c0, s0 = math.cos(a0), math.sin(a0)
                        c1, s1 = math.cos(a1), math.sin(a1)
                        ring_tris.extend([(cx_p, cy_p), (cx_p + r_out * c0, cy_p + r_out * s0), (cx_p + r_out * c1, cy_p + r_out * s1)])
                        dst_in.extend([(cx_p, cy_p), (cx_p + r_in * c0, cy_p + r_in * s0), (cx_p + r_in * c1, cy_p + r_in * s1)])
                sh.bind()
                if ring_tris:
                    sh.uniform_float("color", (0.04, 0.06, 0.10, 0.92))
                    batch_for_shader(sh, "TRIS", {"pos": ring_tris}).draw(sh)
                if norm_tris:
                    sh.uniform_float("color", (0.12, 0.96, 1.00, 1.00))
                    batch_for_shader(sh, "TRIS", {"pos": norm_tris}).draw(sh)
                if hi_tris:
                    sh.uniform_float("color", (1.00, 0.92, 0.12, 1.00))
                    batch_for_shader(sh, "TRIS", {"pos": hi_tris}).draw(sh)

        b_bg = batch_for_shader(sh, "TRIS", {"pos": bg_tris})
        sh.bind()
        sh.uniform_float("color", (0.07, 0.08, 0.10, 0.72))
        b_bg.draw(sh)
        b_bar = batch_for_shader(sh, "TRIS", {"pos": bar_tris})
        sh.bind()
        sh.uniform_float("color", accent)
        b_bar.draw(sh)
    finally:
        gpu.state.blend_set("NONE")

    blf.color(fid, 0.94, 0.97, 1.0, 0.96)
    blf.position(fid, x0 + pad_x, y0 + 9.0, 0.0)
    blf.draw(fid, badge)


def _enable_preview_overlay(context, force_face=False):
    global _preview_draw_handle
    ok = rebuild_sdf_preview_cache(context, force_face=force_face)
    if not ok:
        return False
    _preview_cache["enabled"] = True
    if _preview_draw_handle is None and not bpy.app.background:
        _preview_draw_handle = bpy.types.SpaceView3D.draw_handler_add(_draw_sdf_preview_3d, (), "WINDOW", "POST_VIEW")
    _tag_all_view3d_redraw()
    return True


def _disable_preview_overlay():
    global _preview_draw_handle, _modal_hud_handle
    _modal_state["active"] = False
    _preview_cache["enabled"] = False
    _preview_cache["shapes"] = []
    _preview_cache["tri_handles_3d"] = []
    _preview_cache["face"] = None
    _preview_cache["polys"] = None
    _preview_cache["bvh"] = None
    _preview_cache["base_contours"] = None
    _preview_cache["tweak_key"] = None
    _preview_cache["obj_name"] = None
    if _preview_draw_handle is not None:
        try:
            bpy.types.SpaceView3D.draw_handler_remove(_preview_draw_handle, "WINDOW")
        except Exception:
            pass
        _preview_draw_handle = None
    if _modal_hud_handle is not None:
        try:
            bpy.types.SpaceView3D.draw_handler_remove(_modal_hud_handle, "WINDOW")
        except Exception:
            pass
        _modal_hud_handle = None
    _tag_all_view3d_redraw()


def _point_in_poly_2d(px, py, poly):
    inside = False
    n = len(poly)
    if n < 3:
        return False
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > py) != (yj > py)) and (px < (xj - xi) * (py - yi) / ((yj - yi) + 1e-9) + xi):
            inside = not inside
        j = i
    return inside


def _min_dist_to_poly_2d(px, py, poly):
    best = 1e9
    for x, y in poly:
        d = math.hypot(px - x, py - y)
        if d < best:
            best = d
    return best


class AFSB_OT_interactive_sdf_edit(bpy.types.Operator):
    """Interactive 3D viewport SDF editor: G move, R rotate triangle, S scale, Tab pinch vertices, Left/Right rotate sun"""
    bl_idname = "afsb.interactive_sdf_edit"
    bl_label = "Interactive Viewport SDF Edit"
    bl_options = {"REGISTER"}

    @classmethod
    def description(cls, context, properties):
        from .translations import tr
        return tr(
            "Enter 3D viewport interactive SDF editor: G/LMB move, R rotate eye triangle, S scale, Tab pinch vertices, Left/Right rotate sun, ESC exit",
            "进入 3D 视口交互式 SDF 拖调：G/左键移动、R 旋转倒三角、S 缩放、Tab 手捏角点、←→ 转太阳光、ESC 退出",
        )

    def _screen_basis(self, context):
        from bpy_extras.view3d_utils import location_3d_to_region_2d
        region = context.region
        rv3d = context.region_data
        face = _preview_cache.get("face")
        if not region or not rv3d or face is None:
            return None
        al = face.alignment
        c = Vector(al["center"])
        r = Vector(al["right"]).normalized()
        u = Vector(al["up"]).normalized()
        w = max(float(al["width"]), 1e-5)
        h = max(float(al["height"]), 1e-5)
        p0 = location_3d_to_region_2d(region, rv3d, c)
        px = location_3d_to_region_2d(region, rv3d, c + r * w)
        py = location_3d_to_region_2d(region, rv3d, c + u * h)
        if p0 is None or px is None or py is None:
            return None
        return (px - p0, py - p0)

    def _hit_test(self, context, mx, my):
        from bpy_extras.view3d_utils import location_3d_to_region_2d
        region = context.region
        rv3d = context.region_data
        if not region or not rv3d:
            return None, -1, -1
        # 手捏角点模式下优先检测倒三角 6 个角点（左右各 3 个）
        if _modal_state["vertex_mode"]:
            best_d = 18.0
            best_h = None
            for h in (_preview_cache.get("tri_handles_3d") or []):
                p2 = location_3d_to_region_2d(region, rv3d, Vector(h["pos3d"]))
                if p2 is not None:
                    d = math.hypot(mx - p2.x, my - p2.y)
                    if d < best_d:
                        best_d = d
                        best_h = h
            if best_h is not None:
                return "TRI", best_h["vidx"], best_h["side"]
            return None, -1, -1

        # 整体贴纸模式：检测鼠标是否落在任一五官阴影多边形内或边缘 12px 内
        best_near = (14.0, None, -1)
        for sh in (_preview_cache.get("shapes") or []):
            pts2 = []
            for p3 in sh["line_pts"][:-1]:
                p2 = location_3d_to_region_2d(region, rv3d, Vector(p3))
                if p2 is not None:
                    pts2.append((p2.x, p2.y))
            if len(pts2) < 3:
                continue
            if _point_in_poly_2d(mx, my, pts2):
                return sh["part"], -1, sh.get("side", -1)
            d = _min_dist_to_poly_2d(mx, my, pts2)
            if d < best_near[0]:
                best_near = (d, sh["part"], sh.get("side", -1))
        if best_near[1] is not None:
            return best_near[1], -1, best_near[2]
        return None, -1, -1

    def _snapshot_tweaks(self, sc):
        return {
            "tri_dy": float(sc.afsb_tweak_tri_dy),
            "tri_dx": float(sc.afsb_tweak_tri_dx),
            "tri_scale": float(sc.afsb_tweak_tri_scale),
            "tri_v_json": str(sc.afsb_tweak_tri_v_json),
            "nose_dy": float(sc.afsb_tweak_nose_dy),
            "nose_scale": float(sc.afsb_tweak_nose_scale),
            "mouth_dy": float(sc.afsb_tweak_mouth_dy),
            "mouth_scale": float(sc.afsb_tweak_mouth_scale),
        }

    def _restore_tweaks(self, sc, snap):
        sc.afsb_tweak_tri_dy = snap["tri_dy"]
        sc.afsb_tweak_tri_dx = snap["tri_dx"]
        sc.afsb_tweak_tri_scale = snap["tri_scale"]
        sc.afsb_tweak_tri_v_json = snap["tri_v_json"]
        sc.afsb_tweak_nose_dy = snap["nose_dy"]
        sc.afsb_tweak_nose_scale = snap["nose_scale"]
        sc.afsb_tweak_mouth_dy = snap["mouth_dy"]
        sc.afsb_tweak_mouth_scale = snap["mouth_scale"]

    def _push_undo(self, sc):
        snap = self._snapshot_tweaks(sc)
        if not self._undo_stack or self._undo_stack[-1] != snap:
            self._undo_stack.append(snap)
            if len(self._undo_stack) > 60:
                self._undo_stack.pop(0)
            self._redo_stack.clear()

    def _set_status_bar(self, context, clear=False):
        try:
            ws = getattr(context, "workspace", None)
            if ws is None:
                return
            if clear:
                ws.status_text_set(None)
            else:
                from .translations import tr
                if _modal_state["vertex_mode"]:
                    ws.status_text_set(tr(
                        "[SDF Vertex Edit]  LMB/G: Move Vertex  |  R: Rotate Tri  |  S: Scale  |  Tab: Whole/Vertex  |  Alt+R: Reset  |  Ctrl+Z: Undo  |  Left/Right: Sun  |  P: 512px Preview  |  Enter: Bake  |  ESC: Exit",
                        "[SDF 手捏角点]  左键/G: 捏角  |  R: 旋转倒三角  |  S: 缩放  |  Tab: 整体/角点  |  Alt+R: 重置  |  Ctrl+Z: 撤销  |  ←→: 转太阳光  |  P: 512预览  |  Enter: 烘焙  |  ESC: 退出",
                    ))
                else:
                    ws.status_text_set(tr(
                        "[SDF Viewport Edit]  G/LMB: Move  |  R: Rotate Tri  |  S: Scale  |  Tab: Vertices  |  Alt+R: Reset  |  Ctrl+Z: Undo  |  Left/Right: Sun  |  P: 512px Preview  |  Enter: Bake  |  ESC: Exit",
                        "[SDF 整体拖调]  G/左键: 移动  |  R: 旋转倒三角  |  S: 缩放  |  Tab: 整体/角点  |  Alt+R: 重置  |  Ctrl+Z: 撤销  |  ←→: 转太阳光  |  P: 512预览  |  Enter: 烘焙  |  ESC: 退出",
                    ))
        except Exception:
            pass

    def _part_center_2d(self, context, part, side):
        """计算目标五官色块在 2D 屏幕上的几何中心（用于 Blender 原生 S 缩放 / R 旋转锚点）。"""
        from bpy_extras.view3d_utils import location_3d_to_region_2d
        region = context.region
        rv3d = context.region_data
        if not region or not rv3d:
            return None
        cand = None
        for sh in (_preview_cache.get("shapes") or []):
            if sh.get("part") == part:
                if sh.get("side") == side:
                    cand = sh
                    break
                if cand is None:
                    cand = sh
        if cand is None or not cand.get("line_pts"):
            return None
        pts = cand["line_pts"][:-1] if len(cand["line_pts"]) > 1 else cand["line_pts"]
        p2s = []
        for p3 in pts:
            p2 = location_3d_to_region_2d(region, rv3d, Vector(p3))
            if p2 is not None:
                p2s.append(p2)
        if not p2s:
            return None
        return Vector((sum(p.x for p in p2s) / len(p2s), sum(p.y for p in p2s) / len(p2s)))

    def _start_xform(self, context, mode, mx, my):
        """进入 Blender 原生 G(移动) / S(缩放) / R(旋转倒三角) 模态变换。"""
        sc = context.scene
        part, vidx, side = self._hit_test(context, mx, my)
        if mode == "ROTATE":
            # 旋转作用于眼角倒三角（左右自动对称）；记住鼠标所在左右侧以保证旋转方向跟手
            part = "TRI"
            vidx = -1
            if side not in (-1, 1):
                c_l = self._part_center_2d(context, "TRI", -1)
                c_r = self._part_center_2d(context, "TRI", 1)
                if c_l and c_r:
                    side = -1 if math.hypot(mx - c_l.x, my - c_l.y) <= math.hypot(mx - c_r.x, my - c_r.y) else 1
                else:
                    side = -1
        else:
            if part is None:
                part = _modal_state.get("hover_part") or _modal_state.get("last_part") or "TRI"
                side = _modal_state.get("hover_side", -1)
                vidx = -1

        self._push_undo(sc)
        self._xform_cancel_snap = self._snapshot_tweaks(sc)
        _modal_state["xform_mode"] = mode
        _modal_state["drag_part"] = part
        _modal_state["drag_vidx"] = vidx if mode == "GRAB" else -1
        _modal_state["drag_side"] = side
        _modal_state["last_part"] = part
        _modal_state["status_msg"] = ""

        self._drag_m0 = (mx, my)
        pivot2d = self._part_center_2d(context, part, side) or Vector((mx - 40.0, my))
        self._xform_pivot2d = pivot2d
        self._xform_r0 = max(12.0, math.hypot(mx - pivot2d.x, my - pivot2d.y))
        self._xform_ang0 = math.atan2(my - pivot2d.y, mx - pivot2d.x)

        # 记录变换起点参数（包含当前实际倒三角 3 角点 2D 坐标，供 R 刚体旋转）
        base_v = _preview_cache.get("base_tri_verts") or [[0.20, 0.38], [0.36, 0.39], [0.30, 0.29]]
        v_off0 = _parse_tri_v_offsets(sc.afsb_tweak_tri_v_json)
        dx0 = sc.afsb_tweak_tri_dx / 100.0
        dy0 = sc.afsb_tweak_tri_dy / 100.0
        cur_v0 = [[base_v[i][0] + dx0 + v_off0[i][0], base_v[i][1] + dy0 + v_off0[i][1]] for i in range(3)]
        cx_v = sum(p[0] for p in cur_v0) / 3.0
        cy_v = sum(p[1] for p in cur_v0) / 3.0

        self._drag_init = {
            "tri_dy": sc.afsb_tweak_tri_dy,
            "tri_dx": sc.afsb_tweak_tri_dx,
            "tri_scale": sc.afsb_tweak_tri_scale,
            "nose_dy": sc.afsb_tweak_nose_dy,
            "nose_scale": sc.afsb_tweak_nose_scale,
            "mouth_dy": sc.afsb_tweak_mouth_dy,
            "mouth_scale": sc.afsb_tweak_mouth_scale,
            "v_off": v_off0,
            "base_v": [list(p) for p in base_v],
            "cur_v0": cur_v0,
            "tri_c0": (cx_v, cy_v),
        }
        _tag_all_view3d_redraw()

    def _end_xform(self, context, cancel=False):
        sc = context.scene
        if cancel and getattr(self, "_xform_cancel_snap", None) is not None:
            self._restore_tweaks(sc, self._xform_cancel_snap)
            if self._undo_stack and self._undo_stack[-1] == self._xform_cancel_snap:
                self._undo_stack.pop()
            _modal_state["status_msg"] = "已取消本次变换"
        _modal_state["xform_mode"] = None
        _modal_state["drag_part"] = None
        _modal_state["drag_vidx"] = -1
        self._xform_cancel_snap = None
        _tag_all_view3d_redraw()

    def _finish(self, context, launch_bake=False):
        self._set_status_bar(context, clear=True)
        _disable_preview_overlay()
        _modal_state["xform_mode"] = None
        _modal_state["drag_part"] = None
        _modal_state["drag_vidx"] = -1
        _modal_state["hover_part"] = None
        _modal_state["hover_vidx"] = -1
        _tag_all_view3d_redraw()
        if launch_bake:
            try:
                bpy.ops.afsb.auto_bake_face_sdf()
            except Exception as e:
                print("[可视化编辑] 启动烘焙异常:", e)
        return {"FINISHED"}

    def invoke(self, context, event):
        global _modal_hud_handle
        if context.area is None or context.area.type != "VIEW_3D":
            self.report({"WARNING"}, "Please invoke Viewport Edit from the 3D Viewport N-panel")
            return {"CANCELLED"}
        if not _enable_preview_overlay(context, force_face=True):
            self.report({"WARNING"}, "Please select a character mesh containing a face first")
            return {"CANCELLED"}

        _modal_state["active"] = True
        _modal_state["vertex_mode"] = False
        _modal_state["xform_mode"] = None
        _modal_state["hover_part"] = None
        _modal_state["last_part"] = "TRI"
        _modal_state["hover_vidx"] = -1
        _modal_state["drag_part"] = None
        _modal_state["drag_vidx"] = -1
        _modal_state["status_msg"] = ""
        self._drag_m0 = (0.0, 0.0)
        self._xform_cancel_snap = None
        self._drag_init = {}
        self._undo_stack = []
        self._redo_stack = []

        if _modal_hud_handle is None and not bpy.app.background:
            _modal_hud_handle = bpy.types.SpaceView3D.draw_handler_add(_draw_sdf_hud_2d, (), "WINDOW", "POST_PIXEL")
        self._set_status_bar(context, clear=False)
        context.window_manager.modal_handler_add(self)
        _tag_all_view3d_redraw()
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        if not _modal_state.get("active") or not _preview_cache.get("enabled"):
            return self._finish(context, launch_bake=False)

        sc = context.scene
        mx, my = float(event.mouse_region_x), float(event.mouse_region_y)

        # Ctrl+Z 多步撤销 / Ctrl+Shift+Z 或 Ctrl+Y 重做（支持撤销拖动、捏角、缩放与 R 键重置！）
        if event.ctrl and event.value == "PRESS" and event.type in ("Z", "Y"):
            is_redo = (event.type == "Y") or (event.type == "Z" and event.shift)
            if is_redo:
                if self._redo_stack:
                    self._undo_stack.append(self._snapshot_tweaks(sc))
                    self._restore_tweaks(sc, self._redo_stack.pop())
                    _modal_state["status_msg"] = f"已重做 (可撤销 {len(self._undo_stack)} 步)"
                else:
                    _modal_state["status_msg"] = "没有可重做的步骤"
            else:
                if self._undo_stack:
                    self._redo_stack.append(self._snapshot_tweaks(sc))
                    self._restore_tweaks(sc, self._undo_stack.pop())
                    _modal_state["status_msg"] = f"已撤销 (剩余 {len(self._undo_stack)} 步)"
                else:
                    _modal_state["status_msg"] = "已退回进入编辑时的初始状态"
            _tag_all_view3d_redraw()
            return {"RUNNING_MODAL"}

        # 正在执行 G / S / R 模态变换时：左键/Enter确认，右键/ESC取消还原（不退出编辑！）
        xm = _modal_state.get("xform_mode")
        if xm is not None:
            if event.type in ("LEFTMOUSE", "RET", "NUMPAD_ENTER", "SPACE") and event.value == "PRESS":
                self._end_xform(context, cancel=False)
                return {"RUNNING_MODAL"}
            if event.type in ("RIGHTMOUSE", "ESC") and event.value == "PRESS":
                self._end_xform(context, cancel=True)
                return {"RUNNING_MODAL"}
            if event.type == "MOUSEMOVE":
                if xm == "ROTATE":
                    ang = math.atan2(my - self._xform_pivot2d.y, mx - self._xform_pivot2d.x)
                    da = ang - self._xform_ang0
                    # 包裹到 (-pi, pi]
                    while da > math.pi:
                        da -= 2.0 * math.pi
                    while da < -math.pi:
                        da += 2.0 * math.pi
                    # 左脸(side=-1)与右脸(side=+1)在归一化 2D 坐标中镜像，使鼠标旋转方向严格跟手！
                    side_sign = -float(_modal_state.get("drag_side", -1))
                    rot_a = da * side_sign
                    face = _preview_cache.get("face")
                    aspect = (float(face.alignment["width"]) / max(float(face.alignment["height"]), 1e-5)) if face else 1.0
                    ca, sa = math.cos(rot_a), math.sin(rot_a)
                    cx_v, cy_v = self._drag_init["tri_c0"]
                    dx0 = self._drag_init["tri_dx"] / 100.0
                    dy0 = self._drag_init["tri_dy"] / 100.0
                    base_v = self._drag_init["base_v"]
                    cur_v0 = self._drag_init["cur_v0"]
                    new_v_off = []
                    for i in range(3):
                        rx = (cur_v0[i][0] - cx_v) * aspect
                        ry = (cur_v0[i][1] - cy_v)
                        nx = cx_v + (rx * ca - ry * sa) / max(aspect, 1e-4)
                        ny = cy_v + (rx * sa + ry * ca)
                        ox = round(float(np.clip(nx - base_v[i][0] - dx0, -0.14, 0.14)), 4)
                        oy = round(float(np.clip(ny - base_v[i][1] - dy0, -0.14, 0.14)), 4)
                        new_v_off.append([ox, oy])
                    sc.afsb_tweak_tri_v_json = json.dumps(new_v_off)
                    _modal_state["status_msg"] = f"{math.degrees(da):+.1f}°"
                    _tag_all_view3d_redraw()
                elif xm == "SCALE":
                    r_now = math.hypot(mx - self._xform_pivot2d.x, my - self._xform_pivot2d.y)
                    ratio = r_now / max(self._xform_r0, 1.0)
                    dp = _modal_state["drag_part"]
                    if dp == "TRI":
                        val = float(np.clip(self._drag_init["tri_scale"] * ratio, 60.0, 150.0))
                        sc.afsb_tweak_tri_scale = val
                    elif dp == "NOSE":
                        val = float(np.clip(self._drag_init["nose_scale"] * ratio, 60.0, 150.0))
                        sc.afsb_tweak_nose_scale = val
                    else:
                        val = float(np.clip(self._drag_init["mouth_scale"] * ratio, 60.0, 150.0))
                        sc.afsb_tweak_mouth_scale = val
                    _modal_state["status_msg"] = f"{val:.0f}%"
                    _tag_all_view3d_redraw()
                elif xm == "GRAB":
                    basis = self._screen_basis(context)
                    if basis is not None:
                        vx_px, vy_px = basis
                        dm = Vector((mx - self._drag_m0[0], my - self._drag_m0[1]))
                        dnx = dm.dot(vx_px) / max(vx_px.dot(vx_px), 1.0)
                        dny = dm.dot(vy_px) / max(vy_px.dot(vy_px), 1.0)
                        side_sign = -float(_modal_state["drag_side"])
                        if _modal_state["vertex_mode"] and _modal_state["drag_vidx"] >= 0:
                            vi = _modal_state["drag_vidx"]
                            v_off = [list(p) for p in self._drag_init["v_off"]]
                            sc_t = max(0.55, sc.afsb_tweak_tri_scale / 100.0)
                            v_off[vi][0] = round(float(np.clip(v_off[vi][0] + (dnx * side_sign) / sc_t, -0.14, 0.14)), 4)
                            v_off[vi][1] = round(float(np.clip(v_off[vi][1] + dny / sc_t, -0.14, 0.14)), 4)
                            sc.afsb_tweak_tri_v_json = json.dumps(v_off)
                        else:
                            dp = _modal_state["drag_part"]
                            if dp == "TRI":
                                sc.afsb_tweak_tri_dy = float(np.clip(self._drag_init["tri_dy"] + dny * 100.0, -8.0, 8.0))
                                sc.afsb_tweak_tri_dx = float(np.clip(self._drag_init["tri_dx"] + dnx * side_sign * 100.0, -6.0, 6.0))
                            elif dp == "NOSE":
                                sc.afsb_tweak_nose_dy = float(np.clip(self._drag_init["nose_dy"] + dny * 100.0, -6.0, 6.0))
                            elif dp == "MOUTH":
                                sc.afsb_tweak_mouth_dy = float(np.clip(self._drag_init["mouth_dy"] + dny * 100.0, -8.0, 12.0))
                        _tag_all_view3d_redraw()
                return {"RUNNING_MODAL"}
            return {"RUNNING_MODAL"}

        # 退出 / 确认烘焙
        if event.type == "ESC" and event.value == "PRESS":
            return self._finish(context, launch_bake=False)
        if event.type in ("RET", "NUMPAD_ENTER") and event.value == "PRESS":
            return self._finish(context, launch_bake=True)

        # Tab：一键切换「整体贴纸直拖」 <-> 「手捏倒三角角点」
        if event.type == "TAB" and event.value == "PRESS":
            _modal_state["vertex_mode"] = not _modal_state["vertex_mode"]
            _modal_state["drag_part"] = None
            _modal_state["drag_vidx"] = -1
            _modal_state["status_msg"] = "已切至手捏角点" if _modal_state["vertex_mode"] else "已切回整体直拖"
            self._set_status_bar(context, clear=False)
            _tag_all_view3d_redraw()
            return {"RUNNING_MODAL"}

        # Blender 原生快捷键：G=移动, S=缩放, R=旋转倒三角, Alt+R=重置全部！
        if event.type == "G" and event.value == "PRESS" and not (event.ctrl or event.alt):
            self._start_xform(context, "GRAB", mx, my)
            return {"RUNNING_MODAL"}
        if event.type == "S" and event.value == "PRESS" and not (event.ctrl or event.alt):
            self._start_xform(context, "SCALE", mx, my)
            return {"RUNNING_MODAL"}
        if event.type == "R" and event.value == "PRESS":
            if event.alt:
                self._push_undo(sc)
                bpy.ops.afsb.reset_bake_tweaks(part="ALL")
                _modal_state["status_msg"] = "已重置为自动预设 (Ctrl+Z可撤回)"
                _tag_all_view3d_redraw()
            elif not event.ctrl:
                self._start_xform(context, "ROTATE", mx, my)
            return {"RUNNING_MODAL"}

        # P：立刻启动 512px 极速上脸预览（不退出直拖模式！）
        if event.type == "P" and event.value == "PRESS":
            try:
                bpy.ops.afsb.quick_preview_bake_sdf()
                _modal_state["status_msg"] = "512px 预览烘焙中(约5秒)..."
            except Exception as e:
                _modal_state["status_msg"] = f"预览失败:{e}"
            _tag_all_view3d_redraw()
            return {"RUNNING_MODAL"}

        # 左右方向键：实时旋转太阳灯检查真实三渲二阴影！
        if event.type in ("LEFT_ARROW", "RIGHT_ARROW") and event.value in ("PRESS", "REPEAT"):
            from . import _scene_sun
            sun = sc.objects.get(sc.afsb_face_sun) if getattr(sc, "afsb_face_sun", "") else _scene_sun(sc)
            if sun is not None:
                step = math.radians(-6.0 if event.type == "LEFT_ARROW" else 6.0)
                sun.rotation_euler.z += step
                deg = math.degrees(sun.rotation_euler.z) % 360.0
                _modal_state["status_msg"] = f"太阳光角度 {deg:.0f}°"
                context.view_layer.update()
                _tag_all_view3d_redraw()
            return {"RUNNING_MODAL"}

        # 滚轮一律放行给 Blender 原生镜头推拉缩放（避免凑近微调时误触缩放五官；请使用 S 键或侧栏滑块缩放）
        if event.type in ("WHEELUPMOUSE", "WHEELDOWNMOUSE"):
            return {"PASS_THROUGH"}

        # 鼠标左键按下：命中色块或角点开始拖拽；未命中（如点击侧栏 UI）放行！
        if event.type == "LEFTMOUSE":
            if event.value == "PRESS":
                # 只拦截 3D 视图内容区域内部
                if not (0 <= mx <= context.region.width and 0 <= my <= context.region.height):
                    return {"PASS_THROUGH"}
                part, vidx, side = self._hit_test(context, mx, my)
                if part is not None:
                    self._push_undo(sc)
                    _modal_state["drag_part"] = part
                    _modal_state["drag_vidx"] = vidx
                    _modal_state["drag_side"] = side
                    _modal_state["last_part"] = part
                    _modal_state["status_msg"] = ""
                    self._drag_m0 = (mx, my)
                    self._drag_init = {
                        "tri_dy": sc.afsb_tweak_tri_dy,
                        "tri_dx": sc.afsb_tweak_tri_dx,
                        "nose_dy": sc.afsb_tweak_nose_dy,
                        "mouth_dy": sc.afsb_tweak_mouth_dy,
                        "v_off": _parse_tri_v_offsets(sc.afsb_tweak_tri_v_json),
                    }
                    _tag_all_view3d_redraw()
                    return {"RUNNING_MODAL"}
                return {"PASS_THROUGH"}
            elif event.value == "RELEASE" and _modal_state["drag_part"] is not None:
                _modal_state["drag_part"] = None
                _modal_state["drag_vidx"] = -1
                _tag_all_view3d_redraw()
                return {"RUNNING_MODAL"}

        # 鼠标移动：拖拽更新或更新 Hover 高亮
        if event.type == "MOUSEMOVE":
            if _modal_state["drag_part"] is not None:
                basis = self._screen_basis(context)
                if basis is not None:
                    vx_px, vy_px = basis
                    dm = Vector((mx - self._drag_m0[0], my - self._drag_m0[1]))
                    dnx = dm.dot(vx_px) / max(vx_px.dot(vx_px), 1.0)
                    dny = dm.dot(vy_px) / max(vy_px.dot(vy_px), 1.0)
                    # 右脸（side=+1）镜像，往外拖在左脸基准坐标中符号相反，保证光标严格跟手！
                    side_sign = -float(_modal_state["drag_side"])
                    if _modal_state["vertex_mode"] and _modal_state["drag_vidx"] >= 0:
                        vi = _modal_state["drag_vidx"]
                        v_off = [list(p) for p in self._drag_init["v_off"]]
                        sc_t = max(0.55, sc.afsb_tweak_tri_scale / 100.0)
                        v_off[vi][0] = round(float(np.clip(v_off[vi][0] + (dnx * side_sign) / sc_t, -0.09, 0.09)), 4)
                        v_off[vi][1] = round(float(np.clip(v_off[vi][1] + dny / sc_t, -0.09, 0.09)), 4)
                        sc.afsb_tweak_tri_v_json = json.dumps(v_off)
                    else:
                        dp = _modal_state["drag_part"]
                        if dp == "TRI":
                            sc.afsb_tweak_tri_dy = float(np.clip(self._drag_init["tri_dy"] + dny * 100.0, -8.0, 8.0))
                            sc.afsb_tweak_tri_dx = float(np.clip(self._drag_init["tri_dx"] + dnx * side_sign * 100.0, -6.0, 6.0))
                        elif dp == "NOSE":
                            sc.afsb_tweak_nose_dy = float(np.clip(self._drag_init["nose_dy"] + dny * 100.0, -6.0, 6.0))
                        elif dp == "MOUTH":
                            sc.afsb_tweak_mouth_dy = float(np.clip(self._drag_init["mouth_dy"] + dny * 100.0, -8.0, 12.0))
                _tag_all_view3d_redraw()
                return {"RUNNING_MODAL"}
            else:
                part, vidx, side = self._hit_test(context, mx, my)
                if (part != _modal_state["hover_part"]) or (vidx != _modal_state["hover_vidx"]):
                    _modal_state["hover_part"] = part
                    if part is not None:
                        _modal_state["last_part"] = part
                    _modal_state["hover_vidx"] = vidx
                    _modal_state["hover_side"] = side
                    _tag_all_view3d_redraw()
                return {"PASS_THROUGH"}

        # 放行中键旋转/平移、Shift+中键、右键菜单等全部原生 Blender 视图操作
        return {"PASS_THROUGH"}


@bpy.app.handlers.persistent
def _on_load_pre_clear_preview(_dummy):
    _disable_preview_overlay()


def _on_tweak_prop_updated(self, context):
    if _preview_cache.get("enabled"):
        rebuild_sdf_preview_cache(context, force_face=False)
        _tag_all_view3d_redraw()


class AFSB_OT_toggle_sdf_preview(bpy.types.Operator):
    """Toggle real-time 3D viewport contour overlay on the character face"""
    bl_idname = "afsb.toggle_sdf_preview"
    bl_label = "Toggle SDF Viewport Overlay"
    bl_options = {"REGISTER"}

    @classmethod
    def description(cls, context, properties):
        from .translations import tr
        return tr(
            "Toggle real-time 3D viewport SDF contour preview overlay on the character face",
            "开关 3D 视口贴脸五官 SDF 轮廓预览层",
        )

    refresh_only: bpy.props.BoolProperty(default=False)

    def execute(self, context):
        if self.refresh_only:
            if not _enable_preview_overlay(context, force_face=True):
                self.report({"WARNING"}, "No character face mesh detected; select a character mesh first")
                return {"CANCELLED"}
            self.report({"INFO"}, f"Refreshed 3D contour overlay ({_preview_cache.get('obj_name')})")
            return {"FINISHED"}

        if _preview_cache.get("enabled"):
            _disable_preview_overlay()
            self.report({"INFO"}, "Disabled 3D SDF contour overlay")
            return {"FINISHED"}

        if not _enable_preview_overlay(context, force_face=True):
            self.report({"WARNING"}, "No character face mesh detected; select a character mesh first")
            return {"CANCELLED"}
        self.report({"INFO"}, "Enabled 3D SDF contour overlay (Cyan=Eye, Orange=Nose, Pink=Lip)")
        return {"FINISHED"}


def _backup_scene_tweaks(sc):
    """Backup current non-default tweak parameters into scene so accidental Reset can always be recovered."""
    tw = _read_scene_tweaks(sc)
    if not _has_active_tweaks(tw):
        return False
    snap = {
        "tri_dy": float(sc.afsb_tweak_tri_dy),
        "tri_dx": float(sc.afsb_tweak_tri_dx),
        "tri_scale": float(sc.afsb_tweak_tri_scale),
        "tri_v_json": str(sc.afsb_tweak_tri_v_json),
        "nose_dy": float(sc.afsb_tweak_nose_dy),
        "nose_scale": float(sc.afsb_tweak_nose_scale),
        "mouth_dy": float(sc.afsb_tweak_mouth_dy),
        "mouth_scale": float(sc.afsb_tweak_mouth_scale),
    }
    try:
        sc.afsb_saved_tweaks_json = json.dumps(snap)
        return True
    except Exception:
        return False


class AFSB_OT_reset_bake_tweaks(bpy.types.Operator):
    """Reset all or selected SDF shadow fine-tuning parameters to automatic defaults (auto-backs up previous values)"""
    bl_idname = "afsb.reset_bake_tweaks"
    bl_label = "Reset SDF Tweaks"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def description(cls, context, properties):
        from .translations import tr
        return tr(
            "Reset SDF fine-tuning parameters to automatic defaults (automatically backs up current values for one-click Restore)",
            "将五官微调参数重置为自动默认值（重置前会自动备份当前参数，可随时点「恢复」找回）",
        )

    part: bpy.props.StringProperty(default="ALL")

    def execute(self, context):
        sc = context.scene
        _backup_scene_tweaks(sc)
        p = (self.part or "ALL").upper()
        if p in ("ALL", "TRI"):
            sc.afsb_tweak_tri_dy = 0.0
            sc.afsb_tweak_tri_dx = 0.0
            sc.afsb_tweak_tri_scale = 100.0
            sc.afsb_tweak_tri_v_json = ""
        if p in ("ALL", "NOSE"):
            sc.afsb_tweak_nose_dy = 0.0
            sc.afsb_tweak_nose_scale = 100.0
        if p in ("ALL", "MOUTH"):
            sc.afsb_tweak_mouth_dy = 0.0
            sc.afsb_tweak_mouth_scale = 100.0
        if _preview_cache.get("enabled"):
            rebuild_sdf_preview_cache(context, force_face=False)
            _tag_all_view3d_redraw()
        lbl = {"ALL": "All SDF tweaks", "TRI": "Eye triangle", "NOSE": "Nose shadow", "MOUTH": "Lip shadow"}.get(p, "Tweaks")
        self.report({"INFO"}, f"{lbl} reset to auto defaults (click Restore Last to recover)")
        return {"FINISHED"}


class AFSB_OT_restore_saved_tweaks(bpy.types.Operator):
    """Restore the last backed-up SDF fine-tuning parameters (saved automatically before reset or bake)"""
    bl_idname = "afsb.restore_saved_tweaks"
    bl_label = "Restore Last Tweaks"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def description(cls, context, properties):
        from .translations import tr
        return tr(
            "Restore the last backed-up SDF fine-tuning parameters (saved automatically before Reset or Bake; click again to toggle)",
            "一键恢复上一次重置或烘焙前自动备份的微调参数（再次点击可在两组参数间切换对比）",
        )

    def execute(self, context):
        sc = context.scene
        raw = getattr(sc, "afsb_saved_tweaks_json", "") or ""
        if not raw:
            self.report({"WARNING"}, "No saved SDF tweaks backup found in this scene")
            return {"CANCELLED"}
        try:
            snap = json.loads(raw)
        except Exception:
            self.report({"WARNING"}, "Saved tweaks backup is corrupted")
            return {"CANCELLED"}
        # Swap current tweaks into backup so clicking Restore again toggles cleanly!
        cur_tw = _read_scene_tweaks(sc)
        if _has_active_tweaks(cur_tw):
            _backup_scene_tweaks(sc)
        sc.afsb_tweak_tri_dy = float(snap.get("tri_dy", 0.0))
        sc.afsb_tweak_tri_dx = float(snap.get("tri_dx", 0.0))
        sc.afsb_tweak_tri_scale = float(snap.get("tri_scale", 100.0))
        sc.afsb_tweak_tri_v_json = str(snap.get("tri_v_json", ""))
        sc.afsb_tweak_nose_dy = float(snap.get("nose_dy", 0.0))
        sc.afsb_tweak_nose_scale = float(snap.get("nose_scale", 100.0))
        sc.afsb_tweak_mouth_dy = float(snap.get("mouth_dy", 0.0))
        sc.afsb_tweak_mouth_scale = float(snap.get("mouth_scale", 100.0))
        if _preview_cache.get("enabled"):
            rebuild_sdf_preview_cache(context, force_face=False)
            _tag_all_view3d_redraw()
        self.report({"INFO"}, "Restored previous SDF tweaks")
        return {"FINISHED"}

