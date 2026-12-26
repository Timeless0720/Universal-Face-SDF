# SPDX-License-Identifier: GPL-3.0-or-later
"""Operators, background async baking runner, head-bone/sun auto-binding, and scene properties."""

import os
import sys
import json
import time
import math
import shutil
import tempfile
import subprocess
import bpy
import bpy.utils.previews
import numpy as np
from mathutils import Vector, Matrix

from . import sdf_engine
from .face_detect import (
    _get_sdf_engine,
    resolve_target_face_mesh_and_polys,
    extract_face_data_safe,
    build_sdf_project_auto,
    _read_scene_tweaks,
    _has_active_tweaks,
    _parse_tri_v_offsets,
    _sanitize_name,
    _infer_char_name,
    _is_face_mat_name,
)
from .self_check import run_render_self_check
from .viewport_edit import (
    _preview_state,
    _modal_state,
    _tag_all_view3d_redraw,
    rebuild_sdf_preview_cache,
    _disable_preview_overlay,
    _on_load_pre_clear_preview,
    _on_tweak_prop_updated,
    _backup_scene_tweaks,
    AFSB_OT_interactive_sdf_edit,
    AFSB_OT_toggle_sdf_preview,
    AFSB_OT_reset_bake_tweaks,
    AFSB_OT_restore_saved_tweaks,
)

_BAKE_FORMAT_CACHE = []
_BAKE_RES_CACHE = []


def _get_bake_format_items(self, context):
    global _BAKE_FORMAT_CACHE
    from .translations import tr
    _BAKE_FORMAT_CACHE = [
        (
            "DUAL",
            tr("Dual-Channel RGB (Requires Add-on Node)"),
            tr("16-bit R/G/B dual-channel SDF (works with atlas & off-center UVs; must be used with this add-on's AnimeFaceSDF node group)",
               "16-bit R/G/B 双通道（免改原UV通吃大合图；须搭配本插件动画面部 SDF 节点组使用）"),
        ),
        (
            "GRAYSCALE",
            tr("Grayscale (Universal Single-Channel)"),
            tr("16-bit standard single-channel grayscale SDF (works directly in external shaders, Unity, UE, and VRChat)",
               "16-bit 标准单通道灰度图（可直接单独导出给任意外部着色器 / Unity / UE / VRChat 使用）"),
        ),
    ]
    return _BAKE_FORMAT_CACHE


def _get_bake_res_items(self, context):
    global _BAKE_RES_CACHE
    from .translations import tr
    _BAKE_RES_CACHE = [
        ("2048", tr("2048 High (16-bit)"), tr("2048x2048 16-bit lossless linear precision", "2048×2048 16-bit 线性无损精度")),
        ("1024", tr("1024 Fast (16-bit)"), tr("1024x1024 16-bit lightweight fast build", "1024×1024 16-bit 轻量高速版")),
    ]
    return _BAKE_RES_CACHE

_active_job = None
# thumb cache initialized above
__unused_info = {
    "out_png": "",
    "rel_png": "",
    "res": 2048,
    "dt": 0.0,
    "is_preview": False,
    "check_text": "",
    "icon_id": 0,
}


def _get_roots():
    from . import get_sdf_dir
    sdf_root = get_sdf_dir()
    json_root = os.path.join(sdf_root, "_sdf_projects")
    tmp_root = os.path.join(tempfile.gettempdir(), "anime_face_sdf_baker_jobs")
    os.makedirs(sdf_root, exist_ok=True)
    os.makedirs(json_root, exist_ok=True)
    os.makedirs(tmp_root, exist_ok=True)
    return sdf_root, json_root, tmp_root


def _close_small_holes_in_coverage_b(image, pad_px=8):
    """闭合烘焙贴图中的内部小孔洞（如嘴洞/窄拆缝）并同步平滑填充其 R/G/B 通道：
    1. 仅针对不连通图像四边的小面积内部孔洞（面积 <= 2500px，精准命中嘴洞而不填大眼洞和外围大背景）；
    2. 对洞内像素做迭代 4-邻域平滑扩散，把 R/G 从周围有效皮肤无缝过渡填满并将 B 置为 1.0，
       彻底消除嘴洞处残留黄色背景 (1,1,0) 或双线性采样引发的阴影发白/发黑伪影！
    3. 对外围轮廓仅做 2px 温和保护，绝不污染大合图外部空白区。"""
    from collections import deque

    h, w = image.shape[:2]
    b = image[..., 2]
    valid = (b > 0.5)

    # 1. Mark exterior background (all B<=0.5 pixels connected to image border)
    ext = np.zeros((h, w), dtype=bool)
    q = deque()
    for x in range(w):
        if not valid[0, x]:
            ext[0, x] = True; q.append((0, x))
        if not valid[h - 1, x]:
            ext[h - 1, x] = True; q.append((h - 1, x))
    for y in range(1, h - 1):
        if not valid[y, 0]:
            ext[y, 0] = True; q.append((y, 0))
        if not valid[y, w - 1]:
            ext[y, w - 1] = True; q.append((y, w - 1))
    while q:
        cy, cx = q.popleft()
        for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
            if 0 <= ny < h and 0 <= nx < w and not ext[ny, nx] and not valid[ny, nx]:
                ext[ny, nx] = True
                q.append((ny, nx))

    # 2. Find connected components of interior holes (~valid & ~ext), fill small holes (mouth/seams, not big eye holes)
    int_holes = (~valid) & (~ext)
    # Scale max mouth hole area with resolution (at 1024 -> ~1800px, at 2048 -> ~7200px)
    max_hole_area = int(1800 * ((h / 1024.0) ** 2))
    visited = np.zeros((h, w), dtype=bool)
    fill_mask = np.zeros((h, w), dtype=bool)
    hy_arr, hx_arr = np.where(int_holes)
    for sy, sx in zip(hy_arr.tolist(), hx_arr.tolist()):
        if visited[sy, sx]:
            continue
        comp = [(sy, sx)]
        visited[sy, sx] = True
        head = 0
        while head < len(comp):
            cy, cx = comp[head]
            head += 1
            for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                if 0 <= ny < h and 0 <= nx < w and int_holes[ny, nx] and not visited[ny, nx]:
                    visited[ny, nx] = True
                    comp.append((ny, nx))
        if len(comp) <= max_hole_area:
            for cy, cx in comp:
                fill_mask[cy, cx] = True

    # 3. Smoothly inpaint R, G into fill_mask from surrounding valid skin pixels and set B=1.0
    if np.any(fill_mask):
        known = valid.copy()
        rg = image[..., :2].copy()
        rem = fill_mask.copy()
        for _ in range(48):
            if not np.any(rem):
                break
            kp = np.pad(known, 1, mode="constant", constant_values=False)
            rgp = np.pad(rg, ((1, 1), (1, 1), (0, 0)), mode="edge")
            cnt = (
                kp[:-2, 1:-1].astype(np.float32) + kp[2:, 1:-1].astype(np.float32)
                + kp[1:-1, :-2].astype(np.float32) + kp[1:-1, 2:].astype(np.float32)
            )
            step = rem & (cnt > 0)
            if not np.any(step):
                break
            acc = (
                rgp[:-2, 1:-1] * kp[:-2, 1:-1, None] + rgp[2:, 1:-1] * kp[2:, 1:-1, None]
                + rgp[1:-1, :-2] * kp[1:-1, :-2, None] + rgp[1:-1, 2:] * kp[1:-1, 2:, None]
            )
            rg[step] = acc[step] / cnt[step, None]
            known[step] = True
            rem[step] = False
        image[fill_mask, 0] = rg[fill_mask, 0]
        image[fill_mask, 1] = rg[fill_mask, 1]
        image[fill_mask, 2] = 1.0

    # 4. Gentle 2px B-dilation around outer skin rim (only when pad_px > 0 and outer rim already padded!)
    if pad_px > 0:
        m = (image[..., 2] > 0.5)
        for _ in range(2):
            p = np.pad(m, 1, mode="constant", constant_values=False)
            m = (
                p[:-2, :-2] | p[:-2, 1:-1] | p[:-2, 2:]
                | p[1:-1, :-2] | p[1:-1, 1:-1] | p[1:-1, 2:]
                | p[2:, :-2] | p[2:, 1:-1] | p[2:, 2:]
            )
        image[..., 2] = np.maximum(image[..., 2], m.astype(image.dtype))
    return image


def _write_bake_progress(progress_path, factor, stage):
    if not progress_path:
        return
    try:
        tmp = progress_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"factor": float(factor), "stage": str(stage)}, f, ensure_ascii=False)
        os.replace(tmp, progress_path)
    except Exception:
        pass


def _run_bake_core(proj, projected, uvs, out_png, out_json, progress_path=None, output_mode="DUAL"):
    """纯 NumPy 内置核心烘焙管线（完全独立，零第三方插件依赖）。
    output_mode:
      - 'GRAYSCALE': 16-bit 通用单通道灰度 SDF（R=G=B，全画布平滑外扩，速度翻倍，推荐对外分享）
      - 'DUAL':      16-bit 双通道彩色 SDF（R=LTR, G=RTL, B=覆盖率）
    """
    _write_bake_progress(progress_path, 0.05, "Initializing NumPy SDF engine...")
    eng = _get_sdf_engine()

    size = int(proj["settings"]["resolution"])
    pad_px = int(proj["settings"].get("padding", 8))
    smooth_base = float(proj["settings"].get("smoothing", 1.8))
    is_gray = str(output_mode or "GRAYSCALE").upper() == "GRAYSCALE"

    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)

    _write_bake_progress(progress_path, 0.12, "1/6 Projecting 3D face depth")
    depth = eng.project_face_depth(projected, size)
    valid_dom = np.isfinite(depth)

    _write_bake_progress(progress_path, 0.28, "2/6 Compiling 13-frame SDF (Grayscale)" if is_gray else "2/6 Compiling 13-frame SDF (Dual-RGB)")
    ltr_frames = proj["sweeps"][eng.LTR]
    thr_ltr = eng.compile_sweep_threshold(ltr_frames, eng.LTR, size, valid_domain=valid_dom)
    thr_rtl = None
    if not is_gray:
        rtl_frames = proj["sweeps"][eng.RTL]
        thr_rtl = eng.compile_sweep_threshold(rtl_frames, eng.RTL, size, valid_domain=valid_dom)

    _write_bake_progress(progress_path, 0.56, "3/6 Smoothing SDF transitions")
    sigma = smooth_base * (size / 1024.0)
    thr_ltr = eng.gaussian_smooth_2d(thr_ltr, sigma)
    if thr_rtl is not None:
        thr_rtl = eng.gaussian_smooth_2d(thr_rtl, sigma)

    _write_bake_progress(progress_path, 0.72, "4/6 Baking SDF pixels to UV")
    image = eng.bake_to_uv(thr_ltr, thr_rtl, uvs, projected, size)

    _write_bake_progress(progress_path, 0.88, "5/6 Inpainting seams & padding edges")
    if is_gray:
        # 先精准填充嘴洞，再沿人脸轮廓做 pad_px 边缘外扩 + 干净纯黑背景（标准灰度 SDF 外观！）
        image = _close_small_holes_in_coverage_b(image, pad_px=0)
        image = eng.pad_grayscale_clean(image, pad_px=pad_px)
    else:
        # 双通道：先将真实皮肤 R/G 外扩 pad_px，再补嘴洞与 2px 柔边 B 保护（彻底消除皮肤边缘黑线！）
        image = eng.pad_uv_image(image, pad_px=pad_px, fill_bg_yellow=True)
        image = _close_small_holes_in_coverage_b(image, pad_px=pad_px)

    _write_bake_progress(progress_path, 0.95, "6/6 Writing 16-bit lossless PNG")
    eng.save_png_16bit_rgb(out_png, image)

    try:
        proj_save = dict(proj)
        proj_save["output_mode"] = "GRAYSCALE" if is_gray else "DUAL"
        with open(out_json, "w", encoding="utf-8") as jf:
            json.dump(proj_save, jf, ensure_ascii=False, indent=2)
    except Exception as e:
        print("[AFSB] Skipped writing JSON project:", e)

    _write_bake_progress(progress_path, 1.0, "Bake complete")
    return out_png, out_json


_HEAD_BONE_EXACT = (
    "頭", "头", "Head", "head", "Bip001 Head", "Bip001_Head",
    "cf_J_Head", "cf_J_Head_s", "J_Bip_C_Head", "Bone_Head",
    "mixamorig:Head", "DEF-spine.006", "ORG-spine.006", "spine.006",
    "head_x", "Head_M", "bip_head", "HEAD",
)
_HEAD_BONE_EXCLUDE = (
    "end", "tip", "top", "hair", "髪", "发", "eye", "目", "眼", "ear", "耳",
    "jaw", "嘴", "口", "tongue", "舌", "hat", "帽", "acc", "饰", "glass", "镜",
    "ahoge", "呆毛", "ribbon", "bow", "cheek", "brow", "眉", "lash", "睫",
)


def _find_armature_and_head_bone(context, target_obj=None):
    """自动查找当前角色的主骨架与头骨名称（兼容常见 MMD / FBX / VRM / Mixamo / Rigify 等主流骨骼命名）。"""
    scene = context.scene
    obj = target_obj or getattr(context, "active_object", None)
    arm = None
    if obj is not None:
        if obj.type == "ARMATURE":
            arm = obj
        elif obj.type == "MESH":
            arm = obj.find_armature()
            if arm is None and obj.parent and obj.parent.type == "ARMATURE":
                arm = obj.parent
    if arm is None:
        arms = [o for o in scene.objects if o.type == "ARMATURE"]
        if len(arms) == 1:
            arm = arms[0]
        elif arms:
            arms.sort(key=lambda a: len(a.data.bones), reverse=True)
            arm = arms[0]
    if arm is None or not arm.data.bones:
        return None, None

    bones = arm.data.bones
    for exact in _HEAD_BONE_EXACT:
        if exact in bones:
            return arm, exact
    # 模糊匹配（排除头发/眼/耳/末端）
    cands = []
    for b in bones:
        low = b.name.lower()
        if any(ex in low for ex in _HEAD_BONE_EXCLUDE):
            continue
        if ("頭" in b.name) or ("头" in b.name) or ("head" in low):
            cands.append(b.name)
    if cands:
        cands.sort(key=lambda n: (len(n), n))
        return arm, cands[0]
    return arm, None


def _detect_face_world_yaw(context, target_obj=None, face=None, polys=None):
    """计算角色脸部真实水平朝向相对于标准 -Y 朝向的绕 Z 偏航角 yaw（弧度）：
    - 面向 -Y: yaw = 0
    - 面向 +X: yaw = +pi/2
    - 面向 -X: yaw = -pi/2
    - 面向 +Y: yaw = pi
    与着色器驱动器公式 atan2(..., ...) - hz 严格一致，彻底兼容任意朝向模型！"""
    if face is not None and isinstance(getattr(face, "alignment", None), dict):
        fwd = face.alignment.get("forward")
        if fwd is not None and len(fwd) >= 2:
            fx, fy = float(fwd[0]), float(fwd[1])
            if math.hypot(fx, fy) > 1e-4:
                return math.atan2(fx, -fy)
    obj = target_obj
    sel_polys = polys
    if obj is None or obj.type != "MESH" or not sel_polys:
        try:
            r_obj, r_polys, _ = resolve_target_face_mesh_and_polys(context)
            if obj is None or obj == r_obj:
                obj, sel_polys = r_obj, r_polys
        except Exception:
            pass
    if obj is not None and obj.type == "MESH" and obj.data and obj.data.polygons:
        mesh = obj.data
        rot_m = obj.matrix_world.to_3x3()
        p_indices = sel_polys if sel_polys else range(len(mesh.polygons))
        acc_x, acc_y, cnt = 0.0, 0.0, 0
        for pi in p_indices:
            if 0 <= pi < len(mesh.polygons):
                nw = rot_m @ mesh.polygons[pi].normal
                if nw.length > 1e-8:
                    nw.normalize()
                    acc_x += nw.x
                    acc_y += nw.y
                    cnt += 1
        if cnt > 0:
            hlen = math.hypot(acc_x, acc_y)
            if hlen > 1e-4:
                fx, fy = acc_x / hlen, acc_y / hlen
                if abs(fy) > 0.92 and abs(fx) < 0.35:
                    fx, fy = 0.0, (-1.0 if fy < 0 else 1.0)
                elif abs(fx) > 0.92 and abs(fy) < 0.35:
                    fx, fy = (1.0 if fx > 0 else -1.0), 0.0
                return math.atan2(fx, -fy)
    return 0.0


def auto_bind_head_and_sun(context, target_obj=None, create_sun_if_missing=True, face_yaw=None):
    """一键自动绑定头部空物体到头骨 + 查找/创建太阳光 + 写入面板并刷新全部三渲二面部驱动器。
    自动对齐角色真实水平朝向（支持 -Y / +Y / +X / -X / 任意角度），返回 (sun_obj, head_empty, info_text)。"""
    from . import _scene_sun, bind_face_sdf_drivers

    scene = context.scene
    mesh_obj = target_obj
    detected_polys = None
    if mesh_obj is None or mesh_obj.type != "MESH":
        act = getattr(context, "active_object", None)
        if act is not None and act.type == "MESH":
            mesh_obj = act
        else:
            try:
                mesh_obj, detected_polys, _ = resolve_target_face_mesh_and_polys(context)
            except Exception:
                mesh_obj = None

    if face_yaw is None:
        face_yaw = _detect_face_world_yaw(context, target_obj=mesh_obj, polys=detected_polys)
    rot_z = Matrix.Rotation(float(face_yaw), 4, "Z")

    # 1. 查找或创建太阳灯
    sun = None
    if getattr(scene, "afsb_face_sun", ""):
        cand = scene.objects.get(scene.afsb_face_sun)
        if cand and cand.type == "LIGHT" and cand.data.type == "SUN":
            sun = cand
    if sun is None:
        sun = _scene_sun(scene)
    if sun is None:
        suns = [o for o in scene.objects if o.type == "LIGHT" and o.data.type == "SUN"]
        if suns:
            sun = suns[0]
    sun_created = False
    if sun is None and create_sun_if_missing:
        ld = bpy.data.lights.new(name="SDF_Sun", type="SUN")
        ld.energy = 2.0
        sun = bpy.data.objects.new(name="SDF_Sun", object_data=ld)
        scene.collection.objects.link(sun)
        sun_loc = rot_z @ Vector((0.0, -2.5, 2.5))
        sun.location = (sun_loc.x, sun_loc.y, sun_loc.z)
        sun.rotation_euler = (math.radians(55.0), 0.0, float(face_yaw) + math.radians(-35.0))
        sun_created = True

    # 2. Find head bone and create/reuse anti-tilt SDF_HeadRef empty
    arm, head_bone = _find_armature_and_head_bone(context, target_obj=mesh_obj or getattr(context, "active_object", None))

    head_empty = None
    if getattr(scene, "afsb_face_head", ""):
        cand = scene.objects.get(scene.afsb_face_head)
        if cand is not None and cand.type == "EMPTY":
            head_empty = cand
    if head_empty is None:
        for nm in ("SDF_HeadRef", "SDF_头部参考", "空物体", "head_ref", "Face_Ref"):
            cand = scene.objects.get(nm)
            if cand is not None and cand.type == "EMPTY":
                head_empty = cand
                break
    if head_empty is None:
        head_empty = bpy.data.objects.new("SDF_HeadRef", None)
        scene.collection.objects.link(head_empty)
        head_empty.empty_display_type = "CIRCLE"
        head_empty.empty_display_size = 0.13
        head_empty.show_axis = True
        head_empty.hide_render = True
        head_empty.show_in_front = True
    elif head_empty.name in ("SDF_HeadRef", "SDF_头部参考") and head_empty.empty_display_type == "ARROWS":
        head_empty.empty_display_type = "CIRCLE"
        head_empty.empty_display_size = 0.13
        head_empty.show_axis = True

    bind_desc = ""
    if arm is not None and head_bone:
        head_empty.parent = None
        for con in list(head_empty.constraints):
            if con.type == "CHILD_OF" or con.name.startswith(("SDF_HeadBone", "SDF_绑头骨")):
                head_empty.constraints.remove(con)
        pb = arm.pose.bones[head_bone]
        bone_world = arm.matrix_world @ pb.matrix
        head_pos = bone_world.translation.copy()

        head_empty.matrix_world = Matrix.Translation(head_pos) @ rot_z
        context.view_layer.update()

        con = head_empty.constraints.new(type="CHILD_OF")
        con.name = "SDF_HeadBone"
        con.target = arm
        con.subtarget = head_bone
        con.inverse_matrix = bone_world.inverted_safe()
        context.view_layer.update()
        bind_desc = f"bone '{arm.name} / {head_bone}'"
    elif mesh_obj is not None:
        # Mesh without armature: place empty at upper head center and parent to mesh
        for con in list(head_empty.constraints):
            if con.type == "CHILD_OF" or con.name.startswith(("SDF_HeadBone", "SDF_绑头骨")):
                head_empty.constraints.remove(con)
        bb = [mesh_obj.matrix_world @ Vector(c) for c in mesh_obj.bound_box]
        cx = 0.5 * (min(v.x for v in bb) + max(v.x for v in bb))
        cy = 0.5 * (min(v.y for v in bb) + max(v.y for v in bb))
        z_top = max(v.z for v in bb)
        z_bot = min(v.z for v in bb)
        head_pos = Vector((cx, cy, z_bot + (z_top - z_bot) * 0.85))
        head_empty.parent = mesh_obj
        head_empty.matrix_parent_inverse = mesh_obj.matrix_world.inverted_safe()
        head_empty.matrix_world = Matrix.Translation(head_pos) @ rot_z
        context.view_layer.update()
        bind_desc = f"object '{mesh_obj.name}'"
    else:
        head_empty.matrix_world = Matrix.Translation(head_empty.matrix_world.translation) @ rot_z
        bind_desc = "standalone empty (no armature found)"

    # 3. 回填场景面板字段
    if sun is not None:
        scene.afsb_face_sun = sun.name
    if head_empty is not None:
        scene.afsb_face_head = head_empty.name

    # 4. 刷新当前场景全部 三渲二面部 节点组驱动器
    drv_cnt = 0
    if sun is not None and head_empty is not None:
        for g in bpy.data.node_groups:
            if g.name.startswith(("AnimeFaceSDF", "三渲二面部")) or g.nodes.get("SDF_DualDecode") is not None or g.nodes.get("SDF_双通道解码") is not None:
                try:
                    bind_face_sdf_drivers(g, sun, head_empty)
                    drv_cnt += 1
                except Exception:
                    pass


    sun_tag = f"created Sun '{sun.name}'" if sun_created else (f"Sun '{sun.name}'" if sun else "no Sun found")
    info = f"Bound '{head_empty.name}' -> {bind_desc}, {sun_tag}, updated {drv_cnt} driver group(s)"
    return sun, head_empty, info


def _sync_split_face_subslots_material(obj_name, mat_name, polys, sun, head, uv_layer_name, ng=None):
    """独立纯 SDF 版：按需一键为脸部主槽及所有拆脸子槽（如 顎 / 顔_口周辺）接入实时 SDF 面部着色。"""
    if not obj_name or not polys or ng is None:
        return
    obj = bpy.data.objects.get(obj_name)
    if obj is None or obj.type != "MESH" or not obj.data.materials:
        return
    scene = bpy.context.scene
    auto_apply = bool(getattr(scene, "afsb_auto_apply_shader", True))
    if not auto_apply:
        return
    try:
        from . import apply_sdf_to_face_slots
        tint = tuple(getattr(scene, "afsb_shadow_tint", (0.78, 0.66, 0.69))) + (1.0,)
        n_mat = apply_sdf_to_face_slots(obj, polys, ng, shadow_tint=tint)
        print(f"[纯SDF自动挂载] 已为「{obj.name}」的 {n_mat} 个脸部槽位接入实时 SDF 着色")
    except Exception as e:
        print("[纯SDF自动挂载] 跳过:", e)



def _apply_baked_sdf_to_scene(rel_png, obj_name=None, mat_name=None, uv_layer_name="UVMap", is_preview=False, polys=None, face=None):
    """烘焙完成后自动挂载贴图、强制刷新像素、补齐头骨与太阳光绑定（含非 -Y 朝向自动校准）、同步拆脸子槽材质、设置正确 UV 层并更新驱动器。"""
    from . import ensure_face_sdf_group, _scene_sun, get_sdf_texture_items, load_sdf_texture, _sync_face_ng_channel_mode, bind_face_sdf_drivers

    scene = bpy.context.scene
    norm_rel = rel_png.replace("\\", "/")
    if not is_preview:
        items = get_sdf_texture_items(None, None)
        for ident, rel, _ in items:
            if rel == norm_rel:
                try:
                    scene.afsb_face_sdf_texture = ident
                except Exception:
                    pass
                break

    # 若同名贴图此前已在 Blender 中缓存，强制 reload 确保重烘/预览后视口瞬间刷新最新像素！
    base_bn = os.path.basename(norm_rel)
    cached_im = bpy.data.images.get(base_bn)
    if cached_im is not None:
        try:
            if os.path.isabs(rel_png):
                cached_im.filepath = rel_png
            cached_im.reload()
            cached_im.colorspace_settings.name = "Non-Color"
        except Exception:
            pass

    sun = scene.objects.get(scene.afsb_face_sun) if getattr(scene, "afsb_face_sun", "") else _scene_sun(scene)
    head = scene.objects.get(scene.afsb_face_head) if getattr(scene, "afsb_face_head", "") else None
    if not head:
        for o in scene.objects:
            if o.type == "EMPTY" and (o.name in ("SDF_HeadRef", "SDF_头部参考", "空物体", "空物体.001", "head_ref", "Face_Ref") or "SDF参考" in o.name or "HeadRef" in o.name or "头" in o.name):
                head = o
                break
    target_o = bpy.data.objects.get(obj_name) if obj_name else None
    face_yaw = _detect_face_world_yaw(bpy.context, target_obj=target_o, face=face, polys=polys) if (face is not None or target_o is not None) else None
    need_rebind_yaw = False
    if head is not None and face_yaw is not None and head.name in ("SDF_HeadRef", "SDF_头部参考"):
        has_anim = bool(head.animation_data and head.animation_data.action)
        if not has_anim:
            cur_z = float(head.matrix_world.to_euler().z)
            diff_z = abs((cur_z - face_yaw + math.pi) % (2.0 * math.pi) - math.pi)
            if diff_z > math.radians(15.0):
                need_rebind_yaw = True
    # 烘焙完成后若太阳灯或头部参考缺失，或旧 SDF_HeadRef 与角色真实朝向不符，自动校准绑定！
    if sun is None or head is None or need_rebind_yaw:
        try:
            sun, head, _ = auto_bind_head_and_sun(bpy.context, target_obj=target_o, create_sun_if_missing=True, face_yaw=face_yaw)
        except Exception as e:
            print("[一键烘焙] 自动补绑头骨/太阳光跳过:", e)

    ng = ensure_face_sdf_group(sdf_path=rel_png if is_preview else norm_rel, sun_obj=sun, head_obj=head)
    if ng and uv_layer_name:
        uv_n = ng.nodes.get("SDF_UVMap") or ng.nodes.get("UV 贴图")
        if uv_n and uv_n.type == "UVMAP":
            uv_n.uv_map = uv_layer_name

    # 自动为脸部主槽与同源拆脸子槽（如 顎 / 顔_口周辺）接入实时 SDF 面部着色！
    if polys:
        _sync_split_face_subslots_material(obj_name, mat_name, polys, sun, head, uv_layer_name, ng=ng)

    # Also update any other 三渲二面部.* node groups in scene
    for g in bpy.data.node_groups:
        if g != ng and g.name.startswith(("AnimeFaceSDF", "三渲二面部")) and (g.nodes.get("SDF_DualDecode") is not None or g.nodes.get("SDF_双通道解码") is not None):
            img = load_sdf_texture(rel_png if is_preview else norm_rel)
            if img:
                try:
                    img.reload()
                except Exception:
                    pass
                for n in g.nodes:
                    if n.type == "TEX_IMAGE":
                        n.image = img
                if uv_layer_name:
                    uv_n = g.nodes.get("UV 贴图")
                    if uv_n and uv_n.type == "UVMAP":
                        uv_n.uv_map = uv_layer_name
                _sync_face_ng_channel_mode(g, img)
                if sun and head:
                    bind_face_sdf_drivers(g, sun, head)
    return ng


def _spawn_bg_bake_process(proj, projected, uvs, out_png, out_json, output_mode="DUAL"):
    """启动独立后台 Blender 子进程执行烘焙（不阻塞 GUI），返回 (proc, job_dir, log_path, progress_path)。"""
    _, _, tmp_root = _get_roots()
    job_dir = os.path.join(tmp_root, f"job_{int(time.time()*1000)}")
    os.makedirs(job_dir, exist_ok=True)
    npz_path = os.path.join(job_dir, "geom.npz")
    job_json = os.path.join(job_dir, "job.json")
    log_path = os.path.join(job_dir, "bake.log")
    progress_path = os.path.join(job_dir, "progress.json")
    np.savez(npz_path, projected=projected, uvs=uvs)
    with open(job_json, "w", encoding="utf-8") as jf:
        json.dump(
            {
                "proj": proj, "npz": npz_path,
                "out_png": out_png, "out_json": out_json,
                "progress_path": progress_path,
                "output_mode": str(output_mode or "GRAYSCALE"),
            },
            jf, ensure_ascii=False,
        )

    worker_py = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bg_worker.py")
    cmd = [sys.executable, worker_py, job_json]
    lf = open(log_path, "w", encoding="utf-8")
    creationflags = 0x08000000 if os.name == "nt" else 0  # CREATE_NO_WINDOW
    proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, creationflags=creationflags)
    lf.close()
    return proc, job_dir, log_path, progress_path


# =============================================================================
# 最近一次烘焙结果可视化卡片 + 侧栏内嵌缩略图缓存
# =============================================================================
_sdf_thumb_pcoll = None
_sdf_thumb_seq = 0
_last_bake_info = None
_scene_thumb_cache = {"path": "", "mtime": 0.0, "icon_id": 0, "label": ""}


def _clear_sdf_thumb_pcoll():
    global _sdf_thumb_pcoll, _last_bake_info, _scene_thumb_cache
    if _sdf_thumb_pcoll is not None:
        try:
            import bpy.utils.previews as _previews
            _previews.remove(_sdf_thumb_pcoll)
        except Exception:
            pass
        _sdf_thumb_pcoll = None
    _last_bake_info = None
    _scene_thumb_cache = {"path": "", "mtime": 0.0, "icon_id": 0, "label": ""}


def _load_thumb_icon_id(img_path):
    """为指定图片文件加载或刷新侧栏预览缩略图 icon_id（无头模式下安全返回 0）。"""
    global _sdf_thumb_pcoll, _sdf_thumb_seq
    if not img_path or not os.path.exists(img_path) or bpy.app.background:
        return 0
    try:
        import bpy.utils.previews as _previews
        if _sdf_thumb_pcoll is None:
            _sdf_thumb_pcoll = _previews.new()
        else:
            _sdf_thumb_pcoll.clear()
        _sdf_thumb_seq += 1
        key = f"sdf_thumb_{_sdf_thumb_seq}"
        return int(_sdf_thumb_pcoll.load(key, img_path, "IMAGE", force_reload=True).icon_id)
    except Exception as e:
        print("[一键烘焙] 缩略图加载跳过:", e)
        return 0


def _get_current_scene_sdf_path(context):
    """探测当前场景三渲二面部节点组或下拉菜单正在使用的 SDF 贴图绝对路径（供未重烘时常驻缩略图展示）。"""
    for g in bpy.data.node_groups:
        if g.name.startswith(("AnimeFaceSDF", "三渲二面部")) and (g.nodes.get("SDF_DualDecode") is not None or g.nodes.get("SDF_双通道解码") is not None):
            for n in g.nodes:
                if n.type == "TEX_IMAGE" and n.image:
                    fp = bpy.path.abspath(n.image.filepath)
                    if fp and os.path.exists(fp):
                        return fp
    try:
        from . import resolve_sdf_filename, get_sdf_dir
        scene = getattr(context, "scene", None)
        ident = getattr(scene, "afsb_face_sdf_texture", "") if scene else ""
        if ident and ident != "NONE":
            rel = resolve_sdf_filename(ident)
            if rel:
                fp = os.path.join(get_sdf_dir(), rel.replace("/", os.sep))
                if os.path.exists(fp):
                    return fp
    except Exception:
        pass
    return ""


def _get_display_sdf_card(context):
    """返回用于侧栏常驻展示的 SDF 缩略图卡片信息（优先最近烘焙结果，否则自动展示当前场景正在使用的 SDF 贴图）。"""
    if _last_bake_info is not None and os.path.exists(_last_bake_info.get("out_png", "")):
        return _last_bake_info
    fp = _get_current_scene_sdf_path(context)
    if not fp:
        return None
    try:
        mt = os.path.getmtime(fp)
    except Exception:
        mt = 0.0
    sdf_root, _, _ = _get_roots()
    if _scene_thumb_cache["path"] != fp or abs(_scene_thumb_cache["mtime"] - mt) > 1e-3:
        _scene_thumb_cache["path"] = fp
        _scene_thumb_cache["mtime"] = mt
        _scene_thumb_cache["icon_id"] = _load_thumb_icon_id(fp)
        try:
            rel = os.path.relpath(fp, sdf_root).replace("\\", "/") if os.path.normcase(fp).startswith(os.path.normcase(sdf_root)) else os.path.basename(fp)
        except Exception:
            rel = os.path.basename(fp)
        _scene_thumb_cache["label"] = rel
    return {
        "out_png": fp,
        "rel_png": _scene_thumb_cache["label"],
        "is_scene_current": True,
        "is_preview": False,
        "icon_id": _scene_thumb_cache["icon_id"],
        "slots_text": "",
        "polys": 0,
        "uv_name": "",
        "auto_sdf_uv": False,
        "res": 0,
        "dt": 0.0,
        "check_text": "",
    }


def _update_last_bake_info(out_png, rel_png, obj_name, slots_text, polys_cnt, uv_name, auto_sdf_uv, res, is_preview, dt, check_text=""):
    """刷新最近一次烘焙结果卡片信息并重新载入侧栏内嵌 SDF 缩略图。"""
    global _last_bake_info
    icon_id = _load_thumb_icon_id(out_png)
    _last_bake_info = {
        "out_png": out_png,
        "rel_png": rel_png,
        "obj_name": obj_name or "",
        "slots_text": slots_text or "",
        "polys": int(polys_cnt or 0),
        "uv_name": uv_name or "UVMap",
        "auto_sdf_uv": bool(auto_sdf_uv),
        "res": int(res or 2048),
        "is_preview": bool(is_preview),
        "is_scene_current": False,
        "dt": float(dt or 0.0),
        "check_text": check_text or "",
        "icon_id": icon_id,
    }
    _tag_all_view3d_redraw()


def _format_slots_summary(obj, polys):
    if obj is None or not polys:
        return ""
    try:
        idxs = sorted({obj.data.polygons[pi].material_index for pi in polys})
        names = [obj.data.materials[i].name for i in idxs if i < len(obj.data.materials) and obj.data.materials[i]]
        return " + ".join(names)
    except Exception:
        return ""


def _poll_bg_bake():
    global _active_job
    if _active_job is None:
        return None
    from .translations import tr
    proc = _active_job["proc"]
    ret = proc.poll()
    if ret is None:
        # 实时读取后台子进程回传的分阶段进度
        ppath = _active_job.get("progress_path")
        if ppath and os.path.exists(ppath):
            try:
                with open(ppath, "r", encoding="utf-8") as pf:
                    pd = json.load(pf)
                _active_job["progress"] = float(pd.get("factor", _active_job.get("progress", 0.0)))
                raw_stage = str(pd.get("stage", _active_job.get("stage", "")))
                _active_job["stage"] = tr(raw_stage)
            except Exception:
                pass
        for wm in bpy.data.window_managers:
            for win in wm.windows:
                for area in win.screen.areas:
                    if area.type in ("VIEW_3D", "NODE_EDITOR"):
                        area.tag_redraw()
        return 0.5

    job = _active_job
    _active_job = None
    dt = time.perf_counter() - job["start_t"]
    err_log = ""
    try:
        if os.path.exists(job["log_path"]):
            with open(job["log_path"], "r", encoding="utf-8", errors="replace") as lf:
                err_log = lf.read()[-400:]
    except Exception:
        pass
    try:
        shutil.rmtree(job["job_dir"], ignore_errors=True)
    except Exception:
        pass

    if ret == 0 and os.path.exists(job["out_png"]):
        check_note = ""
        check_short = ""
        has_check_warn = False
        # Pass-1 完成后，如开启「烘焙后渲染自检校位」且未启用手动微调，自动静默渲染正脸自检并按需触发 Pass-2 重烘
        if job.get("auto_check") and job.get("pass_idx", 1) == 1:
            obj = bpy.data.objects.get(job.get("obj_name") or "")
            face = job.get("face")
            polys = job.get("polys")
            meta = job.get("meta")
            if obj is not None and face is not None and polys and meta:
                chk = run_render_self_check(obj, polys, face, job["out_png"], job.get("uv_name", "UVMap"), meta)
                print("[AFSB][Self-Check]", chk)
                if chk.get("ok") and chk.get("need_adjust"):
                    dy = float(chk["delta_y"])
                    tw2 = dict(job.get("tweaks") or {})
                    tw2["tri_dy"] = float(np.clip(tw2.get("tri_dy", 0.0) + dy, -0.08, 0.08))
                    try:
                        bpy.context.scene.afsb_tweak_tri_dy = round(tw2["tri_dy"] * 100.0, 1)
                    except Exception:
                        pass
                    try:
                        proj2, meta2 = build_sdf_project_auto(
                            face, os.path.splitext(job["out_png"])[0],
                            resolution=int(job["res"]), obj=obj, tweaks=tw2,
                        )
                        proc2, jdir2, lpath2, ppath2 = _spawn_bg_bake_process(
                            proj2, face.projected, job["uvs"], job["out_png"], job["out_json"],
                            output_mode=job.get("output_mode", "GRAYSCALE"),
                        )
                        _active_job = {
                            **job,
                            "proc": proc2,
                            "job_dir": jdir2,
                            "log_path": lpath2,
                            "progress_path": ppath2,
                            "progress": 0.05,
                            "stage": tr("Auto-calibrating & refining...", "自动校位精修重烘..."),
                            "pass_idx": 2,
                            "meta": meta2,
                            "tweaks": tw2,
                            "auto_dy": dy,
                        }
                        print(f"[AFSB] Self-check detected gap={chk['actual_gap']:.3f}, refining with Y={dy*100:+.1f}%")
                        return 0.5
                    except Exception as e:
                        print("[AFSB] Auto-refine skipped:", e)
                elif chk.get("ok"):
                    check_note = tr(
                        f" (Self-check OK, gap={chk['actual_gap']:.3f})",
                        f"（渲染自检通过，间距={chk['actual_gap']:.3f}）",
                    )
                    check_short = tr(
                        f"Self-check OK (gap={chk['actual_gap']:.3f})",
                        f"自检通过 (gap={chk['actual_gap']:.3f})",
                    )
                elif chk.get("warning"):
                    has_check_warn = True
                    check_note = tr(
                        f" (Warning: {chk['warning']})",
                        f"（⚠ 渲染自检告警：{chk['warning']}）",
                    )
                    check_short = tr(
                        f"Warning: {chk['warning']}",
                        f"⚠ 自检异常: {chk['warning']}",
                    )

        if job.get("pass_idx", 1) == 2 and job.get("auto_dy") is not None:
            check_note = tr(
                f" (Auto-calibrated: Triangle Y={job['auto_dy']*100:+.1f}%)",
                f"（已渲染自检自动校位：倒三角 Y={job['auto_dy']*100:+.1f}%）",
            )
            check_short = tr(
                f"Auto-calibrated (Y={job['auto_dy']*100:+.1f}%)",
                f"已自动校位 (Y={job['auto_dy']*100:+.1f}%)",
            )

        is_prev = bool(job.get("is_preview", False))
        try:
            _apply_baked_sdf_to_scene(
                job["out_png"] if is_prev else job["rel_png"],
                job.get("obj_name"), job.get("mat_name"),
                uv_layer_name=job.get("uv_name", "UVMap"),
                is_preview=is_prev,
                polys=job.get("polys"),
                face=job.get("face"),
            )
        except Exception as e:
            print("[AFSB] Failed to apply baked texture:", e)

        _update_last_bake_info(
            out_png=job["out_png"],
            rel_png=job["rel_png"],
            obj_name=job.get("obj_name"),
            slots_text=job.get("slots_text", job.get("mat_name", "")),
            polys_cnt=len(job.get("polys") or []),
            uv_name=job.get("uv_name", "UVMap"),
            auto_sdf_uv=job.get("auto_sdf_uv", False),
            res=job.get("res", 2048),
            is_preview=is_prev,
            dt=dt,
            check_text=check_short if not is_prev else tr("512px Quick Preview (temp)", "512px 极速预览（临时文件）"),
        )

        extra = tr(" (Created non-overlapping SDF_UV)", "（检测到重叠/偏心UV，已无损新建 SDF_UV 层）") if job.get("auto_sdf_uv") else ""
        if is_prev:
            msg = tr(
                f"512px preview applied ({dt:.1f}s){extra}",
                f"极速预览已上脸（512px, {dt:.1f}秒）{extra}",
            )
        else:
            msg = tr(
                f"SDF bake complete ({dt:.0f}s): {job['rel_png']}{extra}{check_note}",
                f"专属 SDF 烘焙完成（{dt:.0f}秒）：{job['rel_png']}{extra}{check_note}",
            )
        print("[AFSB]", msg)
        def _popup(self, _ctx):
            self.layout.label(text=msg)
            if is_prev:
                self.layout.label(text=tr(
                    "Rotate the Sun light in 3D Viewport to inspect, then click One-Click Bake for full resolution",
                    "请在 3D 视口转动太阳光检查，满意后再点正式一键烘焙",
                ))
            elif has_check_warn:
                self.layout.label(text=tr(
                    "Self-check flagged an anomaly — please inspect the baked map and face orientation",
                    "自检发现异常，请检查烘焙缩略图与模型朝向",
                ))
            else:
                self.layout.label(text=tr(
                    "Texture applied automatically and thumbnail refreshed",
                    "已自动加载贴图并刷新侧栏成图缩略图",
                ))
        try:
            bpy.context.window_manager.popup_menu(
                _popup,
                title=tr("Anime Face SDF Baker"),
                icon="ERROR" if has_check_warn else "CHECKMARK",
            )
        except Exception:
            pass
    else:
        print("[AFSB] Bake failed:", err_log)
        def _popup_err(self, _ctx):
            self.layout.label(text=tr(
                f"Bake failed (code={ret}). Check System Console for details.",
                f"烘焙失败 (code={ret})，请查看系统控制台",
            ))
        try:
            bpy.context.window_manager.popup_menu(_popup_err, title=tr("SDF Bake Failed", "一键 SDF 烘焙失败"), icon="ERROR")
        except Exception:
            pass
    return None


def bake_character_sdf_sync(context, char_name="", category="", resolution=2048, tweaks=None, auto_render_check=None, output_mode=None):
    """同步烘焙入口（供后台无头测试或脚本调用），返回 (out_png, out_json, meta)。"""
    sdf_root, json_root, _ = _get_roots()
    obj, polys, mat = resolve_target_face_mesh_and_polys(context)
    stem = _sanitize_name(char_name) if char_name.strip() else _infer_char_name(obj, mat)
    if not stem.lower().endswith("sdf"):
        stem = f"{stem}_sdf"

    if category:
        out_png = os.path.join(sdf_root, category, stem + ".png")
        out_json = os.path.join(json_root, category, stem + ".sdfproject.json")
        rel_png = f"{category}/{stem}.png"
    else:
        out_png = os.path.join(sdf_root, stem + ".png")
        out_json = os.path.join(json_root, stem + ".sdfproject.json")
        rel_png = f"{stem}.png"

    sc = getattr(context, "scene", None)
    fmt = str(output_mode or getattr(sc, "afsb_bake_format", "DUAL")).upper()
    tw = dict(tweaks) if tweaks is not None else _read_scene_tweaks(sc)
    do_check = (bool(getattr(sc, "afsb_bake_auto_check", True)) if auto_render_check is None else bool(auto_render_check)) and (not _has_active_tweaks(tw))

    face, uvs, uv_name, auto_sdf_uv = extract_face_data_safe(obj, polys, output_mode=fmt)
    proj, meta = build_sdf_project_auto(face, os.path.splitext(out_png)[0], resolution=int(resolution), obj=obj, tweaks=tw)
    _run_bake_core(proj, face.projected, uvs, out_png, out_json, output_mode=fmt)

    self_check_res = None
    if do_check:
        self_check_res = run_render_self_check(obj, polys, face, out_png, uv_name, meta)
        if self_check_res.get("ok") and self_check_res.get("need_adjust"):
            dy = float(self_check_res["delta_y"])
            tw["tri_dy"] = float(np.clip(tw.get("tri_dy", 0.0) + dy, -0.08, 0.08))
            if sc is not None and hasattr(sc, "afsb_tweak_tri_dy"):
                try:
                    sc.afsb_tweak_tri_dy = round(tw["tri_dy"] * 100.0, 1)
                except Exception:
                    pass
            proj, meta = build_sdf_project_auto(face, os.path.splitext(out_png)[0], resolution=int(resolution), obj=obj, tweaks=tw)
            _run_bake_core(proj, face.projected, uvs, out_png, out_json, output_mode=fmt)

    _apply_baked_sdf_to_scene(rel_png, obj.name, mat.name if mat else None, uv_layer_name=uv_name, polys=polys, face=face)
    return out_png, out_json, {
        **meta,
        "obj": obj.name,
        "mat": mat.name if mat else None,
        "polys": len(polys),
        "rel_png": rel_png,
        "uv_name": uv_name,
        "auto_sdf_uv": auto_sdf_uv,
        "output_mode": fmt,
        "self_check": self_check_res,
    }


class AFSB_OT_view_baked_sdf_image(bpy.types.Operator):
    """Open the current baked SDF texture in an Image Editor window"""
    bl_idname = "afsb.view_baked_sdf_image"
    bl_label = "View Baked SDF Image"
    bl_options = {"REGISTER"}

    @classmethod
    def description(cls, context, properties):
        from .translations import tr
        return tr(
            "Open the current baked SDF texture in an Image Editor window",
            "在图像编辑器中放大查看当前烘焙的 16-bit SDF 贴图",
        )

    def execute(self, context):
        info = _get_display_sdf_card(context)
        if not info or not info.get("out_png") or not os.path.exists(info["out_png"]):
            self.report({"WARNING"}, "No baked SDF texture available to view")
            return {"CANCELLED"}
        path = info["out_png"]
        bn = os.path.basename(path)
        img = bpy.data.images.get(bn)
        if img is None:
            img = bpy.data.images.load(path, check_existing=False)
            img.name = bn
        else:
            try:
                img.filepath = path
                img.reload()
            except Exception:
                pass
        try:
            img.colorspace_settings.name = "Non-Color"
        except Exception:
            pass

        if bpy.app.background:
            self.report({"INFO"}, f"Loaded SDF texture: {path}")
            return {"FINISHED"}

        shown = False
        for win in bpy.context.window_manager.windows:
            for area in win.screen.areas:
                if area.type == "IMAGE_EDITOR":
                    area.spaces.active.image = img
                    area.tag_redraw()
                    shown = True
                    break
            if shown:
                break
        if not shown:
            try:
                bpy.ops.wm.window_new()
                new_win = bpy.context.window_manager.windows[-1]
                area = new_win.screen.areas[0]
                area.type = "IMAGE_EDITOR"
                area.spaces.active.image = img
            except Exception as e:
                self.report({"WARNING"}, f"Failed to open image window: {e}")
                return {"CANCELLED"}
        self.report({"INFO"}, f"Opened in Image Editor: {bn}")
        return {"FINISHED"}


class AFSB_OT_auto_bind_head_and_sun(bpy.types.Operator):
    """Automatically find the head bone, create/bind SDF_HeadRef & SDF_Sun, and update face shader drivers"""
    bl_idname = "afsb.auto_bind_head_and_sun"
    bl_label = "Auto-Bind Head & Sun"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def description(cls, context, properties):
        from .translations import tr
        return tr(
            "Automatically find the head bone, create/bind SDF_HeadRef (aligned to face direction) & SDF_Sun, and refresh face drivers",
            "自动查找角色头骨、创建并绑定按真实脸部朝向对齐的 SDF_HeadRef 空物体与太阳光，并刷新全部面部驱动器",
        )

    def execute(self, context):
        try:
            _sun, _head, info = auto_bind_head_and_sun(context, create_sun_if_missing=True)
            self.report({"INFO"}, info)
            return {"FINISHED"}
        except Exception as e:
            self.report({"ERROR"}, f"Auto-bind failed: {e}")
            return {"CANCELLED"}


class AFSB_OT_open_baked_sdf_folder(bpy.types.Operator):
    """Open the folder containing the current baked SDF texture in the file browser"""
    bl_idname = "afsb.open_baked_sdf_folder"
    bl_label = "Open SDF Output Folder"
    bl_options = {"REGISTER"}

    @classmethod
    def description(cls, context, properties):
        from .translations import tr
        return tr(
            "Open the folder containing the current baked SDF texture in your file browser",
            "在文件管理器中定位并打开当前烘焙的 SDF 贴图所在文件夹",
        )

    def execute(self, context):
        sdf_root, _, _ = _get_roots()
        info = _get_display_sdf_card(context)
        target = info["out_png"] if (info and info.get("out_png") and os.path.exists(info["out_png"])) else sdf_root
        os.makedirs(sdf_root, exist_ok=True)
        if not os.path.exists(target):
            target = sdf_root
        if os.name == "nt":
            if os.path.isfile(target):
                subprocess.Popen(["explorer", "/select,", os.path.normpath(target)])
            else:
                os.startfile(os.path.normpath(target))
        else:
            bpy.ops.wm.path_open(filepath=os.path.dirname(target) if os.path.isfile(target) else target)
        self.report({"INFO"}, f"Opened: {target}")
        return {"FINISHED"}


class AFSB_OT_quick_preview_bake_sdf(bpy.types.Operator):
    """Quickly bake a 512px preview SDF texture and apply it to the face without modifying saved library files"""
    bl_idname = "afsb.quick_preview_bake_sdf"
    bl_label = "512px Quick Preview Bake"
    bl_options = {"REGISTER"}

    @classmethod
    def description(cls, context, properties):
        from .translations import tr
        return tr(
            "Quickly bake a 512px preview SDF texture and apply it to the face without modifying saved library files",
            "极速烘焙 512px 临时预览 SDF 贴图并自动上脸检查，不覆盖正式贴图库文件",
        )

    def execute(self, context):
        global _active_job
        if _active_job is not None and _active_job["proc"].poll() is None:
            el = int(time.perf_counter() - _active_job["start_t"])
            self.report({"WARNING"}, f"Background bake in progress ({el}s elapsed), please wait...")
            return {"CANCELLED"}

        scene = context.scene
        raw_name = getattr(scene, "afsb_bake_name", "").strip()
        fmt = str(getattr(scene, "afsb_bake_format", "DUAL")).upper()
        tw = _read_scene_tweaks(scene)
        t0 = time.perf_counter()
        try:
            _, _, tmp_root = _get_roots()
            obj, polys, mat = resolve_target_face_mesh_and_polys(context)
            slots_text = _format_slots_summary(obj, polys)
            stem = _sanitize_name(raw_name) if raw_name else _infer_char_name(obj, mat)
            os.makedirs(tmp_root, exist_ok=True)
            out_png = os.path.join(tmp_root, f"_preview_{stem}.png")
            out_json = os.path.join(tmp_root, f"_preview_{stem}.sdfproject.json")

            face, uvs, uv_name, auto_sdf_uv = extract_face_data_safe(obj, polys, output_mode=fmt)
            proj, meta = build_sdf_project_auto(face, os.path.splitext(out_png)[0], resolution=512, obj=obj, tweaks=tw)
        except Exception as e:
            self.report({"ERROR"}, f"Preview pre-check failed: {e}")
            return {"CANCELLED"}

        if bpy.app.background:
            try:
                _run_bake_core(proj, face.projected, uvs, out_png, out_json, output_mode=fmt)
                _apply_baked_sdf_to_scene(out_png, obj.name, mat.name if mat else None, uv_layer_name=uv_name, is_preview=True, polys=polys, face=face)
                _update_last_bake_info(out_png, out_png, obj.name, slots_text, len(polys), uv_name, auto_sdf_uv, 512, True, time.perf_counter() - t0, "512px Quick Preview (temp)")
                self.report({"INFO"}, f"512px preview applied: {out_png}")
                return {"FINISHED"}
            except Exception as e:
                self.report({"ERROR"}, f"Preview bake failed: {e}")
                return {"CANCELLED"}

        proc, job_dir, log_path, prog_path = _spawn_bg_bake_process(proj, face.projected, uvs, out_png, out_json, output_mode=fmt)
        _active_job = {
            "proc": proc,
            "job_dir": job_dir,
            "log_path": log_path,
            "progress_path": prog_path,
            "progress": 0.05,
            "stage": "Starting 512px preview bake...",
            "out_png": out_png,
            "out_json": out_json,
            "rel_png": out_png,
            "obj_name": obj.name,
            "mat_name": mat.name if mat else None,
            "slots_text": slots_text,
            "uv_name": uv_name,
            "auto_sdf_uv": auto_sdf_uv,
            "auto_check": False,
            "is_preview": True,
            "output_mode": fmt,
            "pass_idx": 1,
            "res": 512,
            "face": face,
            "uvs": uvs,
            "polys": polys,
            "meta": meta,
            "tweaks": tw,
            "start_t": t0,
        }
        bpy.app.timers.register(_poll_bg_bake, first_interval=0.5)
        self.report({"INFO"}, "Started 512px quick preview bake in background")
        return {"FINISHED"}


class AFSB_OT_auto_bake_face_sdf(bpy.types.Operator):
    """Auto-detect character face mesh and bake a 16-bit Dual-Channel RGB or Grayscale SDF map in the background"""
    bl_idname = "afsb.auto_bake_face_sdf"
    bl_label = "Auto-Bake Face SDF"
    bl_options = {"REGISTER"}

    @classmethod
    def description(cls, context, properties):
        from .translations import tr
        return tr(
            "Auto-detect character face mesh and bake a 16-bit Dual-Channel RGB or Grayscale SDF map in the background",
            "自动识别角色脸部并在后台非阻塞烘焙 16-bit 双通道彩色或通用灰度 SDF 贴图",
        )

    def execute(self, context):
        global _active_job
        if _active_job is not None and _active_job["proc"].poll() is None:
            el = int(time.perf_counter() - _active_job["start_t"])
            self.report({"WARNING"}, f"Background bake in progress ({el}s elapsed), please wait...")
            return {"CANCELLED"}

        scene = context.scene
        raw_cat = getattr(scene, "afsb_bake_category", "").strip()
        cat = _sanitize_name(raw_cat) if raw_cat else ""
        res = int(getattr(scene, "afsb_bake_resolution", "2048"))
        fmt = str(getattr(scene, "afsb_bake_format", "DUAL")).upper()
        raw_name = getattr(scene, "afsb_bake_name", "").strip()
        tw = _read_scene_tweaks(scene)
        if _has_active_tweaks(tw):
            _backup_scene_tweaks(scene)
        t0 = time.perf_counter()

        try:
            sdf_root, json_root, _ = _get_roots()
            obj, polys, mat = resolve_target_face_mesh_and_polys(context)
            slots_text = _format_slots_summary(obj, polys)
            stem = _sanitize_name(raw_name) if raw_name else _infer_char_name(obj, mat)
            if not stem.lower().endswith("sdf"):
                stem = f"{stem}_sdf"
            if cat:
                out_png = os.path.join(sdf_root, cat, stem + ".png")
                out_json = os.path.join(json_root, cat, stem + ".sdfproject.json")
                rel_png = f"{cat}/{stem}.png"
            else:
                out_png = os.path.join(sdf_root, stem + ".png")
                out_json = os.path.join(json_root, stem + ".sdfproject.json")
                rel_png = f"{stem}.png"

            face, uvs, uv_name, auto_sdf_uv = extract_face_data_safe(obj, polys, output_mode=fmt)
            proj, meta = build_sdf_project_auto(face, os.path.splitext(out_png)[0], resolution=res, obj=obj, tweaks=tw)
        except Exception as e:
            self.report({"ERROR"}, f"Bake pre-check failed: {e}")
            return {"CANCELLED"}

        # Headless/background CLI mode: run synchronously
        do_check = bool(getattr(scene, "afsb_bake_auto_check", True)) and (not _has_active_tweaks(tw))
        if bpy.app.background:
            try:
                _run_bake_core(proj, face.projected, uvs, out_png, out_json, output_mode=fmt)
                chk_tag = ""
                chk_short = ""
                if do_check:
                    chk = run_render_self_check(obj, polys, face, out_png, uv_name, meta)
                    if chk.get("ok") and chk.get("need_adjust"):
                        dy = float(chk["delta_y"])
                        tw["tri_dy"] = float(np.clip(tw.get("tri_dy", 0.0) + dy, -0.08, 0.08))
                        try:
                            scene.afsb_tweak_tri_dy = round(tw["tri_dy"] * 100.0, 1)
                        except Exception:
                            pass
                        proj, meta = build_sdf_project_auto(face, os.path.splitext(out_png)[0], resolution=res, obj=obj, tweaks=tw)
                        _run_bake_core(proj, face.projected, uvs, out_png, out_json, output_mode=fmt)
                        chk_tag = f" [Self-Check adjusted Y={dy*100:+.1f}%]"
                        chk_short = f"Auto-adjusted (Y={dy*100:+.1f}%)"
                    elif chk.get("ok"):
                        chk_short = f"Self-check OK (gap={chk['actual_gap']:.3f})"
                    elif chk.get("warning"):
                        chk_tag = f" [Self-Check Warning: {chk['warning']}]"
                        chk_short = f"Self-check warning: {chk['warning']}"
                _apply_baked_sdf_to_scene(rel_png, obj.name, mat.name if mat else None, uv_layer_name=uv_name, polys=polys, face=face)
                _update_last_bake_info(out_png, rel_png, obj.name, slots_text, len(polys), uv_name, auto_sdf_uv, res, False, time.perf_counter() - t0, chk_short)
                tag_uv = " [Auto SDF_UV]" if auto_sdf_uv else ""
                fmt_lbl = "Grayscale" if fmt == "GRAYSCALE" else "Dual-RGB"
                self.report({"INFO"}, f"Baked & applied ({fmt_lbl}): {rel_png} (polys={len(polys)}, noseY={meta['ny']}){tag_uv}{chk_tag}")
                return {"FINISHED"}
            except Exception as e:
                self.report({"ERROR"}, f"Bake failed: {e}")
                return {"CANCELLED"}

        # GUI mode: spawn non-blocking background Python subprocess so UI stays 100% responsive
        proc, job_dir, log_path, prog_path = _spawn_bg_bake_process(proj, face.projected, uvs, out_png, out_json, output_mode=fmt)

        _active_job = {
            "proc": proc,
            "job_dir": job_dir,
            "log_path": log_path,
            "progress_path": prog_path,
            "progress": 0.05,
            "stage": "Starting background bake...",
            "out_png": out_png,
            "out_json": out_json,
            "rel_png": rel_png,
            "obj_name": obj.name,
            "mat_name": mat.name if mat else None,
            "slots_text": slots_text,
            "uv_name": uv_name,
            "auto_sdf_uv": auto_sdf_uv,
            "auto_check": do_check,
            "is_preview": False,
            "output_mode": fmt,
            "pass_idx": 1,
            "res": res,
            "face": face,
            "uvs": uvs,
            "polys": polys,
            "meta": meta,
            "tweaks": tw,
            "start_t": t0,
        }
        bpy.app.timers.register(_poll_bg_bake, first_interval=0.5)
        fmt_lbl = "Grayscale" if fmt == "GRAYSCALE" else "Dual-RGB"
        self.report({"INFO"}, f"Started background bake: {rel_png} ({fmt_lbl} {res}px)")
        return {"FINISHED"}


def register_bake_props():
    if _on_load_pre_clear_preview not in bpy.app.handlers.load_pre:
        bpy.app.handlers.load_pre.append(_on_load_pre_clear_preview)

    bpy.types.Scene.afsb_bake_name = bpy.props.StringProperty(
        name="Character Name",
        default="",
        description="Leave blank to infer from the active mesh name",
    )
    bpy.types.Scene.afsb_bake_format = bpy.props.EnumProperty(
        name="SDF Format",
        items=_get_bake_format_items,
        default=0,
        description="Dual-Channel RGB works with atlas/off-center UVs (requires this add-on's node group). Grayscale exports a standard single-channel map for any external shader or game engine.",
    )
    bpy.types.Scene.afsb_bake_category = bpy.props.StringProperty(
        name="Subfolder",
        default="",
        description="Optional subfolder name inside the SDF texture root (leave blank to save directly in root)",
    )
    bpy.types.Scene.afsb_bake_resolution = bpy.props.EnumProperty(
        name="Resolution",
        items=_get_bake_res_items,
        default=0,
    )
    bpy.types.Scene.afsb_bake_auto_check = bpy.props.BoolProperty(
        name="Render Self-Check (Prevent Eye Overlap)",
        default=True,
        description="After Pass 1 baking, silently render a 256px ortho check image (~0.5s) to detect eye-corner overlap and auto-refine if needed",
    )
    def _on_scene_ui_lang_update(self, context):
        from . import translations
        translations.sync_global_translations()

    bpy.types.Scene.afsb_ui_lang = bpy.props.EnumProperty(
        name="Language",
        items=[
            ("AUTO", "Auto\u200b", "Follow Blender language"),
            ("EN", "EN\u200b", "Force English UI"),
            ("ZH", "中文", "强制简体中文"),
        ],
        default="AUTO",
        update=_on_scene_ui_lang_update,
    )
    bpy.types.Scene.afsb_ui_fold_bind = bpy.props.BoolProperty(
        name="Show Manual Reference Objects",
        default=False,
    )
    bpy.types.Scene.afsb_ui_fold_adv = bpy.props.BoolProperty(
        name="Show Advanced Settings & Fine-Tuning",
        default=False,
    )
    bpy.types.Scene.afsb_bake_show_tweak = bpy.props.BoolProperty(
        name="Show Fine-Tuning Controls",
        default=False,
        description="Legacy compatibility flag",
    )
    bpy.types.Scene.afsb_tweak_tri_dy = bpy.props.FloatProperty(
        name="Eye Triangle Vertical Offset",
        default=0.0, min=-8.0, max=8.0, step=10, precision=1, subtype="PERCENTAGE",
        update=_on_tweak_prop_updated,
        description="Percent of face height. Positive moves up toward eye, negative moves down",
    )
    bpy.types.Scene.afsb_tweak_tri_dx = bpy.props.FloatProperty(
        name="Eye Triangle Horizontal Offset",
        default=0.0, min=-6.0, max=6.0, step=10, precision=1, subtype="PERCENTAGE",
        update=_on_tweak_prop_updated,
        description="Percent of face width. Positive moves inward toward nose, negative moves outward (mirrored)",
    )
    bpy.types.Scene.afsb_tweak_tri_scale = bpy.props.FloatProperty(
        name="Eye Triangle Scale",
        default=100.0, min=60.0, max=150.0, step=100, precision=0, subtype="PERCENTAGE",
        update=_on_tweak_prop_updated,
        description="Uniform scale around triangle centroid (100% = auto default)",
    )
    bpy.types.Scene.afsb_tweak_tri_v_json = bpy.props.StringProperty(
        name="Eye Triangle Custom Vertex Offsets",
        default="",
        update=_on_tweak_prop_updated,
        description="JSON storing custom viewport-edited offsets for the 3 eye triangle vertices",
    )
    bpy.types.Scene.afsb_tweak_nose_dy = bpy.props.FloatProperty(
        name="Nose Shadow Vertical Offset",
        default=0.0, min=-6.0, max=6.0, step=10, precision=1, subtype="PERCENTAGE",
        update=_on_tweak_prop_updated,
        description="Percent of face height for nose teardrop shadow vertical shift",
    )
    bpy.types.Scene.afsb_tweak_nose_scale = bpy.props.FloatProperty(
        name="Nose Shadow Scale",
        default=100.0, min=60.0, max=150.0, step=100, precision=0, subtype="PERCENTAGE",
        update=_on_tweak_prop_updated,
        description="Overall scale for nose teardrop shadow (100% = auto default)",
    )
    bpy.types.Scene.afsb_tweak_mouth_dy = bpy.props.FloatProperty(
        name="Lip Shadow Vertical Offset",
        default=0.0, min=-8.0, max=12.0, step=10, precision=1, subtype="PERCENTAGE",
        update=_on_tweak_prop_updated,
        description="Percent of face height for lower-lip shadow vertical shift",
    )
    bpy.types.Scene.afsb_tweak_mouth_scale = bpy.props.FloatProperty(
        name="Lip Shadow Width Scale",
        default=100.0, min=60.0, max=150.0, step=100, precision=0, subtype="PERCENTAGE",
        update=_on_tweak_prop_updated,
        description="Horizontal width scale for lower-lip crescent shadow (100% = auto default)",
    )
    bpy.types.Scene.afsb_saved_tweaks_json = bpy.props.StringProperty(
        name="Saved SDF Tweaks Backup",
        default="",
        description="Automatic backup of previous SDF fine-tuning parameters before reset or bake",
    )


def unregister_bake_props():
    _disable_preview_overlay()
    _clear_sdf_thumb_pcoll()
    if _on_load_pre_clear_preview in bpy.app.handlers.load_pre:
        bpy.app.handlers.load_pre.remove(_on_load_pre_clear_preview)
    for attr in (
        "afsb_bake_name", "afsb_bake_format", "afsb_bake_category", "afsb_bake_resolution",
        "afsb_bake_auto_check", "afsb_ui_lang", "afsb_ui_fold_bind", "afsb_ui_fold_adv",
        "afsb_bake_show_tweak", "afsb_tweak_tri_dy", "afsb_tweak_tri_dx",
        "afsb_tweak_tri_scale", "afsb_tweak_tri_v_json", "afsb_tweak_nose_dy", "afsb_tweak_nose_scale",
        "afsb_tweak_mouth_dy", "afsb_tweak_mouth_scale", "afsb_saved_tweaks_json",
    ):
        if hasattr(bpy.types.Scene, attr):
            delattr(bpy.types.Scene, attr)


BAKE_CLASSES = (
    AFSB_OT_interactive_sdf_edit,
    AFSB_OT_toggle_sdf_preview,
    AFSB_OT_reset_bake_tweaks,
    AFSB_OT_restore_saved_tweaks,
    AFSB_OT_view_baked_sdf_image,
    AFSB_OT_auto_bind_head_and_sun,
    AFSB_OT_open_baked_sdf_folder,
    AFSB_OT_quick_preview_bake_sdf,
    AFSB_OT_auto_bake_face_sdf,
)

