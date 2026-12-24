# -*- coding: utf-8 -*-
r"""
独立全流程通用面部 SDF 烘焙与可视化编辑模块（100% 纯 NumPy 内置，零外部插件依赖）。
特性：
  1. 支持双输出格式：
     - 通用灰度 SDF（16-bit 单通道左暗右亮全画布延展，推荐分享，兼容全网三渲二着色器）；
     - 双通道彩色 SDF（16-bit R/G/B，兼容非对称脸型与已有老工程）；
  2. 兼容「脸身合一单网格」「大合图 Atlas」「多材质混杂面部」「UDIM 越界 UV」「重叠半脸 UV」；
  3. 内置一键自动绑定头部空物体（CHILD_OF 头骨防歪头）与太阳光；
  4. 纯自研 3D 视口鼠标直拖与手捏角点（左下角微胶囊状态条 + 原生底部状态栏快捷键）；
  5. GUI 下通过独立后台 Blender 子进程异步烘焙（不卡界面），支持自定义保存路径（跨电脑零报错）。
"""

import bpy
import os
import sys
import math
import json
import time
import shutil
import subprocess
from collections import deque
import numpy as np
from mathutils import Matrix, Vector

def _get_roots():
    """跨电脑安全解析 SDF 根目录、JSON 工程目录与临时烘焙目录。"""
    try:
        from . import get_sdf_dir
        root = get_sdf_dir()
    except Exception:
        root = os.path.join(os.path.expanduser("~"), "Documents", "Face_SDF_Textures")
    json_r = os.path.join(root, "工程文件_JSON")
    tmp_r = os.path.join(json_r, "_tmp_bake")
    return root, json_r, tmp_r


def _get_sdf_engine():
    """导入内置纯 NumPy SDF 引擎（同时支持插件包导入与 --background 独立子进程导入）。"""
    try:
        from . import sdf_engine as _eng
        return _eng
    except Exception:
        here = os.path.dirname(os.path.abspath(__file__))
        if here not in sys.path:
            sys.path.insert(0, here)
        import sdf_engine as _eng
        return _eng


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
            (np.abs(cs[:, 0] - hpos.x) < r_head)
            & (cs[:, 2] > hpos.z - total_h * 0.05)
            & (cs[:, 2] < hpos.z + total_h * 0.22)
        )
        in_ratio = float(in_head.mean())
        if in_ratio < 0.65:
            continue
        front_cnt = int((in_head & (ns[:, 1] < -0.15)).sum())
        if front_cnt < 350:
            continue
        hc = cs[in_head]
        z_span = float(hc[:, 2].max() - hc[:, 2].min())
        x_span = float(hc[:, 0].max() - hc[:, 0].min())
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
            raise RuntimeError("请先选中包含角色脸部的网格物体")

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

    raise RuntimeError(
        f"未能在「{obj.name}」自动识别面部材质槽，请在材质列表选中脸部材质，或在编辑模式框选脸部面后再点击烘焙"
    )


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
    """为全局或局部左右重叠 / 背面叠压 UV 模型无损创建第二套专属 UV 层 'SDF_UV'（保留原 UVMap 给底色贴图使用）。
    采用「耳后与内腔切缝 + 脑后无奇点扇形投影」：
    - 前脸/侧脸多边形独享主画布 U∈[0.08, 0.92] × V∈[0.05, 0.95]，0 极点、0 跨缝拉丝、左/右 100% 零重叠；
    - 后脑勺与眼窝/口腔等背向内腔多边形安全收拢至左右外侧窄边带 [0.01,0.05] / [0.95,0.99]，
      彻底杜绝后脑勺或眼窝内腔背面三角形压盖前脸！"""
    mesh = obj.data
    uv_layer = mesh.uv_layers.get("SDF_UV")
    if uv_layer is None:
        uv_layer = mesh.uv_layers.new(name="SDF_UV")

    mw = obj.matrix_world
    rot_m = mw.to_3x3()
    verts_set = set()
    for pi in sel_polys:
        verts_set.update(mesh.polygons[pi].vertices)
    vis = list(verts_set)

    cos_w = np.array([mw @ mesh.vertices[vi].co for vi in vis], dtype=np.float64)
    v_co = {vi: co for vi, co in zip(vis, cos_w)}
    x_min, x_max = float(cos_w[:, 0].min()), float(cos_w[:, 0].max())
    y_min, y_max = float(cos_w[:, 1].min()), float(cos_w[:, 1].max())
    z_min, z_max = float(cos_w[:, 2].min()), float(cos_w[:, 2].max())
    xc = 0.5 * (x_min + x_max)
    y_span = max(y_max - y_min, 1e-5)
    z_span = max(z_max - z_min, 1e-5)

    # 先按多边形中心与世界法线切分前脸 vs 后脑勺/背向内腔（MMD -Y 为正前，耳后背向或任何显著背向内腔 ny > 0.25 均隔离）
    y_back_cut = y_min + y_span * 0.52
    front_polys = []
    back_polys = []
    for pi in sel_polys:
        poly = mesh.polygons[pi]
        cw = mw @ poly.center
        nw = (rot_m @ poly.normal).normalized()
        if (cw.y > y_back_cut and nw.y > 0.15) or (nw.y > 0.25):
            back_polys.append(pi)
        else:
            front_polys.append(pi)

    if not front_polys:
        front_polys = list(sel_polys)
        back_polys = []

    # 仅用前脸顶点确定扇形投影中心（严格位于前脸最后方之外，数学保证 0 极点、0 拉丝！）
    f_vis = {vi for pi in front_polys for vi in mesh.polygons[pi].vertices}
    f_cos = np.array([v_co[vi] for vi in f_vis], dtype=np.float64)
    fy_max = float(f_cos[:, 1].max())
    fy_span = max(fy_max - float(f_cos[:, 1].min()), 1e-5)
    yc_front = fy_max + max(fy_span * 0.35, (x_max - x_min) * 0.35, 0.04)

    f_thetas = {vi: math.atan2(float(v_co[vi][0] - xc), float(-(v_co[vi][1] - yc_front))) for vi in f_vis}
    max_abs_th = max((abs(t) for t in f_thetas.values()), default=1e-4)
    if max_abs_th < 1e-4:
        max_abs_th = 1e-4

    # 写入前脸 loop UV：铺满中央主画布 U∈[0.08, 0.92] × V∈[0.05, 0.95]
    for pi in front_polys:
        poly = mesh.polygons[pi]
        for vi, li in zip(poly.vertices, poly.loop_indices):
            u = 0.5 + (f_thetas[vi] / max_abs_th) * 0.42
            v = 0.05 + ((float(v_co[vi][2]) - z_min) / z_span) * 0.90
            uv_layer.data[li].uv = (float(np.clip(u, 0.08, 0.92)), float(np.clip(v, 0.04, 0.96)))

    # 写入后脑勺 loop UV：严格隔离在左右最外侧窄带 [0.01, 0.05]（左后）与 [0.95, 0.99]（右后），绝不踏入前脸区域！
    if back_polys:
        half_x = max(0.5 * (x_max - x_min), 1e-5)
        for pi in back_polys:
            poly = mesh.polygons[pi]
            cw = mw @ poly.center
            side_right = (cw.x >= xc)
            for vi, li in zip(poly.vertices, poly.loop_indices):
                co = v_co[vi]
                t_x = min(1.0, abs(float(co[0] - xc)) / half_x)
                u = (0.99 - 0.035 * t_x) if side_right else (0.01 + 0.035 * t_x)
                v = 0.05 + ((float(co[2]) - z_min) / z_span) * 0.90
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


def extract_face_data_safe(obj, sel_polys, output_mode="DUAL"):
    """在静置姿态下用纯 NumPy 内置引擎提取面部 3D 投影与 UV（自动关修改器恢复，自动处理 UDIM/重叠UV/大合图偏心UV）。
    返回 (face, uvs, used_uv_layer_name, auto_created_sdf_uv)。"""
    eng = _get_sdf_engine()
    uv_l = obj.data.uv_layers.get("UVMap") or obj.data.uv_layers.active
    if uv_l is None:
        raise RuntimeError(f"物体「{obj.name}」没有 UV 层")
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
        "tri_dy": float(getattr(scene, "usdf_tweak_tri_dy", 0.0)) / 100.0,
        "tri_dx": float(getattr(scene, "usdf_tweak_tri_dx", 0.0)) / 100.0,
        "tri_scale": float(getattr(scene, "usdf_tweak_tri_scale", 100.0)) / 100.0,
        "tri_v_offsets": _parse_tri_v_offsets(getattr(scene, "usdf_tweak_tri_v_json", "")),
        "nose_dy": float(getattr(scene, "usdf_tweak_nose_dy", 0.0)) / 100.0,
        "nose_scale": float(getattr(scene, "usdf_tweak_nose_scale", 100.0)) / 100.0,
        "mouth_dy": float(getattr(scene, "usdf_tweak_mouth_dy", 0.0)) / 100.0,
        "mouth_scale": float(getattr(scene, "usdf_tweak_mouth_scale", 100.0)) / 100.0,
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
    lip_y = float(np.clip(lip_y + tw_mouth_dy, 0.025, mouth_bottom_y + 0.025))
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
    return s or "角色"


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
    return "新角色"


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
    _write_bake_progress(progress_path, 0.05, "初始化纯 NumPy SDF 引擎...")
    eng = _get_sdf_engine()

    size = int(proj["settings"]["resolution"])
    pad_px = int(proj["settings"].get("padding", 8))
    smooth_base = float(proj["settings"].get("smoothing", 1.8))
    is_gray = str(output_mode or "GRAYSCALE").upper() == "GRAYSCALE"

    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)

    _write_bake_progress(progress_path, 0.12, "1/6 投影 3D 面部深度")
    depth = eng.project_face_depth(projected, size)
    valid_dom = np.isfinite(depth)

    _write_bake_progress(progress_path, 0.28, "2/6 编译 13 帧 SDF 距离场" + (" (灰度极速)" if is_gray else " (双通道)"))
    ltr_frames = proj["sweeps"][eng.LTR]
    thr_ltr = eng.compile_sweep_threshold(ltr_frames, eng.LTR, size, valid_domain=valid_dom)
    thr_rtl = None
    if not is_gray:
        rtl_frames = proj["sweeps"][eng.RTL]
        thr_rtl = eng.compile_sweep_threshold(rtl_frames, eng.RTL, size, valid_domain=valid_dom)

    _write_bake_progress(progress_path, 0.56, "3/6 平滑 SDF 过渡场")
    sigma = smooth_base * (size / 1024.0)
    thr_ltr = eng.gaussian_smooth_2d(thr_ltr, sigma)
    if thr_rtl is not None:
        thr_rtl = eng.gaussian_smooth_2d(thr_rtl, sigma)

    _write_bake_progress(progress_path, 0.72, "4/6 烘焙像素至 UV 贴图")
    image = eng.bake_to_uv(thr_ltr, thr_rtl, uvs, projected, size)

    _write_bake_progress(progress_path, 0.88, "5/6 嘴洞补齐与边缘外扩")
    if is_gray:
        # 先精准填充嘴洞，再沿人脸轮廓做 pad_px 边缘外扩 + 干净纯黑背景（标准灰度 SDF 外观！）
        image = _close_small_holes_in_coverage_b(image, pad_px=0)
        image = eng.pad_grayscale_clean(image, pad_px=pad_px)
    else:
        # 双通道：先将真实皮肤 R/G 外扩 pad_px，再补嘴洞与 2px 柔边 B 保护（彻底消除皮肤边缘黑线！）
        image = eng.pad_uv_image(image, pad_px=pad_px, fill_bg_yellow=True)
        image = _close_small_holes_in_coverage_b(image, pad_px=pad_px)

    _write_bake_progress(progress_path, 0.95, "6/6 导出 16-bit 无损 PNG")
    eng.save_png_16bit_rgb(out_png, image)

    try:
        proj_save = dict(proj)
        proj_save["output_mode"] = "GRAYSCALE" if is_gray else "DUAL"
        with open(out_json, "w", encoding="utf-8") as jf:
            json.dump(proj_save, jf, ensure_ascii=False, indent=2)
    except Exception as e:
        print("[一键烘焙] 写入 JSON 工程跳过:", e)

    _write_bake_progress(progress_path, 1.0, "烘焙完成")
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


def auto_bind_head_and_sun(context, target_obj=None, create_sun_if_missing=True):
    """一键自动绑定头部空物体到头骨 + 查找/创建太阳光 + 写入面板并刷新全部三渲二面部驱动器。
    返回 (sun_obj, head_empty, info_text)。"""
    from . import _scene_sun, bind_face_sdf_drivers

    scene = context.scene
    mesh_obj = target_obj
    if mesh_obj is None or mesh_obj.type != "MESH":
        act = getattr(context, "active_object", None)
        if act is not None and act.type == "MESH":
            mesh_obj = act
        else:
            try:
                mesh_obj, _, _ = resolve_target_face_mesh_and_polys(context)
            except Exception:
                mesh_obj = None

    # 1. 查找或创建太阳灯
    sun = None
    if getattr(scene, "usdf_face_sun", ""):
        cand = scene.objects.get(scene.usdf_face_sun)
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
        ld = bpy.data.lights.new(name="SDF_太阳光", type="SUN")
        ld.energy = 2.0
        sun = bpy.data.objects.new(name="SDF_太阳光", object_data=ld)
        scene.collection.objects.link(sun)
        sun.location = (0.0, -2.5, 2.5)
        sun.rotation_euler = (math.radians(55.0), 0.0, math.radians(-35.0))
        sun_created = True

    # 2. 查找头骨并创建/复用防歪头 SDF_头部参考 空物体
    arm, head_bone = _find_armature_and_head_bone(context, target_obj=mesh_obj or getattr(context, "active_object", None))

    head_empty = None
    if getattr(scene, "usdf_face_head", ""):
        cand = scene.objects.get(scene.usdf_face_head)
        if cand is not None and cand.type == "EMPTY":
            head_empty = cand
    if head_empty is None:
        for nm in ("SDF_头部参考", "空物体", "head_ref", "Face_Ref"):
            cand = scene.objects.get(nm)
            if cand is not None and cand.type == "EMPTY":
                head_empty = cand
                break
    if head_empty is None:
        head_empty = bpy.data.objects.new("SDF_头部参考", None)
        scene.collection.objects.link(head_empty)
        head_empty.empty_display_type = "CIRCLE"
        head_empty.empty_display_size = 0.13
        head_empty.show_axis = True
        head_empty.hide_render = True
        head_empty.show_in_front = True
    elif head_empty.name == "SDF_头部参考" and head_empty.empty_display_type == "ARROWS":
        head_empty.empty_display_type = "CIRCLE"
        head_empty.empty_display_size = 0.13
        head_empty.show_axis = True

    bind_desc = ""
    if arm is not None and head_bone:
        # 清理旧父级和旧 CHILD_OF，改用精准 CHILD_OF 约束：静置时世界旋转严格 (0,0,0) 正对 -Y，转头时同步跟随！
        head_empty.parent = None
        for con in list(head_empty.constraints):
            if con.type == "CHILD_OF" or con.name.startswith("SDF_绑头骨"):
                head_empty.constraints.remove(con)
        pb = arm.pose.bones[head_bone]
        bone_world = arm.matrix_world @ pb.matrix
        head_pos = bone_world.translation.copy()

        head_empty.matrix_world = Matrix.Translation(head_pos)
        context.view_layer.update()

        con = head_empty.constraints.new(type="CHILD_OF")
        con.name = "SDF_绑头骨"
        con.target = arm
        con.subtarget = head_bone
        con.inverse_matrix = bone_world.inverted_safe()
        context.view_layer.update()
        bind_desc = f"头骨「{arm.name} / {head_bone}」"
    elif mesh_obj is not None:
        # 无骨架白模：将空物体放到网格上部中心并设网格为父级
        for con in list(head_empty.constraints):
            if con.type == "CHILD_OF" or con.name.startswith("SDF_绑头骨"):
                head_empty.constraints.remove(con)
        bb = [mesh_obj.matrix_world @ Vector(c) for c in mesh_obj.bound_box]
        cx = 0.5 * (min(v.x for v in bb) + max(v.x for v in bb))
        cy = 0.5 * (min(v.y for v in bb) + max(v.y for v in bb))
        z_top = max(v.z for v in bb)
        z_bot = min(v.z for v in bb)
        head_pos = Vector((cx, cy, z_bot + (z_top - z_bot) * 0.85))
        head_empty.parent = mesh_obj
        head_empty.matrix_parent_inverse = mesh_obj.matrix_world.inverted_safe()
        head_empty.matrix_world = Matrix.Translation(head_pos)
        context.view_layer.update()
        bind_desc = f"物体「{mesh_obj.name}」"
    else:
        bind_desc = "独立空物体（未找到骨架）"

    # 3. 回填场景面板字段
    if sun is not None:
        scene.usdf_face_sun = sun.name
    if head_empty is not None:
        scene.usdf_face_head = head_empty.name

    # 4. 刷新当前场景全部 三渲二面部 节点组驱动器
    drv_cnt = 0
    if sun is not None and head_empty is not None:
        for g in bpy.data.node_groups:
            if g.name.startswith("三渲二面部") or g.nodes.get("SDF_双通道解码") is not None or g.nodes.get("SDF_光照进度") is not None:
                try:
                    bind_face_sdf_drivers(g, sun, head_empty)
                    drv_cnt += 1
                except Exception:
                    pass


    sun_tag = f"新建太阳光「{sun.name}」" if sun_created else (f"太阳光「{sun.name}」" if sun else "未找到太阳光")
    info = f"已绑定「{head_empty.name}」→ {bind_desc}，{sun_tag}，更新 {drv_cnt} 组驱动器"
    return sun, head_empty, info


def _sync_split_face_subslots_material(obj_name, mat_name, polys, sun, head, uv_layer_name, ng=None):
    """独立纯 SDF 版：按需一键为脸部主槽及所有拆脸子槽（如 顎 / 顔_口周辺）接入实时 SDF 面部着色。"""
    if not obj_name or not polys or ng is None:
        return
    obj = bpy.data.objects.get(obj_name)
    if obj is None or obj.type != "MESH" or not obj.data.materials:
        return
    scene = bpy.context.scene
    auto_apply = bool(getattr(scene, "usdf_auto_apply_shader", True))
    if not auto_apply:
        return
    try:
        from . import apply_sdf_to_face_slots
        tint = tuple(getattr(scene, "usdf_shadow_tint", (0.78, 0.66, 0.69))) + (1.0,)
        n_mat = apply_sdf_to_face_slots(obj, polys, ng, shadow_tint=tint)
        print(f"[纯SDF自动挂载] 已为「{obj.name}」的 {n_mat} 个脸部槽位接入实时 SDF 着色")
    except Exception as e:
        print("[纯SDF自动挂载] 跳过:", e)



def _apply_baked_sdf_to_scene(rel_png, obj_name=None, mat_name=None, uv_layer_name="UVMap", is_preview=False, polys=None):
    """烘焙完成后自动挂载贴图、强制刷新像素、补齐头骨与太阳光绑定、同步拆脸子槽材质、设置正确 UV 层并更新驱动器。"""
    from . import ensure_face_sdf_group, _scene_sun, get_sdf_texture_items, load_sdf_texture, _sync_face_ng_channel_mode, bind_face_sdf_drivers

    scene = bpy.context.scene
    norm_rel = rel_png.replace("\\", "/")
    if not is_preview:
        items = get_sdf_texture_items(None, None)
        for ident, rel, _ in items:
            if rel == norm_rel:
                try:
                    scene.usdf_face_sdf_texture = ident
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

    sun = scene.objects.get(scene.usdf_face_sun) if getattr(scene, "usdf_face_sun", "") else _scene_sun(scene)
    head = scene.objects.get(scene.usdf_face_head) if getattr(scene, "usdf_face_head", "") else None
    if not head:
        for o in scene.objects:
            if o.type == "EMPTY" and (o.name in ("SDF_头部参考", "空物体", "空物体.001", "head_ref", "Face_Ref") or "SDF参考" in o.name or "头" in o.name):
                head = o
                break
    # 烘焙完成后若太阳灯或头部参考仍缺失，自动一键顺手绑定！
    if sun is None or head is None:
        try:
            target_o = bpy.data.objects.get(obj_name) if obj_name else None
            sun, head, _ = auto_bind_head_and_sun(bpy.context, target_obj=target_o, create_sun_if_missing=True)
        except Exception as e:
            print("[一键烘焙] 自动补绑头骨/太阳光跳过:", e)

    ng = ensure_face_sdf_group(sdf_path=rel_png if is_preview else norm_rel, sun_obj=sun, head_obj=head)
    if ng and uv_layer_name:
        uv_n = ng.nodes.get("UV 贴图")
        if uv_n and uv_n.type == "UVMAP":
            uv_n.uv_map = uv_layer_name

    # 自动为脸部主槽与同源拆脸子槽（如 顎 / 顔_口周辺）接入实时 SDF 面部着色！
    if polys:
        _sync_split_face_subslots_material(obj_name, mat_name, polys, sun, head, uv_layer_name, ng=ng)

    # Also update any other 三渲二面部.* node groups in scene
    for g in bpy.data.node_groups:
        if g != ng and g.name.startswith("三渲二面部") and g.nodes.get("SDF_双通道解码") is not None:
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

    worker_py = os.path.abspath(__file__)
    cmd = [
        bpy.app.binary_path, "--background", "--factory-startup",
        "--python", worker_py, "--", "--run-bg-job", job_json,
    ]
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
        if g.name.startswith("三渲二面部") and g.nodes.get("SDF_双通道解码") is not None:
            for n in g.nodes:
                if n.type == "TEX_IMAGE" and n.image:
                    fp = bpy.path.abspath(n.image.filepath)
                    if fp and os.path.exists(fp):
                        return fp
    try:
        from . import resolve_sdf_filename, get_sdf_dir
        scene = getattr(context, "scene", None)
        ident = getattr(scene, "usdf_face_sdf_texture", "") if scene else ""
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
        arr1 = np.array(im1.pixels[:], dtype=np.float32).reshape((res, res, 4))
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
            arr_alb = np.array(im2.pixels[:], dtype=np.float32).reshape((res, res, 4))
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

        def _find_tri_blob(sdf_ch, side_left, eye_st):
            if eye_st is None:
                return None
            dark_half_x = (NX < 0.48) if side_left else (NX > 0.52)
            sample_m = face_mask & dark_half_x & (NY > mouth_y) & (NY < 0.72)
            if int(sample_m.sum()) < 20 or float(np.median(sdf_ch[sample_m])) > 0.5:
                return None
            for thr in (0.365, 0.385, 0.41):
                lit_in_dark = face_mask & (sdf_ch > thr) & dark_half_x & (NY > mouth_y + 0.01) & (NY < eye_st["bot_ny"] + 0.045)
                for area, cy, cx in _connected_components_mask(lit_in_dark):
                    if area < 12:
                        continue
                    xs_n = nx_grid[cx]
                    ys_n = ny_grid[cy]
                    if side_left and float(xs_n.max()) > 0.475:
                        continue
                    if (not side_left) and float(xs_n.min()) < 0.525:
                        continue
                    tri_cx = float(np.median(xs_n))
                    if abs(tri_cx - eye_st["cx"]) > 0.14:
                        continue
                    return {
                        "area": area,
                        "top_ny": float(np.percentile(ys_n, 97)),
                        "bot_ny": float(np.percentile(ys_n, 3)),
                        "cx": tri_cx,
                    }
            return None

        lt = _find_tri_blob(sdf_r, True, le) or _find_tri_blob(sdf_g, True, le)
        rt = _find_tri_blob(sdf_g, False, re) or _find_tri_blob(sdf_r, False, re)

        gaps, eye_bots, tri_tops = [], [], []
        for e_st, t_st in ((le, lt), (re, rt)):
            if e_st and t_st:
                eye_bots.append(e_st["bot_ny"])
                tri_tops.append(t_st["top_ny"])
                gaps.append(e_st["bot_ny"] - t_st["top_ny"])

        if not gaps:
            return {"ok": False, "reason": "no_eye_or_tri_detected", "sec": round(time.perf_counter() - t0, 2)}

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


def _poll_bg_bake():
    global _active_job
    if _active_job is None:
        return None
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
                _active_job["stage"] = str(pd.get("stage", _active_job.get("stage", "")))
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
        # Pass-1 完成后，如开启「烘焙后渲染自检校位」且未启用手动微调，自动静默渲染正脸自检并按需触发 Pass-2 重烘
        if job.get("auto_check") and job.get("pass_idx", 1) == 1:
            obj = bpy.data.objects.get(job.get("obj_name") or "")
            face = job.get("face")
            polys = job.get("polys")
            meta = job.get("meta")
            if obj is not None and face is not None and polys and meta:
                chk = run_render_self_check(obj, polys, face, job["out_png"], job.get("uv_name", "UVMap"), meta)
                print("[一键烘焙][渲染自检]", chk)
                if chk.get("ok") and chk.get("need_adjust"):
                    dy = float(chk["delta_y"])
                    tw2 = dict(job.get("tweaks") or {})
                    tw2["tri_dy"] = float(np.clip(tw2.get("tri_dy", 0.0) + dy, -0.08, 0.08))
                    try:
                        bpy.context.scene.usdf_tweak_tri_dy = round(tw2["tri_dy"] * 100.0, 1)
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
                            "stage": "自动校位精修重烘...",
                            "pass_idx": 2,
                            "meta": meta2,
                            "tweaks": tw2,
                            "auto_dy": dy,
                        }
                        print(f"[一键烘焙] 渲染自检检测到倒三角偏差（gap={chk['actual_gap']:.3f}），已自动按 Y={dy*100:+.1f}% 启动精修重烘")
                        return 0.5
                    except Exception as e:
                        print("[一键烘焙] 自动重烘构建异常，保留首版结果:", e)
                elif chk.get("ok"):
                    check_note = f"（渲染自检通过，间距={chk['actual_gap']:.3f}）"
                    check_short = f"自检通过 (gap={chk['actual_gap']:.3f})"

        if job.get("pass_idx", 1) == 2 and job.get("auto_dy") is not None:
            check_note = f"（已渲染自检自动校位：倒三角 Y={job['auto_dy']*100:+.1f}%）"
            check_short = f"已自动校位 (Y={job['auto_dy']*100:+.1f}%)"

        is_prev = bool(job.get("is_preview", False))
        try:
            _apply_baked_sdf_to_scene(
                job["out_png"] if is_prev else job["rel_png"],
                job.get("obj_name"), job.get("mat_name"),
                uv_layer_name=job.get("uv_name", "UVMap"),
                is_preview=is_prev,
                polys=job.get("polys"),
            )
        except Exception as e:
            print("[一键烘焙] 挂载贴图异常:", e)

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
            check_text=check_short if not is_prev else "512px 极速预览（临时文件）",
        )

        extra = "（检测到重叠UV，已无损新建 SDF_UV 层）" if job.get("auto_sdf_uv") else ""
        if is_prev:
            msg = f"极速预览已上脸（512px, {dt:.1f}秒）{extra}"
        else:
            msg = f"专属 SDF 烘焙完成（{dt:.0f}秒）：{job['rel_png']}{extra}{check_note}"
        print("[一键烘焙]", msg)
        def _popup(self, _ctx):
            self.layout.label(text=msg)
            if is_prev:
                self.layout.label(text="请在 3D 视口转动太阳光检查，满意后再点正式烘焙 2048")
            else:
                self.layout.label(text="已自动加载贴图并刷新侧栏成图缩略图")
        try:
            bpy.context.window_manager.popup_menu(_popup, title="通用三渲二工具箱", icon="CHECKMARK")
        except Exception:
            pass
    else:
        print("[一键烘焙] 失败:", err_log)
        def _popup_err(self, _ctx):
            self.layout.label(text=f"烘焙失败 (code={ret})，请查看系统控制台")
        try:
            bpy.context.window_manager.popup_menu(_popup_err, title="一键 SDF 烘焙失败", icon="ERROR")
        except Exception:
            pass
    return None


def bake_character_sdf_sync(context, char_name="", category="其他角色", resolution=2048, tweaks=None, auto_render_check=None, output_mode=None):
    """同步烘焙入口（供后台无头测试或脚本调用），返回 (out_png, out_json, meta)。"""
    sdf_root, json_root, _ = _get_roots()
    obj, polys, mat = resolve_target_face_mesh_and_polys(context)
    stem = _sanitize_name(char_name) if char_name.strip() else _infer_char_name(obj, mat)
    if not stem.lower().endswith("sdf"):
        stem = f"{stem}专用sdf"

    out_png = os.path.join(sdf_root, category, stem + ".png")
    out_json = os.path.join(json_root, category, stem + ".sdfproject.json")
    rel_png = f"{category}/{stem}.png"

    sc = getattr(context, "scene", None)
    fmt = str(output_mode or getattr(sc, "usdf_bake_format", "DUAL")).upper()
    tw = dict(tweaks) if tweaks is not None else _read_scene_tweaks(sc)
    do_check = (bool(getattr(sc, "usdf_bake_auto_check", True)) if auto_render_check is None else bool(auto_render_check)) and (not _has_active_tweaks(tw))

    face, uvs, uv_name, auto_sdf_uv = extract_face_data_safe(obj, polys, output_mode=fmt)
    proj, meta = build_sdf_project_auto(face, os.path.splitext(out_png)[0], resolution=int(resolution), obj=obj, tweaks=tw)
    _run_bake_core(proj, face.projected, uvs, out_png, out_json, output_mode=fmt)

    self_check_res = None
    if do_check:
        self_check_res = run_render_self_check(obj, polys, face, out_png, uv_name, meta)
        if self_check_res.get("ok") and self_check_res.get("need_adjust"):
            dy = float(self_check_res["delta_y"])
            tw["tri_dy"] = float(np.clip(tw.get("tri_dy", 0.0) + dy, -0.08, 0.08))
            if sc is not None and hasattr(sc, "usdf_tweak_tri_dy"):
                try:
                    sc.usdf_tweak_tri_dy = round(tw["tri_dy"] * 100.0, 1)
                except Exception:
                    pass
            proj, meta = build_sdf_project_auto(face, os.path.splitext(out_png)[0], resolution=int(resolution), obj=obj, tweaks=tw)
            _run_bake_core(proj, face.projected, uvs, out_png, out_json, output_mode=fmt)

    _apply_baked_sdf_to_scene(rel_png, obj.name, mat.name if mat else None, uv_layer_name=uv_name, polys=polys)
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


# =============================================================================
# 3D 视口实时贴脸轮廓预览引擎（GPU Overlay，60fps 随微调滑块实时跟手）
# =============================================================================
_preview_draw_handle = None
_preview_cache = {
    "enabled": False,
    "obj_name": None,
    "face": None,
    "polys": None,
    "bvh": None,
    "base_contours": None,  # 首次提取时缓存的基准 2D 轮廓与锚点（拖动滑块 <2ms 60fps 跟手！）
    "tweak_key": None,
    "shapes": [],  # list of {"line_pts": [(x,y,z),...], "tri_pts": [(x,y,z),...], "line_col": rgba, "fill_col": rgba}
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
    return _sample_contour_2d({"points": pts_spec}, steps=steps), vs.tolist()


def _project_single_2d_to_face_3d(bvh, face, nx, ny):
    """将单个归一化 2D 点吸附到 3D 人脸表面（用于可手捏角点手柄渲染）。"""
    lp, _ = _project_2d_loop_to_face_3d(bvh, face, [(nx, ny), (nx + 1e-4, ny), (nx, ny + 1e-4)])
    return lp[0] if lp else None


_modal_hud_handle = None
_hud_font_id = None
_modal_state = {
    "active": False,
    "vertex_mode": False,  # False=极简整体直拖模式，True=手捏倒三角角点改形模式（按 Tab 切换）
    "hover_part": None,    # "TRI" / "NOSE" / "MOUTH" / None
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
            face, _uvs, _uv_name, _auto_uv = extract_face_data_safe(obj, polys)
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

        # 在「手捏角点模式」下绘制倒三角 3×2 可抓角点（外上角/内上角/下尖）
        if _modal_state["active"] and _modal_state["vertex_mode"]:
            handles = _preview_cache.get("tri_handles_3d") or []
            if handles:
                gpu.state.depth_test_set("NONE")
                gpu.state.point_size_set(11.0)
                sel_vi = _modal_state["drag_vidx"] if _modal_state["drag_vidx"] >= 0 else _modal_state["hover_vidx"]
                norm_pts = [h["pos3d"] for h in handles if h["vidx"] != sel_vi]
                hi_pts = [h["pos3d"] for h in handles if h["vidx"] == sel_vi]
                if norm_pts:
                    b_p = batch_for_shader(sh_fill, "POINTS", {"pos": norm_pts})
                    sh_fill.bind()
                    sh_fill.uniform_float("color", (0.10, 0.95, 1.0, 1.0))
                    b_p.draw(sh_fill)
                if hi_pts:
                    gpu.state.point_size_set(15.0)
                    b_h = batch_for_shader(sh_fill, "POINTS", {"pos": hi_pts})
                    sh_fill.bind()
                    sh_fill.uniform_float("color", (1.0, 0.92, 0.10, 1.0))
                    b_h.draw(sh_fill)
                gpu.state.point_size_set(1.0)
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

    if _modal_state["vertex_mode"]:
        vnames = ["外上角", "内上角", "下尖角"]
        vi = _modal_state["drag_vidx"] if _modal_state["drag_vidx"] >= 0 else _modal_state["hover_vidx"]
        detail = f"捏形：{vnames[vi]}" if 0 <= vi < 3 else "拖拽青色角点捏形"
        badge = f"● 手捏角点  |  {detail}"
        accent = (0.15, 0.92, 1.0, 0.95)
    else:
        part_map = {"TRI": "眼角倒三角 [青]", "NOSE": "水滴鼻影 [橙]", "MOUTH": "下唇阴影 [粉]"}
        cur_p = _modal_state["drag_part"] or _modal_state["hover_part"]
        detail = part_map.get(cur_p, "拖色块调位 · 滚轮缩放")
        badge = f"● SDF 拖调  |  {detail}"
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


class USDF_OT_interactive_sdf_edit(bpy.types.Operator):
    """纯自研 3D 视口可视化编辑：鼠标左键直接在角色脸上拖动五官阴影、滚轮缩放、按 Tab 切换手捏角点、←→转太阳光实时查看"""
    bl_idname = "usdf.interactive_sdf_edit"
    bl_label = "视口可视化编辑 (直拖/手捏)"
    bl_options = {"REGISTER"}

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
            "tri_dy": float(sc.usdf_tweak_tri_dy),
            "tri_dx": float(sc.usdf_tweak_tri_dx),
            "tri_scale": float(sc.usdf_tweak_tri_scale),
            "tri_v_json": str(sc.usdf_tweak_tri_v_json),
            "nose_dy": float(sc.usdf_tweak_nose_dy),
            "nose_scale": float(sc.usdf_tweak_nose_scale),
            "mouth_dy": float(sc.usdf_tweak_mouth_dy),
            "mouth_scale": float(sc.usdf_tweak_mouth_scale),
        }

    def _restore_tweaks(self, sc, snap):
        sc.usdf_tweak_tri_dy = snap["tri_dy"]
        sc.usdf_tweak_tri_dx = snap["tri_dx"]
        sc.usdf_tweak_tri_scale = snap["tri_scale"]
        sc.usdf_tweak_tri_v_json = snap["tri_v_json"]
        sc.usdf_tweak_nose_dy = snap["nose_dy"]
        sc.usdf_tweak_nose_scale = snap["nose_scale"]
        sc.usdf_tweak_mouth_dy = snap["mouth_dy"]
        sc.usdf_tweak_mouth_scale = snap["mouth_scale"]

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
                mode_str = "手捏角点" if _modal_state["vertex_mode"] else "整体拖调"
                ws.status_text_set(
                    f"[SDF {mode_str}]  左键拖: 移动/捏角  |  悬停滚轮: 缩放  |  Tab: 整体/角点  |  Ctrl+Z: 撤销  |  ←→: 转太阳光  |  P: 512预览  |  R: 重置  |  Enter: 正式烘焙  |  ESC: 退出"
                )
        except Exception:
            pass

    def _finish(self, context, launch_bake=False):
        self._set_status_bar(context, clear=True)
        _disable_preview_overlay()
        _modal_state["drag_part"] = None
        _modal_state["drag_vidx"] = -1
        _modal_state["hover_part"] = None
        _modal_state["hover_vidx"] = -1
        _tag_all_view3d_redraw()
        if launch_bake:
            try:
                bpy.ops.usdf.auto_bake_face_sdf()
            except Exception as e:
                print("[可视化编辑] 启动烘焙异常:", e)
        return {"FINISHED"}

    def invoke(self, context, event):
        global _modal_hud_handle
        if context.area is None or context.area.type != "VIEW_3D":
            self.report({"WARNING"}, "请在 3D 视图侧栏点击「视口拖调」")
            return {"CANCELLED"}
        if not _enable_preview_overlay(context, force_face=True):
            self.report({"WARNING"}, "请先选中包含角色脸部的网格物体")
            return {"CANCELLED"}

        _modal_state["active"] = True
        _modal_state["vertex_mode"] = False
        _modal_state["hover_part"] = None
        _modal_state["hover_vidx"] = -1
        _modal_state["drag_part"] = None
        _modal_state["drag_vidx"] = -1
        _modal_state["status_msg"] = ""
        self._drag_m0 = (0.0, 0.0)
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

        # R：一键重置所有五官位置与手捏角点（支持 Ctrl+Z 撤回！）
        if event.type == "R" and event.value == "PRESS":
            self._push_undo(sc)
            bpy.ops.usdf.reset_bake_tweaks(part="ALL")
            _modal_state["status_msg"] = "已重置为自动预设 (Ctrl+Z可撤回)"
            _tag_all_view3d_redraw()
            return {"RUNNING_MODAL"}

        # P：立刻启动 512px 极速上脸预览（不退出直拖模式！）
        if event.type == "P" and event.value == "PRESS":
            try:
                bpy.ops.usdf.quick_preview_bake_sdf()
                _modal_state["status_msg"] = "512px 预览烘焙中(约5秒)..."
            except Exception as e:
                _modal_state["status_msg"] = f"预览失败:{e}"
            _tag_all_view3d_redraw()
            return {"RUNNING_MODAL"}

        # 左右方向键：实时旋转太阳灯检查真实三渲二阴影！
        if event.type in ("LEFT_ARROW", "RIGHT_ARROW") and event.value in ("PRESS", "REPEAT"):
            from . import _scene_sun
            sun = sc.objects.get(sc.usdf_face_sun) if getattr(sc, "usdf_face_sun", "") else _scene_sun(sc)
            if sun is not None:
                step = math.radians(-6.0 if event.type == "LEFT_ARROW" else 6.0)
                sun.rotation_euler.z += step
                deg = math.degrees(sun.rotation_euler.z) % 360.0
                _modal_state["status_msg"] = f"太阳光角度 {deg:.0f}°"
                context.view_layer.update()
                _tag_all_view3d_redraw()
            return {"RUNNING_MODAL"}

        # 悬停在五官色块上滚动滚轮 -> 直接放大缩小；空白处放行 Blender 视角缩放！
        if event.type in ("WHEELUPMOUSE", "WHEELDOWNMOUSE") and _modal_state["drag_part"] is None:
            part, _vi, _sd = self._hit_test(context, mx, my)
            if part in ("TRI", "NOSE", "MOUTH") and not _modal_state["vertex_mode"]:
                self._push_undo(sc)
                delta = 4.0 if event.type == "WHEELUPMOUSE" else -4.0
                if part == "TRI":
                    sc.usdf_tweak_tri_scale = float(np.clip(sc.usdf_tweak_tri_scale + delta, 60.0, 150.0))
                elif part == "NOSE":
                    sc.usdf_tweak_nose_scale = float(np.clip(sc.usdf_tweak_nose_scale + delta, 60.0, 150.0))
                elif part == "MOUTH":
                    sc.usdf_tweak_mouth_scale = float(np.clip(sc.usdf_tweak_mouth_scale + delta, 60.0, 150.0))
                _modal_state["status_msg"] = ""
                _tag_all_view3d_redraw()
                return {"RUNNING_MODAL"}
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
                    _modal_state["status_msg"] = ""
                    self._drag_m0 = (mx, my)
                    self._drag_init = {
                        "tri_dy": sc.usdf_tweak_tri_dy,
                        "tri_dx": sc.usdf_tweak_tri_dx,
                        "nose_dy": sc.usdf_tweak_nose_dy,
                        "mouth_dy": sc.usdf_tweak_mouth_dy,
                        "v_off": _parse_tri_v_offsets(sc.usdf_tweak_tri_v_json),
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
                        sc_t = max(0.55, sc.usdf_tweak_tri_scale / 100.0)
                        v_off[vi][0] = round(float(np.clip(v_off[vi][0] + (dnx * side_sign) / sc_t, -0.09, 0.09)), 4)
                        v_off[vi][1] = round(float(np.clip(v_off[vi][1] + dny / sc_t, -0.09, 0.09)), 4)
                        sc.usdf_tweak_tri_v_json = json.dumps(v_off)
                    else:
                        dp = _modal_state["drag_part"]
                        if dp == "TRI":
                            sc.usdf_tweak_tri_dy = float(np.clip(self._drag_init["tri_dy"] + dny * 100.0, -8.0, 8.0))
                            sc.usdf_tweak_tri_dx = float(np.clip(self._drag_init["tri_dx"] + dnx * side_sign * 100.0, -6.0, 6.0))
                        elif dp == "NOSE":
                            sc.usdf_tweak_nose_dy = float(np.clip(self._drag_init["nose_dy"] + dny * 100.0, -6.0, 6.0))
                        elif dp == "MOUTH":
                            sc.usdf_tweak_mouth_dy = float(np.clip(self._drag_init["mouth_dy"] + dny * 100.0, -5.0, 5.0))
                _tag_all_view3d_redraw()
                return {"RUNNING_MODAL"}
            else:
                part, vidx, side = self._hit_test(context, mx, my)
                if (part != _modal_state["hover_part"]) or (vidx != _modal_state["hover_vidx"]):
                    _modal_state["hover_part"] = part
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


class USDF_OT_toggle_sdf_preview(bpy.types.Operator):
    """在 3D 视口的角色脸上实时显示 1:1 五官阴影轮廓线（青=倒三角 / 橙=鼻影 / 粉=下唇），拖动滑块 60fps 跟手"""
    bl_idname = "usdf.toggle_sdf_preview"
    bl_label = "3D 视口实时预览轮廓"
    bl_options = {"REGISTER"}

    refresh_only: bpy.props.BoolProperty(default=False)

    def execute(self, context):
        if self.refresh_only:
            if not _enable_preview_overlay(context, force_face=True):
                self.report({"WARNING"}, "未检测到角色面部网格，请先选中包含角色脸部的物体")
                return {"CANCELLED"}
            self.report({"INFO"}, f"已刷新 3D 轮廓预览（目标：{_preview_cache.get('obj_name')}）")
            return {"FINISHED"}

        if _preview_cache.get("enabled"):
            _disable_preview_overlay()
            self.report({"INFO"}, "已关闭 3D 视口轮廓预览")
            return {"FINISHED"}

        if not _enable_preview_overlay(context, force_face=True):
            self.report({"WARNING"}, "开启失败：请先选中包含角色脸部的网格物体")
            return {"CANCELLED"}
        self.report({"INFO"}, "已开启 3D 实时贴脸轮廓预览（青=倒三角，橙=鼻影，粉=下唇），拖动下方数值实时查看！")
        return {"FINISHED"}


class USDF_OT_reset_bake_tweaks(bpy.types.Operator):
    """重置全部或单个分区的五官阴影微调参数为自动默认值"""
    bl_idname = "usdf.reset_bake_tweaks"
    bl_label = "重置微调"
    bl_options = {"REGISTER", "UNDO"}

    part: bpy.props.StringProperty(default="ALL")

    def execute(self, context):
        sc = context.scene
        p = (self.part or "ALL").upper()
        if p in ("ALL", "TRI"):
            sc.usdf_tweak_tri_dy = 0.0
            sc.usdf_tweak_tri_dx = 0.0
            sc.usdf_tweak_tri_scale = 100.0
            sc.usdf_tweak_tri_v_json = ""
        if p in ("ALL", "NOSE"):
            sc.usdf_tweak_nose_dy = 0.0
            sc.usdf_tweak_nose_scale = 100.0
        if p in ("ALL", "MOUTH"):
            sc.usdf_tweak_mouth_dy = 0.0
            sc.usdf_tweak_mouth_scale = 100.0
        if _preview_cache.get("enabled"):
            rebuild_sdf_preview_cache(context, force_face=False)
            _tag_all_view3d_redraw()
        lbl = {"ALL": "全部五官微调", "TRI": "眼角倒三角", "NOSE": "水滴鼻影", "MOUTH": "下唇阴影"}.get(p, "微调")
        self.report({"INFO"}, f"{lbl}已恢复自动默认")
        return {"FINISHED"}


class USDF_OT_view_baked_sdf_image(bpy.types.Operator):
    """在独立图像编辑器窗口中打开并放大查看刚刚烘焙出来的 SDF 贴图"""
    bl_idname = "usdf.view_baked_sdf_image"
    bl_label = "放大查看 SDF 贴图"
    bl_options = {"REGISTER"}

    def execute(self, context):
        info = _get_display_sdf_card(context)
        if not info or not info.get("out_png") or not os.path.exists(info["out_png"]):
            self.report({"WARNING"}, "暂无可查看的 SDF 贴图")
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
            self.report({"INFO"}, f"已加载贴图：{path}")
            return {"FINISHED"}

        # 优先复用已有图像编辑器区域，否则新开一个干净的独立窗口展示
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
                self.report({"WARNING"}, f"无法弹出图像窗口：{e}")
                return {"CANCELLED"}
        self.report({"INFO"}, f"已在图像编辑器打开：{bn}")
        return {"FINISHED"}


class USDF_OT_auto_bind_head_and_sun(bpy.types.Operator):
    """一键自动寻找角色头骨，创建并绑定防歪头 SDF_头部参考 空物体，同时自动查找/创建太阳光并更新全部面部驱动器"""
    bl_idname = "usdf.auto_bind_head_and_sun"
    bl_label = "一键绑定头骨与太阳光"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        try:
            _sun, _head, info = auto_bind_head_and_sun(context, create_sun_if_missing=True)
            self.report({"INFO"}, info)
            return {"FINISHED"}
        except Exception as e:
            self.report({"ERROR"}, f"自动绑定失败：{e}")
            return {"CANCELLED"}


class USDF_OT_open_baked_sdf_folder(bpy.types.Operator):
    """在系统资源管理器中直接打开并高亮定位当前 SDF 贴图文件"""
    bl_idname = "usdf.open_baked_sdf_folder"
    bl_label = "打开所在文件夹"
    bl_options = {"REGISTER"}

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
        self.report({"INFO"}, f"已打开：{target}")
        return {"FINISHED"}


class USDF_OT_quick_preview_bake_sdf(bpy.types.Operator):
    """按当前微调参数极速烘焙 512px 预览贴图并直接上脸查看真实三渲二光影，不污染正式贴图库"""
    bl_idname = "usdf.quick_preview_bake_sdf"
    bl_label = "极速预览烘焙 (512px)"
    bl_options = {"REGISTER"}

    def execute(self, context):
        global _active_job
        if _active_job is not None and _active_job["proc"].poll() is None:
            el = int(time.perf_counter() - _active_job["start_t"])
            self.report({"WARNING"}, f"后台正在烘焙中（已用 {el} 秒），请稍候...")
            return {"CANCELLED"}

        scene = context.scene
        raw_name = getattr(scene, "usdf_bake_name", "").strip()
        fmt = str(getattr(scene, "usdf_bake_format", "DUAL")).upper()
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
            self.report({"ERROR"}, f"预览预检失败：{e}")
            return {"CANCELLED"}

        if bpy.app.background:
            try:
                _run_bake_core(proj, face.projected, uvs, out_png, out_json, output_mode=fmt)
                _apply_baked_sdf_to_scene(out_png, obj.name, mat.name if mat else None, uv_layer_name=uv_name, is_preview=True, polys=polys)
                _update_last_bake_info(out_png, out_png, obj.name, slots_text, len(polys), uv_name, auto_sdf_uv, 512, True, time.perf_counter() - t0, "512px 极速预览（临时文件）")
                self.report({"INFO"}, f"512px 极速预览已上脸：{out_png}")
                return {"FINISHED"}
            except Exception as e:
                self.report({"ERROR"}, f"预览烘焙失败：{e}")
                return {"CANCELLED"}

        proc, job_dir, log_path, prog_path = _spawn_bg_bake_process(proj, face.projected, uvs, out_png, out_json, output_mode=fmt)
        _active_job = {
            "proc": proc,
            "job_dir": job_dir,
            "log_path": log_path,
            "progress_path": prog_path,
            "progress": 0.05,
            "stage": "启动 512px 预览烘焙...",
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
        self.report({"INFO"}, "已启动 512px 极速预览烘焙，完成后自动刷新脸部光影")
        return {"FINISHED"}


class USDF_OT_auto_bake_face_sdf(bpy.types.Operator):
    """自动识别当前角色脸部（零外部依赖），后台无卡顿烘焙 16-bit 通用灰度或双通道专属 SDF"""
    bl_idname = "usdf.auto_bake_face_sdf"
    bl_label = "一键烘焙专属 SDF"
    bl_options = {"REGISTER"}

    def execute(self, context):
        global _active_job
        if _active_job is not None and _active_job["proc"].poll() is None:
            el = int(time.perf_counter() - _active_job["start_t"])
            self.report({"WARNING"}, f"后台正在烘焙中（已用 {el} 秒），请稍候完成...")
            return {"CANCELLED"}

        scene = context.scene
        raw_cat = getattr(scene, "usdf_bake_category", "").strip()
        cat = _sanitize_name(raw_cat) if raw_cat else ""
        res = int(getattr(scene, "usdf_bake_resolution", "2048"))
        fmt = str(getattr(scene, "usdf_bake_format", "DUAL")).upper()
        raw_name = getattr(scene, "usdf_bake_name", "").strip()
        tw = _read_scene_tweaks(scene)
        t0 = time.perf_counter()

        try:
            sdf_root, json_root, _ = _get_roots()
            obj, polys, mat = resolve_target_face_mesh_and_polys(context)
            slots_text = _format_slots_summary(obj, polys)
            stem = _sanitize_name(raw_name) if raw_name else _infer_char_name(obj, mat)
            if not stem.lower().endswith("sdf"):
                stem = f"{stem}专用sdf"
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
            self.report({"ERROR"}, f"预检失败：{e}")
            return {"CANCELLED"}

        # Headless/background CLI mode: run synchronously
        do_check = bool(getattr(scene, "usdf_bake_auto_check", True)) and (not _has_active_tweaks(tw))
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
                            scene.usdf_tweak_tri_dy = round(tw["tri_dy"] * 100.0, 1)
                        except Exception:
                            pass
                        proj, meta = build_sdf_project_auto(face, os.path.splitext(out_png)[0], resolution=res, obj=obj, tweaks=tw)
                        _run_bake_core(proj, face.projected, uvs, out_png, out_json, output_mode=fmt)
                        chk_tag = f" [渲染自检自动校位 Y={dy*100:+.1f}%]"
                        chk_short = f"已自动校位 (Y={dy*100:+.1f}%)"
                    elif chk.get("ok"):
                        chk_short = f"自检通过 (gap={chk['actual_gap']:.3f})"
                _apply_baked_sdf_to_scene(rel_png, obj.name, mat.name if mat else None, uv_layer_name=uv_name, polys=polys)
                _update_last_bake_info(out_png, rel_png, obj.name, slots_text, len(polys), uv_name, auto_sdf_uv, res, False, time.perf_counter() - t0, chk_short)
                tag_uv = " [已自动建居中SDF_UV]" if auto_sdf_uv else ""
                fmt_lbl = "通用灰度" if fmt == "GRAYSCALE" else "双通道"
                self.report({"INFO"}, f"已烘焙并挂载({fmt_lbl})：{rel_png} (脸面数={len(polys)}, 鼻尖Y={meta['ny']}){tag_uv}{chk_tag}")
                return {"FINISHED"}
            except Exception as e:
                self.report({"ERROR"}, f"烘焙失败：{e}")
                return {"CANCELLED"}

        # GUI mode: spawn non-blocking background Blender subprocess so UI stays 100% responsive!
        proc, job_dir, log_path, prog_path = _spawn_bg_bake_process(proj, face.projected, uvs, out_png, out_json, output_mode=fmt)

        _active_job = {
            "proc": proc,
            "job_dir": job_dir,
            "log_path": log_path,
            "progress_path": prog_path,
            "progress": 0.05,
            "stage": "启动后台烘焙...",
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
        fmt_lbl = "通用灰度" if fmt == "GRAYSCALE" else "双通道"
        self.report({"INFO"}, f"已启动后台烘焙「{rel_png}」({fmt_lbl} {res}px)，完成后自动挂载与绑定")
        return {"FINISHED"}


def draw_face_sdf_unified_panel(layout, context):
    """分享级极简三步走 SDF 面板：新手 10 秒看懂（① 绑定头骨与太阳光 → ② 选图/视口拖调/一键烘焙 → ③ 成图缩略图）。"""
    scene = context.scene
    tw = _read_scene_tweaks(scene)
    has_tw = _has_active_tweaks(tw)

    # ===== ① 绑定光影参考（头骨空物体 + 太阳光）=====
    b1 = layout.box()
    r1 = b1.row(align=True)
    r1.scale_y = 1.2
    r1.operator("usdf.auto_bind_head_and_sun", text="① 一键绑定头骨与太阳光", icon="CONSTRAINT_BONE")

    sun_nm = getattr(scene, "usdf_face_sun", "").strip()
    head_nm = getattr(scene, "usdf_face_head", "").strip()
    st_row = b1.row(align=True)
    st_row.scale_y = 0.85
    if sun_nm and head_nm:
        st_row.label(text=f"太阳: {sun_nm}  ·  头部: {head_nm}", icon="CHECKMARK")
    else:
        st_row.label(text="未绑定（点上方一键自动建空物体并绑头骨）", icon="INFO")

    fold_bind = bool(getattr(scene, "usdf_ui_fold_bind", False))
    b1.prop(
        scene, "usdf_ui_fold_bind",
        text="手动指定参考对象与贴图目录",
        icon="TRIA_DOWN" if fold_bind else "TRIA_RIGHT",
        emboss=False,
    )
    if fold_bind:
        sub_b = b1.column(align=True)
        sub_b.prop_search(scene, "usdf_face_sun", scene, "objects", text="太阳灯")
        sub_b.prop_search(scene, "usdf_face_head", scene, "objects", text="头部参考")
        sdf_root, _, _ = _get_roots()
        p_row = sub_b.row(align=True)
        p_row.scale_y = 0.85
        p_row.label(text=f"目录: {sdf_root}", icon="FILE_FOLDER")

    # ===== ② 制作或切换 SDF 贴图 =====
    b2 = layout.box()
    b2.label(text="② 切换已有贴图 / 制作专属 SDF", icon="SHADERFX")

    # 快捷选已有贴图 + 刷新图标
    lib_row = b2.row(align=True)
    lib_row.prop(scene, "usdf_face_sdf_texture", text="")
    lib_row.operator("usdf.update_face_sdf", text="", icon="FILE_REFRESH")

    b2.separator(factor=0.4)
    col_cfg = b2.column(align=True)
    col_cfg.prop(scene, "usdf_bake_name", text="角色名")
    row_fmt = col_cfg.row(align=True)
    row_fmt.prop(scene, "usdf_bake_format", text="")
    row_fmt.prop(scene, "usdf_bake_resolution", text="")
    tip_row = col_cfg.row(align=True)
    tip_row.scale_y = 0.78
    if getattr(scene, "usdf_bake_format", "DUAL") == "DUAL":
        tip_row.label(text="彩色图须搭配本插件节点组使用（单独导出请选通用灰度）", icon="INFO")
    else:
        tip_row.label(text="标准单通道灰度图，可直接给其他着色器/引擎单独使用", icon="CHECKMARK")

    # 醒目并排双主按钮：视口拖调 | 一键烘焙
    if _active_job is not None and _active_job["proc"].poll() is None:
        el = int(time.perf_counter() - _active_job["start_t"])
        pct = float(np.clip(_active_job.get("progress", 0.05), 0.0, 1.0))
        stage = _active_job.get("stage", "后台处理中...")
        tag_p = "[预览]" if _active_job.get("is_preview") else ("[精修]" if _active_job.get("pass_idx", 1) == 2 else "[烘焙]")
        pbox = b2.box()
        pbox.label(text=f"{tag_p} {stage} ({el}s)", icon="TIME")
        if hasattr(pbox, "progress"):
            pbox.progress(factor=pct, type="BAR", text=f"{int(pct * 100)}%")
    else:
        act = b2.row(align=True)
        act.scale_y = 1.3
        is_editing = bool(_modal_state.get("active", False))
        act.operator(
            "usdf.interactive_sdf_edit",
            text="拖调中 (ESC退)" if is_editing else "视口拖调",
            icon="GREASEPENCIL" if is_editing else "TRANSFORM_ORIGINS",
            depress=is_editing,
        )
        act.operator(
            "usdf.auto_bake_face_sdf",
            text="按微调烘焙" if has_tw else "一键烘焙",
            icon="RENDER_STILL",
        )

    # 实时面部着色挂载与暗面偏色快捷区
    b2.separator(factor=0.35)
    sh_row = b2.row(align=True)
    sh_row.prop(scene, "usdf_auto_apply_shader", text="烘焙后自动接入着色")
    sh_row.prop(scene, "usdf_shadow_tint", text="")
    sh_btn = b2.row(align=True)
    sh_btn.operator("usdf.apply_sdf_to_face", text="一键接入当前模型脸部着色", icon="MATERIAL")

    # 折叠：高级设置与精确微调（默认收起，保持界面清爽）
    fold_adv = bool(getattr(scene, "usdf_ui_fold_adv", False))
    adv_h = b2.row(align=True)
    adv_h.prop(
        scene, "usdf_ui_fold_adv",
        text="高级设置与精确微调" + (" (已微调)" if has_tw else ""),
        icon="TRIA_DOWN" if fold_adv else "TRIA_RIGHT",
        emboss=False,
    )
    if has_tw:
        op_all = adv_h.operator("usdf.reset_bake_tweaks", text="", icon="LOOP_BACK")
        op_all.part = "ALL"

    if fold_adv:
        abox = b2.box()
        abox.prop(scene, "usdf_bake_category", text="分类子目录")
        chk_row = abox.row(align=True)
        chk_row.enabled = not has_tw
        chk_row.prop(
            scene, "usdf_bake_auto_check",
            text="烘焙后渲染自检校位（防顶眼角）" if not has_tw else "渲染自检已暂停（以手动微调为准）",
        )

        # 精确数值微调（精简排布）
        v_off = _parse_tri_v_offsets(tw.get("tri_v_offsets"))
        has_ve = any(abs(p[0]) > 1e-4 or abs(p[1]) > 1e-4 for p in v_off)
        c_tri = abox.column(align=True)
        c_tri.label(text="眼角倒三角 [青]" + (" · 含手捏角点" if has_ve else ""), icon="OUTLINER_OB_LIGHT")
        r_t1 = c_tri.row(align=True)
        r_t1.prop(scene, "usdf_tweak_tri_dy", text="上下", slider=False)
        r_t1.prop(scene, "usdf_tweak_tri_dx", text="内外", slider=False)
        c_tri.prop(scene, "usdf_tweak_tri_scale", text="大小", slider=False)

        c_nm = abox.column(align=True)
        c_nm.label(text="水滴鼻影 [橙] / 下唇阴影 [粉]", icon="MOD_SMOOTH")
        r_n = c_nm.row(align=True)
        r_n.prop(scene, "usdf_tweak_nose_dy", text="鼻上下", slider=False)
        r_n.prop(scene, "usdf_tweak_nose_scale", text="鼻大小", slider=False)
        r_m = c_nm.row(align=True)
        r_m.prop(scene, "usdf_tweak_mouth_dy", text="唇上下", slider=False)
        r_m.prop(scene, "usdf_tweak_mouth_scale", text="唇宽窄", slider=False)

        act_adv = abox.row(align=True)
        act_adv.operator("usdf.quick_preview_bake_sdf", text="512px 极速预览", icon="PLAY")
        op_ra = act_adv.operator("usdf.reset_bake_tweaks", text="重置", icon="LOOP_BACK")
        op_ra.part = "ALL"

    # ===== ③ 当前 SDF 成图缩略图卡片 =====
    card = _get_display_sdf_card(context)
    if card is not None and os.path.exists(card.get("out_png", "")):
        b3 = layout.box()
        if card.get("is_scene_current"):
            ttl = "③ 当前 SDF 贴图"
        elif card["is_preview"]:
            ttl = "③ 512px 预览成图"
        else:
            ttl = f"③ 最新成图 ({card['res']}px · {card['dt']:.0f}s)"
        b3.label(text=ttl, icon="IMAGE_DATA")
        if card.get("icon_id", 0) > 0:
            thumb_row = b3.row()
            thumb_row.alignment = "CENTER"
            thumb_row.template_icon(icon_value=card["icon_id"], scale=6.0)
        dcol = b3.column(align=True)
        dcol.scale_y = 0.82
        disp_name = os.path.basename(card["out_png"]) if card["is_preview"] else card["rel_png"]
        dcol.label(text=disp_name)
        if card.get("check_text"):
            dcol.label(text=card["check_text"])
        brow = b3.row(align=True)
        brow.operator("usdf.view_baked_sdf_image", text="放大看图", icon="ZOOM_IN")
        brow.operator("usdf.open_baked_sdf_folder", text="定位文件", icon="FILE_FOLDER")


# 兼容旧入口别名
draw_auto_bake_subbox = draw_face_sdf_unified_panel


classes = (
    USDF_OT_auto_bind_head_and_sun,
    USDF_OT_interactive_sdf_edit,
    USDF_OT_toggle_sdf_preview,
    USDF_OT_reset_bake_tweaks,
    USDF_OT_view_baked_sdf_image,
    USDF_OT_open_baked_sdf_folder,
    USDF_OT_quick_preview_bake_sdf,
    USDF_OT_auto_bake_face_sdf,
)


def register_bake_props():
    if _on_load_pre_clear_preview not in bpy.app.handlers.load_pre:
        bpy.app.handlers.load_pre.append(_on_load_pre_clear_preview)

    bpy.types.Scene.usdf_bake_name = bpy.props.StringProperty(
        name="角色名称",
        default="",
        description="留空将自动从当前选中模型名提取（自动补全 专用sdf 后缀）",
    )
    bpy.types.Scene.usdf_bake_format = bpy.props.EnumProperty(
        name="SDF 格式",
        items=BAKE_FORMAT_ITEMS,
        default="DUAL",
        description="双通道彩色免改原UV通吃大合图，但不可直接单独塞进普通着色器，须搭配本插件节点组使用；若要脱离本插件单独给其他着色器/引擎用，请选择通用灰度",
    )
    bpy.types.Scene.usdf_bake_category = bpy.props.StringProperty(
        name="分类子目录",
        default="",
        description="可选：自定义保存子文件夹名称（留空则直接保存在贴图根目录；填写后自动创建对应子目录归档）",
    )
    bpy.types.Scene.usdf_bake_resolution = bpy.props.EnumProperty(
        name="分辨率",
        items=BAKE_RES_ITEMS,
        default="2048",
    )
    bpy.types.Scene.usdf_bake_auto_check = bpy.props.BoolProperty(
        name="烘焙后渲染自检校位",
        default=True,
        description="首遍烘焙后静默渲染 256px 正脸自检图（耗时约 0.5~1s），若检测到倒三角顶进下睫毛/眼角或掉太低则自动回填微调并精修重烘",
    )
    bpy.types.Scene.usdf_ui_fold_bind = bpy.props.BoolProperty(
        name="展开手动指定参考",
        default=False,
    )
    bpy.types.Scene.usdf_ui_fold_adv = bpy.props.BoolProperty(
        name="展开高级设置与微调",
        default=False,
    )
    bpy.types.Scene.usdf_bake_show_tweak = bpy.props.BoolProperty(
        name="展开五官阴影微调",
        default=False,
        description="保留兼容属性",
    )
    bpy.types.Scene.usdf_tweak_tri_dy = bpy.props.FloatProperty(
        name="倒三角上下偏移",
        default=0.0, min=-8.0, max=8.0, step=10, precision=1, subtype="PERCENTAGE",
        update=_on_tweak_prop_updated,
        description="单位：% 脸高。正值向上移（靠近眼睛），负值向下移（远离眼睛）",
    )
    bpy.types.Scene.usdf_tweak_tri_dx = bpy.props.FloatProperty(
        name="倒三角内外偏移",
        default=0.0, min=-6.0, max=6.0, step=10, precision=1, subtype="PERCENTAGE",
        update=_on_tweak_prop_updated,
        description="单位：% 脸宽。正值向鼻梁中心靠拢，负值向外眼角方向移动（左右自动对称）",
    )
    bpy.types.Scene.usdf_tweak_tri_scale = bpy.props.FloatProperty(
        name="倒三角大小缩放",
        default=100.0, min=60.0, max=150.0, step=100, precision=0, subtype="PERCENTAGE",
        update=_on_tweak_prop_updated,
        description="以倒三角重心等比缩放（100% 为自动默认）",
    )
    bpy.types.Scene.usdf_tweak_tri_v_json = bpy.props.StringProperty(
        name="倒三角自定义手捏角点偏移",
        default="",
        update=_on_tweak_prop_updated,
        description="保存视口手捏倒三角 3 个角点（外上/内上/下尖）的自由偏移 JSON",
    )
    bpy.types.Scene.usdf_tweak_nose_dy = bpy.props.FloatProperty(
        name="鼻子阴影上下偏移",
        default=0.0, min=-6.0, max=6.0, step=10, precision=1, subtype="PERCENTAGE",
        update=_on_tweak_prop_updated,
        description="单位：% 脸高。正值向上移，负值向下移",
    )
    bpy.types.Scene.usdf_tweak_nose_scale = bpy.props.FloatProperty(
        name="鼻子阴影大小缩放",
        default=100.0, min=60.0, max=150.0, step=100, precision=0, subtype="PERCENTAGE",
        update=_on_tweak_prop_updated,
        description="调整水滴鼻影的整体大小（100% 为自动默认）",
    )
    bpy.types.Scene.usdf_tweak_mouth_dy = bpy.props.FloatProperty(
        name="嘴巴阴影上下偏移",
        default=0.0, min=-5.0, max=5.0, step=10, precision=1, subtype="PERCENTAGE",
        update=_on_tweak_prop_updated,
        description="单位：% 脸高。正值向上移（靠近下唇），负值向下移（靠近下巴）",
    )
    bpy.types.Scene.usdf_tweak_mouth_scale = bpy.props.FloatProperty(
        name="嘴巴阴影宽窄缩放",
        default=100.0, min=60.0, max=150.0, step=100, precision=0, subtype="PERCENTAGE",
        update=_on_tweak_prop_updated,
        description="调整下唇月牙阴影的水平宽窄（100% 为自动默认）",
    )


def unregister_bake_props():
    _disable_preview_overlay()
    _clear_sdf_thumb_pcoll()
    if _on_load_pre_clear_preview in bpy.app.handlers.load_pre:
        bpy.app.handlers.load_pre.remove(_on_load_pre_clear_preview)
    for attr in (
        "usdf_bake_name", "usdf_bake_format", "usdf_bake_category", "usdf_bake_resolution",
        "usdf_bake_auto_check", "usdf_ui_fold_bind", "usdf_ui_fold_adv",
        "usdf_bake_show_tweak", "usdf_tweak_tri_dy", "usdf_tweak_tri_dx",
        "usdf_tweak_tri_scale", "usdf_tweak_tri_v_json", "usdf_tweak_nose_dy", "usdf_tweak_nose_scale",
        "usdf_tweak_mouth_dy", "usdf_tweak_mouth_scale",
    ):
        if hasattr(bpy.types.Scene, attr):
            delattr(bpy.types.Scene, attr)


# === Background worker entrypoint ===
if __name__ == "__main__" and "--run-bg-job" in sys.argv:
    jpath = sys.argv[sys.argv.index("--run-bg-job") + 1]
    with open(jpath, "r", encoding="utf-8") as f:
        jd = json.load(f)
    data = np.load(jd["npz"])
    _run_bake_core(
        jd["proj"], data["projected"], data["uvs"],
        jd["out_png"], jd["out_json"],
        progress_path=jd.get("progress_path"),
        output_mode=jd.get("output_mode", "DUAL"),
    )
    print("BG_BAKE_OK:", jd["out_png"], flush=True)
