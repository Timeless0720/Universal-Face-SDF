# -*- coding: utf-8 -*-
"""
通用面部 SDF 工具箱 (Universal Face SDF) - 独立纯 SDF 发布版
100% 纯 Python + 内置 NumPy，零外部插件与资产依赖。
支持：
  1. 一键自动绑定头骨空物体（防歪头 CHILD_OF 约束）与太阳光；
  2. 智能识别任意二次元模型脸部（兼容脸身合一、大合图 Atlas、拆脸下巴、偏心/重叠 UV）；
  3. 3D 视口可视化拖拽与手捏眼角倒三角、水滴鼻影、下唇阴影；
  4. 后台异步 16-bit 无损烘焙（支持双通道彩色 & 通用单通道灰度两种格式）；
  5. 一键挂载通用三渲二面部 SDF 着色器（或插入纯遮罩节点组接入自定义材质）。
"""

bl_info = {
    "name": "通用面部 SDF 工具箱 (Universal Face SDF)",
    "author": "Universal Face SDF Contributors",
    "version": (1, 0, 0),
    "blender": (4, 0, 0),
    "location": "3D 视图 > N 面板 > 面部 SDF",
    "description": "零依赖一键自动生成、视口拖拽微调并挂载二次元角色 16-bit 面部 SDF 阴影（支持通用灰度与双通道格式）",
    "category": "3D View",
}

import os
import sys
import math
import importlib
import bpy
import numpy as np

if "bpy" in locals():
    for _mod_name in ("sdf_engine", "auto_sdf_baker"):
        _full = f"{__name__}.{_mod_name}"
        if _full in sys.modules:
            importlib.reload(sys.modules[_full])

from . import sdf_engine
from . import auto_sdf_baker
from .auto_sdf_baker import (
    draw_face_sdf_unified_panel,
    register_bake_props,
    unregister_bake_props,
    classes as AUTO_BAKE_CLASSES,
)

FACE_SDF_NAME = "三渲二面部"
_sdf_cache = {}


# =============================================================================
# 插件偏好设置与跨电脑安全保存目录
# =============================================================================
class USDF_AddonPreferences(bpy.types.AddonPreferences):
    bl_idname = __package__ or __name__

    sdf_dir: bpy.props.StringProperty(
        name="SDF 贴图保存目录",
        description="留空时自动选择：优先当前 .blend 同级 SDF面部贴图 目录，未保存工程时使用 文档/Face_SDF_Textures",
        subtype="DIR_PATH",
        default="",
    )

    def draw(self, context):
        layout = self.layout
        layout.prop(self, "sdf_dir")
        row = layout.row()
        row.enabled = False
        row.label(text=f"当前生效目录: {get_sdf_dir()}", icon="FILE_FOLDER")


def get_sdf_dir():
    """跨电脑安全解析 SDF 保存目录（不写死任何盘符）。"""
    try:
        addon_key = __package__ or __name__
        prefs_all = getattr(bpy.context, "preferences", None)
        if prefs_all is not None:
            ad = prefs_all.addons.get(addon_key)
            if ad is not None and getattr(ad.preferences, "sdf_dir", "").strip():
                custom = os.path.normpath(bpy.path.abspath(ad.preferences.sdf_dir.strip()))
                if custom:
                    return custom
    except Exception:
        pass
    blend_fp = getattr(bpy.data, "filepath", "")
    if blend_fp:
        return os.path.join(os.path.dirname(os.path.abspath(blend_fp)), "SDF面部贴图")
    return os.path.join(os.path.expanduser("~"), "Documents", "Face_SDF_Textures")


def _iter_sdf_files():
    exts = (".png", ".jpg", ".jpeg", ".tga", ".bmp", ".dds", ".webp")
    root = get_sdf_dir()
    if not os.path.exists(root):
        return []
    rel_files = []
    # 1. 根目录直接存放的 SDF 贴图优先显示
    for fn in sorted(os.listdir(root)):
        fp = os.path.join(root, fn)
        if os.path.isfile(fp) and fn.lower().endswith(exts):
            rel_files.append(fn)
    # 2. 递归扫描用户自建的所有子分类目录（忽略内部 JSON 工程目录与隐藏目录）
    for entry in sorted(os.listdir(root)):
        ep = os.path.join(root, entry)
        if os.path.isdir(ep):
            if entry == "工程文件_JSON" or entry.startswith("."):
                continue
            for root_d, _, fns in os.walk(ep):
                for fn in sorted(fns):
                    if fn.lower().endswith(exts):
                        rel = os.path.relpath(os.path.join(root_d, fn), root).replace("\\", "/")
                        rel_files.append(rel)
    return rel_files


def get_sdf_texture_items(self, context):
    items = []
    _sdf_cache.clear()
    root = get_sdf_dir()
    files = _iter_sdf_files()
    for idx, f in enumerate(files):
        identifier = f"sdf_{idx}"
        _sdf_cache[identifier] = f
        items.append((identifier, f, os.path.join(root, f.replace("/", os.sep))))
    if not items:
        items.append(("NONE", "暂无 SDF 贴图 (直接点下方一键烘焙)", ""))
    return items


def resolve_sdf_filename(identifier):
    if identifier in _sdf_cache:
        return _sdf_cache[identifier]
    files = _iter_sdf_files()
    if identifier.startswith("sdf_"):
        try:
            idx = int(identifier.split("_")[1])
            if 0 <= idx < len(files):
                return files[idx]
        except Exception:
            pass
    norm_id = identifier.replace("\\", "/")
    for f in files:
        if f == norm_id or os.path.basename(f) == norm_id or os.path.splitext(os.path.basename(f))[0] == norm_id:
            return f
    return files[0] if files else ""


def load_sdf_texture(filename):
    if not filename:
        return None
    clean_fn = filename.replace("/", os.sep)
    full_path = os.path.join(get_sdf_dir(), clean_fn) if not os.path.isabs(clean_fn) else clean_fn
    if not os.path.exists(full_path):
        return None
    base_name = os.path.basename(full_path)
    img = bpy.data.images.get(base_name)
    if img is not None:
        if not img.has_data or img.size[0] == 0:
            try:
                bpy.data.images.remove(img)
            except Exception:
                pass
            img = None
    if img is None:
        try:
            img = bpy.data.images.load(full_path, check_existing=False)
            img.name = base_name
        except Exception as e:
            print("[Universal Face SDF] 加载 SDF 贴图失败:", e)
            return None
    try:
        img.colorspace_settings.name = "Non-Color"
    except Exception:
        pass
    try:
        img.alpha_mode = "CHANNEL_PACKED"
    except Exception:
        pass
    try:
        if not img.packed_file:
            img.pack()
    except Exception:
        pass
    return img


def _scene_sun(scene):
    if scene is None:
        return None
    for o in scene.objects:
        if o.type == "LIGHT" and o.data and o.data.type == "SUN":
            if "sdf" in o.name.lower() or "太阳" in o.name:
                return o
    for o in scene.objects:
        if o.type == "LIGHT" and o.data and o.data.type == "SUN":
            return o
    return None


# =============================================================================
# 纯代码 SDF 节点组构建（零外部 .blend 依赖）
# =============================================================================
def detect_sdf_is_single_channel(img):
    """抽样检测 SDF 贴图是单通道通用灰度还是双通道 RGB 彩色。"""
    if img is None:
        return False
    try:
        w, h = img.size[0], img.size[1]
        if w <= 0 or h <= 0:
            return False
        arr = np.empty(w * h * 4, dtype=np.float32)
        img.pixels.foreach_get(arr)
        arr = arr.reshape((h, w, 4))
        step = max(1, min(w, h) // 128)
        sub = arr[::step, ::step, :3]
        r, g, b = sub[:, :, 0], sub[:, :, 1], sub[:, :, 2]
        valid = b > 0.5
        if not np.any(valid):
            return True
        diff = r[valid] - g[valid]
        has_red = int((diff > 0.12).sum()) >= 5
        has_green = int((diff < -0.12).sum()) >= 5
        return not (has_red and has_green)
    except Exception:
        return False


def ensure_sdf_uv_mirror_group():
    name = "SDF_UV镜像"
    mg = bpy.data.node_groups.get(name)
    if mg is not None and mg.nodes.get("镜像开关") is not None and mg.nodes.get("合并UV") is not None:
        return mg
    if mg is None:
        mg = bpy.data.node_groups.new(name=name, type="ShaderNodeTree")
    else:
        mg.nodes.clear()
        for item in list(mg.interface.items_tree):
            mg.interface.remove(item)

    mg.interface.new_socket(name="UV", in_out="INPUT", socket_type="NodeSocketVector")
    s_dir = mg.interface.new_socket(name="光方向X", in_out="INPUT", socket_type="NodeSocketFloat")
    s_dir.default_value = 0.0
    s_dir.min_value = -1.0
    s_dir.max_value = 1.0
    s_single = mg.interface.new_socket(name="单通道镜像", in_out="INPUT", socket_type="NodeSocketFloat")
    s_single.default_value = 0.0
    s_single.min_value = 0.0
    s_single.max_value = 1.0
    mg.interface.new_socket(name="UV", in_out="OUTPUT", socket_type="NodeSocketVector")

    nodes, links = mg.nodes, mg.links

    def mk(bl_type, nname, label, loc):
        n = nodes.new(bl_type)
        n.name = nname
        n.label = label
        n.location = loc
        return n

    n_in = mk("NodeGroupInput", "组输入", "组输入", (-680, 0))
    n_out = mk("NodeGroupOutput", "组输出", "组输出", (520, 0))
    sep = mk("ShaderNodeSeparateXYZ", "拆分UV", "拆分UV", (-440, 120))
    inv_u = mk("ShaderNodeMath", "镜像U", "1 - U", (-200, 180))
    inv_u.operation = "SUBTRACT"
    inv_u.inputs[0].default_value = 1.0

    is_left = mk("ShaderNodeMath", "左侧光判断", "光方向X <= 0", (-440, -100))
    is_left.operation = "LESS_THAN"
    is_left.inputs[1].default_value = 0.000001

    is_single = mk("ShaderNodeMath", "启用单通道", "单通道 > 0.5", (-440, -260))
    is_single.operation = "GREATER_THAN"
    is_single.inputs[1].default_value = 0.5

    sw = mk("ShaderNodeMath", "镜像开关", "单通道且左侧光", (-200, -140))
    sw.operation = "MULTIPLY"

    mix_u = mk("ShaderNodeMix", "选择U", "选择原U/镜像U", (60, 120))
    mix_u.data_type = "FLOAT"
    mix_u.clamp_factor = True

    comb = mk("ShaderNodeCombineXYZ", "合并UV", "合并UV", (280, 60))

    links.new(n_in.outputs["UV"], sep.inputs["Vector"])
    links.new(sep.outputs["X"], inv_u.inputs[1])
    links.new(n_in.outputs["光方向X"], is_left.inputs[0])
    links.new(n_in.outputs["单通道镜像"], is_single.inputs[0])
    links.new(is_left.outputs[0], sw.inputs[0])
    links.new(is_single.outputs[0], sw.inputs[1])
    links.new(sw.outputs[0], mix_u.inputs[0])
    links.new(sep.outputs["X"], mix_u.inputs[2])
    links.new(inv_u.outputs[0], mix_u.inputs[3])
    links.new(mix_u.outputs[0], comb.inputs["X"])
    links.new(sep.outputs["Y"], comb.inputs["Y"])
    links.new(sep.outputs["Z"], comb.inputs["Z"])
    links.new(comb.outputs["Vector"], n_out.inputs["UV"])
    return mg


def ensure_sdf_decoder_group():
    name = "SDF_双通道解码"
    dg = bpy.data.node_groups.get(name)
    if (
        dg is not None
        and dg.nodes.get("选择阈值T") is not None
        and dg.nodes.get("覆盖率混合") is not None
        and dg.nodes.get("单通道强制读R") is not None
        and any(s.name == "单通道模式" for s in dg.interface.items_tree if s.in_out == "INPUT")
    ):
        return dg

    if dg is None:
        dg = bpy.data.node_groups.new(name=name, type="ShaderNodeTree")
        s_col = dg.interface.new_socket(name="SDF颜色", in_out="INPUT", socket_type="NodeSocketColor")
        s_col.default_value = (1.0, 1.0, 1.0, 1.0)
        s_prog = dg.interface.new_socket(name="光照进度", in_out="INPUT", socket_type="NodeSocketFloat")
        s_prog.default_value = 0.0
        s_prog.min_value = 0.0
        s_prog.max_value = 1.0
        s_dir = dg.interface.new_socket(name="光方向X", in_out="INPUT", socket_type="NodeSocketFloat")
        s_dir.default_value = 0.0
        s_dir.min_value = -1.0
        s_dir.max_value = 1.0
        s_soft = dg.interface.new_socket(name="柔边宽度", in_out="INPUT", socket_type="NodeSocketFloat")
        s_soft.default_value = 0.035
        s_soft.min_value = 0.001
        s_soft.max_value = 0.25
        s_off = dg.interface.new_socket(name="阴影偏移", in_out="INPUT", socket_type="NodeSocketFloat")
        s_off.default_value = 0.004
        s_off.min_value = -0.25
        s_off.max_value = 0.25
        s_single = dg.interface.new_socket(name="单通道模式", in_out="INPUT", socket_type="NodeSocketFloat")
        s_single.default_value = 0.0
        s_single.min_value = 0.0
        s_single.max_value = 1.0
        dg.interface.new_socket(name="亮部遮罩", in_out="OUTPUT", socket_type="NodeSocketFloat")
    else:
        existing_in = {s.name for s in dg.interface.items_tree if s.in_out == "INPUT"}
        if "单通道模式" not in existing_in:
            s_single = dg.interface.new_socket(name="单通道模式", in_out="INPUT", socket_type="NodeSocketFloat")
            s_single.default_value = 0.0
            s_single.min_value = 0.0
            s_single.max_value = 1.0
        dg.nodes.clear()

    nodes, links = dg.nodes, dg.links

    def mk(bl_type, nname, label, loc):
        n = nodes.new(bl_type)
        n.name = nname
        n.label = label
        n.location = loc
        return n

    n_in = mk("NodeGroupInput", "组输入", "组输入", (-980, 0))
    n_out = mk("NodeGroupOutput", "组输出", "组输出", (1040, 0))
    sep = mk("ShaderNodeSeparateColor", "分离RGB", "分离SDF通道(R/G/B)", (-720, 140))

    gt_dir = mk("ShaderNodeMath", "右侧光开关", "右侧光开关(1=R,0=G)", (-720, -100))
    gt_dir.operation = "GREATER_THAN"
    gt_dir.inputs[1].default_value = 0.0

    force_r = mk("ShaderNodeMath", "单通道强制读R", "单通道强制读R", (-520, -100))
    force_r.operation = "MAXIMUM"

    sel_t = mk("ShaderNodeMix", "选择阈值T", "选择G/R阈值T", (-320, 80))
    sel_t.data_type = "FLOAT"
    sel_t.clamp_factor = True

    sub_t = mk("ShaderNodeMath", "差值", "T - 光照进度", (-100, 80))
    sub_t.operation = "SUBTRACT"

    half_w = mk("ShaderNodeMath", "半宽", "柔边宽度/2", (-720, -320))
    half_w.operation = "MULTIPLY"
    half_w.inputs[1].default_value = 0.5
    f_min = mk("ShaderNodeMath", "柔边下界", "偏移 - 半宽", (-440, -260))
    f_min.operation = "SUBTRACT"
    f_max = mk("ShaderNodeMath", "柔边上界", "偏移 + 半宽", (-440, -420))
    f_max.operation = "ADD"

    mr = mk("ShaderNodeMapRange", "柔边过渡", "柔边过渡", (100, 80))
    mr.clamp = True
    mr.inputs["To Min"].default_value = 0.0
    mr.inputs["To Max"].default_value = 1.0

    gt_dark = mk("ShaderNodeMath", "恒暗保护", "T>0.0005", (100, -240))
    gt_dark.operation = "GREATER_THAN"
    gt_dark.inputs[1].default_value = 0.0005
    mul_dark = mk("ShaderNodeMath", "乘非零保护", "乘非零保护", (320, 80))
    mul_dark.operation = "MULTIPLY"

    gt_lit = mk("ShaderNodeMath", "恒亮保护", "T>0.9995", (320, -180))
    gt_lit.operation = "GREATER_THAN"
    gt_lit.inputs[1].default_value = 0.9995
    max_lit = mk("ShaderNodeMath", "最终亮部遮罩", "最终亮部遮罩", (520, 80))
    max_lit.operation = "MAXIMUM"

    cov_fac = mk("ShaderNodeMath", "单通道跳过B遮罩", "单通道跳过B遮罩", (520, 260))
    cov_fac.operation = "MAXIMUM"

    cov_mix = mk("ShaderNodeMix", "覆盖率混合", "B通道覆盖率", (780, 80))
    cov_mix.data_type = "FLOAT"
    cov_mix.clamp_factor = True
    cov_mix.inputs[2].default_value = 1.0

    links.new(n_in.outputs["SDF颜色"], sep.inputs["Color"])
    links.new(n_in.outputs["光方向X"], gt_dir.inputs[0])
    links.new(gt_dir.outputs[0], force_r.inputs[0])
    links.new(n_in.outputs["单通道模式"], force_r.inputs[1])
    links.new(force_r.outputs[0], sel_t.inputs[0])
    links.new(sep.outputs["Green"], sel_t.inputs[2])
    links.new(sep.outputs["Red"], sel_t.inputs[3])

    links.new(sel_t.outputs[0], sub_t.inputs[0])
    links.new(n_in.outputs["光照进度"], sub_t.inputs[1])
    links.new(n_in.outputs["柔边宽度"], half_w.inputs[0])
    links.new(n_in.outputs["阴影偏移"], f_min.inputs[0])
    links.new(half_w.outputs[0], f_min.inputs[1])
    links.new(n_in.outputs["阴影偏移"], f_max.inputs[0])
    links.new(half_w.outputs[0], f_max.inputs[1])
    links.new(sub_t.outputs[0], mr.inputs["Value"])
    links.new(f_min.outputs[0], mr.inputs["From Min"])
    links.new(f_max.outputs[0], mr.inputs["From Max"])

    links.new(sel_t.outputs[0], gt_dark.inputs[0])
    links.new(mr.outputs["Result"], mul_dark.inputs[0])
    links.new(gt_dark.outputs[0], mul_dark.inputs[1])
    links.new(sel_t.outputs[0], gt_lit.inputs[0])
    links.new(mul_dark.outputs[0], max_lit.inputs[0])
    links.new(gt_lit.outputs[0], max_lit.inputs[1])

    links.new(sep.outputs["Blue"], cov_fac.inputs[0])
    links.new(n_in.outputs["单通道模式"], cov_fac.inputs[1])
    links.new(cov_fac.outputs[0], cov_mix.inputs[0])
    links.new(max_lit.outputs[0], cov_mix.inputs[3])
    links.new(cov_mix.outputs[0], n_out.inputs["亮部遮罩"])
    return dg


def _setup_sun_head_driver(drv, expr, sun_obj, head_obj):
    drv.type = "SCRIPTED"
    drv.expression = expr
    for v in list(drv.variables):
        drv.variables.remove(v)
    for var_name, rot_channel in [("rx", 0), ("ry", 1), ("rz", 2)]:
        var = drv.variables.new()
        var.name = var_name
        var.type = "TRANSFORMS"
        targ = var.targets[0]
        targ.id = sun_obj
        targ.transform_type = ["ROT_X", "ROT_Y", "ROT_Z"][rot_channel]
        targ.transform_space = "WORLD_SPACE"
    var_hz = drv.variables.new()
    var_hz.name = "hz"
    var_hz.type = "TRANSFORMS"
    targ = var_hz.targets[0]
    targ.id = head_obj
    targ.transform_type = "ROT_Z"
    targ.transform_space = "WORLD_SPACE"


def bind_face_sdf_drivers(ng, sun_obj, head_obj):
    if not sun_obj or not head_obj:
        return
    inner = "atan2(cos(rx)*sin(ry)*cos(rz)+sin(rx)*sin(rz),sin(rx)*cos(rz)-cos(rx)*sin(ry)*sin(rz))-hz"
    for pname in ("值", "SDF_光照进度"):
        val_node = ng.nodes.get(pname)
        if val_node:
            try:
                val_node.outputs[0].driver_remove("default_value")
            except Exception:
                pass
            drv_val = val_node.outputs[0].driver_add("default_value").driver
            _setup_sun_head_driver(drv_val, f"acos(cos({inner}))/pi", sun_obj, head_obj)

    dir_node = ng.nodes.get("SDF_光方向X")
    if dir_node:
        try:
            dir_node.outputs[0].driver_remove("default_value")
        except Exception:
            pass
        drv_dir = dir_node.outputs[0].driver_add("default_value").driver
        _setup_sun_head_driver(drv_dir, f"sin({inner})", sun_obj, head_obj)


def build_face_sdf_group(ng, image=None, sun_obj=None, head_obj=None):
    """构建通用独立的 三渲二面部 SDF 节点组：
    - 输出 Result（可直接接入自发光/材质输出的三渲二面部颜色）
    - 输出 亮部遮罩（0~1 Float，可直接接入任意自定义三渲二着色器！）
    """
    ng.nodes.clear()
    ng.interface.clear()

    out_res = ng.interface.new_socket("Result", in_out="OUTPUT", socket_type="NodeSocketColor")
    out_res.default_value = (1.0, 1.0, 1.0, 1.0)
    out_mask = ng.interface.new_socket("亮部遮罩", in_out="OUTPUT", socket_type="NodeSocketFloat")
    out_mask.default_value = 1.0

    in_color = ng.interface.new_socket("底色", in_out="INPUT", socket_type="NodeSocketColor")
    in_color.default_value = (1.0, 0.92, 0.88, 1.0)
    in_shadow = ng.interface.new_socket("暗面色调", in_out="INPUT", socket_type="NodeSocketColor")
    in_shadow.default_value = (0.76, 0.65, 0.68, 1.0)
    in_strength = ng.interface.new_socket("阴影强度", in_out="INPUT", socket_type="NodeSocketFloat")
    in_strength.default_value = 1.0
    in_strength.min_value = 0.0
    in_strength.max_value = 1.0
    in_soft = ng.interface.new_socket("柔边宽度", in_out="INPUT", socket_type="NodeSocketFloat")
    in_soft.default_value = 0.035
    in_soft.min_value = 0.001
    in_soft.max_value = 0.25
    in_off = ng.interface.new_socket("阴影偏移", in_out="INPUT", socket_type="NodeSocketFloat")
    in_off.default_value = 0.004
    in_off.min_value = -0.25
    in_off.max_value = 0.25

    nodes, links = ng.nodes, ng.links

    def mk(bl_type, nname, label, loc):
        n = nodes.new(bl_type)
        n.name = nname
        n.label = label
        n.location = loc
        return n

    group_in = mk("NodeGroupInput", "组输入", "组输入", (-1000, 180))
    group_out = mk("NodeGroupOutput", "组输出", "组输出", (680, 140))

    uv_node = mk("ShaderNodeUVMap", "UV 贴图", "SDF UV 层", (-1180, -180))
    uv_node.uv_map = "UVMap"

    mg = ensure_sdf_uv_mirror_group()
    uv_mir = mk("ShaderNodeGroup", "SDF_UV镜像", "SDF_UV镜像(单通道自动)", (-940, -180))
    uv_mir.node_tree = mg
    uv_mir.width = 180

    is_single = detect_sdf_is_single_channel(image) if image else False
    uv_mir.inputs["单通道镜像"].default_value = 1.0 if is_single else 0.0

    tex_img = mk("ShaderNodeTexImage", "SDF_面部贴图", "SDF 面部贴图 (Non-Color)", (-700, -140))
    if image:
        tex_img.image = image
        try:
            image.colorspace_settings.name = "Non-Color"
            image.alpha_mode = "CHANNEL_PACKED"
        except Exception:
            pass

    val_node = mk("ShaderNodeValue", "值", "SDF_光照进度(0-1)", (-680, -450))
    dir_node = mk("ShaderNodeValue", "SDF_光方向X", "SDF_光方向X(sin)", (-680, -570))

    dg = ensure_sdf_decoder_group()
    dec = mk("ShaderNodeGroup", "SDF_双通道解码", "SDF_双通道解码", (-340, -240))
    dec.node_tree = dg
    dec.width = 210
    dec.inputs["单通道模式"].default_value = 1.0 if is_single else 0.0

    # 暗面颜色 = 底色 * 暗面色调
    mul_dark = mk("ShaderNodeMix", "暗面叠色", "暗面叠色(底色×暗面色调)", (-60, 220))
    mul_dark.data_type = "RGBA"
    mul_dark.blend_type = "MULTIPLY"
    mul_dark.clamp_factor = True
    mul_dark.inputs[0].default_value = 1.0

    # 按 阴影强度 混合暗面与原底色
    mix_str = mk("ShaderNodeMix", "控制暗面强度", "控制暗面强度", (180, 220))
    mix_str.data_type = "RGBA"
    mix_str.clamp_factor = True

    # 最终按 亮部遮罩 在 暗面颜色(A) 与 亮面底色(B) 间平滑切换
    mix_out = mk("ShaderNodeMix", "明暗混合", "明暗混合(SDF)", (420, 160))
    mix_out.data_type = "RGBA"
    mix_out.clamp_factor = True

    links.new(uv_node.outputs["UV"], uv_mir.inputs["UV"])
    links.new(dir_node.outputs[0], uv_mir.inputs["光方向X"])
    links.new(uv_mir.outputs["UV"], tex_img.inputs["Vector"])
    links.new(tex_img.outputs["Color"], dec.inputs["SDF颜色"])
    links.new(val_node.outputs[0], dec.inputs["光照进度"])
    links.new(dir_node.outputs[0], dec.inputs["光方向X"])
    links.new(group_in.outputs["柔边宽度"], dec.inputs["柔边宽度"])
    links.new(group_in.outputs["阴影偏移"], dec.inputs["阴影偏移"])

    links.new(group_in.outputs["底色"], mul_dark.inputs[6])
    links.new(group_in.outputs["暗面色调"], mul_dark.inputs[7])

    links.new(group_in.outputs["阴影强度"], mix_str.inputs[0])
    links.new(group_in.outputs["底色"], mix_str.inputs[6])
    links.new(mul_dark.outputs[2], mix_str.inputs[7])

    links.new(dec.outputs["亮部遮罩"], mix_out.inputs[0])
    links.new(mix_str.outputs[2], mix_out.inputs[6])
    links.new(group_in.outputs["底色"], mix_out.inputs[7])

    links.new(mix_out.outputs[2], group_out.inputs["Result"])
    links.new(dec.outputs["亮部遮罩"], group_out.inputs["亮部遮罩"])

    if sun_obj and head_obj:
        bind_face_sdf_drivers(ng, sun_obj, head_obj)


def _find_sdf_tex_node(ng):
    dec = ng.nodes.get("SDF_双通道解码")
    if dec and "SDF颜色" in dec.inputs and dec.inputs["SDF颜色"].is_linked:
        fn = dec.inputs["SDF颜色"].links[0].from_node
        if fn.type == "TEX_IMAGE":
            return fn
    for n in ng.nodes:
        if n.type == "TEX_IMAGE" and any(o.is_linked for o in n.outputs):
            return n
    for n in ng.nodes:
        if n.type == "TEX_IMAGE":
            return n
    return None


def _sync_face_ng_channel_mode(ng, img):
    is_single = detect_sdf_is_single_channel(img)
    dec = ng.nodes.get("SDF_双通道解码")
    if dec is None:
        return is_single
    dg = ensure_sdf_decoder_group()
    dec.node_tree = dg
    if "单通道模式" in dec.inputs:
        dec.inputs["单通道模式"].default_value = 1.0 if is_single else 0.0

    tex_node = _find_sdf_tex_node(ng)
    uv_node = ng.nodes.get("UV 贴图")
    dir_node = ng.nodes.get("SDF_光方向X")
    if tex_node and uv_node and dir_node:
        uv_mir = ng.nodes.get("SDF_UV镜像")
        if uv_mir is None:
            mg = ensure_sdf_uv_mirror_group()
            uv_mir = ng.nodes.new("ShaderNodeGroup")
            uv_mir.name = "SDF_UV镜像"
            uv_mir.label = "SDF_UV镜像(单通道自动)"
            uv_mir.node_tree = mg
            uv_mir.width = 180
            uv_node.location = (tex_node.location.x - 460, tex_node.location.y - 40)
            uv_mir.location = (tex_node.location.x - 230, tex_node.location.y - 40)
        else:
            uv_mir.node_tree = ensure_sdf_uv_mirror_group()
        uv_mir.inputs["单通道镜像"].default_value = 1.0 if is_single else 0.0
        ng.links.new(uv_node.outputs["UV"], uv_mir.inputs["UV"])
        ng.links.new(dir_node.outputs[0], uv_mir.inputs["光方向X"])
        ng.links.new(uv_mir.outputs["UV"], tex_node.inputs["Vector"])
    return is_single


def ensure_face_sdf_group(sdf_path=None, sun_obj=None, head_obj=None, group_name=None):
    gname = group_name or FACE_SDF_NAME
    ng = bpy.data.node_groups.get(gname)
    if ng is None:
        ng = bpy.data.node_groups.new(gname, "ShaderNodeTree")

    img = load_sdf_texture(sdf_path) if sdf_path else None
    if img is None:
        items = get_sdf_texture_items(None, None)
        if items and items[0][0] != "NONE":
            img = load_sdf_texture(items[0][1])

    if len(ng.nodes) < 8 or ng.nodes.get("SDF_双通道解码") is None:
        build_face_sdf_group(ng, image=img, sun_obj=sun_obj, head_obj=head_obj)
    else:
        tex_node = _find_sdf_tex_node(ng)
        if tex_node and img:
            tex_node.image = img
            try:
                img.colorspace_settings.name = "Non-Color"
                img.alpha_mode = "CHANNEL_PACKED"
            except Exception:
                pass
        _sync_face_ng_channel_mode(ng, img)
        if sun_obj and head_obj:
            bind_face_sdf_drivers(ng, sun_obj, head_obj)
    return ng


# =============================================================================
# 通用一键面部 SDF 着色器挂载（兼容任意 PMX / FBX / VRM 模型材质）
# =============================================================================
def _find_material_base_color_tex(mat):
    """从已有材质（MMD Shader / Principled BSDF / Emission 等）中智能提取脸部底色贴图与原颜色。"""
    if mat is None or not mat.use_nodes or not mat.node_tree:
        return None, (1.0, 0.92, 0.88, 1.0)
    nt = mat.node_tree
    # 1. 优先找 mmd_base_tex 或连接在 Base Color / Color 上的图像节点
    for n in nt.nodes:
        if n.type == "TEX_IMAGE" and n.image is not None and ("base" in n.name.lower() or "base" in n.label.lower()):
            return n.image, (1.0, 1.0, 1.0, 1.0)
    for n in nt.nodes:
        if n.type == "BSDF_PRINCIPLED":
            bc = n.inputs.get("Base Color")
            if bc and bc.is_linked:
                src = bc.links[0].from_node
                if src.type == "TEX_IMAGE" and src.image is not None:
                    return src.image, (1.0, 1.0, 1.0, 1.0)
    for n in nt.nodes:
        if n.type == "GROUP" and n.node_tree and "mmd" in n.node_tree.name.lower():
            inp = n.inputs.get("Base Tex") or n.inputs.get("Color")
            if inp and inp.is_linked:
                src = inp.links[0].from_node
                if src.type == "TEX_IMAGE" and src.image is not None:
                    return src.image, (1.0, 1.0, 1.0, 1.0)
    # 2. 兜底找任一非 SDF、非纯黑白法线的彩色图像贴图
    for n in nt.nodes:
        if n.type == "TEX_IMAGE" and n.image is not None:
            nm = n.image.name.lower()
            if "sdf" in nm or "toon" in nm or "sph" in nm or "spa" in nm:
                continue
            return n.image, (1.0, 1.0, 1.0, 1.0)
    return None, (1.0, 0.92, 0.88, 1.0)


def apply_sdf_shader_to_material(mat, sdf_ng, shadow_tint=(0.78, 0.66, 0.69, 1.0), base_uv_name="UVMap"):
    """为脸部材质无损接入独立版 三渲二面部 SDF 着色（保留原脸底色贴图，实时响应太阳光旋转）。"""
    if mat is None or sdf_ng is None:
        return False
    mat.use_nodes = True
    nt = mat.node_tree
    nodes, links = nt.nodes, nt.links

    base_img, fallback_col = _find_material_base_color_tex(mat)

    out_node = None
    for n in nodes:
        if n.type == "OUTPUT_MATERIAL" and n.is_active_output:
            out_node = n
            break
    if out_node is None:
        for n in nodes:
            if n.type == "OUTPUT_MATERIAL":
                out_node = n
                break
    if out_node is None:
        out_node = nodes.new("ShaderNodeOutputMaterial")
        out_node.location = (600, 0)

    # 查找或新建 SDF 节点组实例与底色/自发光节点（不破坏原材质里的其他历史节点，方便随时对比或回退）
    grp = nodes.get("USDF_面部SDF组")
    if grp is None or grp.type != "GROUP":
        grp = nodes.new("ShaderNodeGroup")
        grp.name = "USDF_面部SDF组"
        grp.label = "通用面部 SDF"
        grp.width = 220
    grp.node_tree = sdf_ng
    grp.location = (out_node.location.x - 420, out_node.location.y + 220)
    if "暗面色调" in grp.inputs and not grp.inputs["暗面色调"].is_linked:
        grp.inputs["暗面色调"].default_value = shadow_tint

    tex_node = nodes.get("USDF_面部底色图")
    if base_img is not None:
        if tex_node is None or tex_node.type != "TEX_IMAGE":
            tex_node = nodes.new("ShaderNodeTexImage")
            tex_node.name = "USDF_面部底色图"
            tex_node.label = "面部底色贴图"
        tex_node.image = base_img
        tex_node.location = (grp.location.x - 320, grp.location.y + 40)
        uv_base = nodes.get("USDF_原底色UV")
        if uv_base is None or uv_base.type != "UVMAP":
            uv_base = nodes.new("ShaderNodeUVMap")
            uv_base.name = "USDF_原底色UV"
            uv_base.label = "原脸底色 UV"
        uv_base.uv_map = base_uv_name or "UVMap"
        uv_base.location = (tex_node.location.x - 220, tex_node.location.y - 40)
        links.new(uv_base.outputs["UV"], tex_node.inputs["Vector"])
        if "底色" in grp.inputs:
            links.new(tex_node.outputs["Color"], grp.inputs["底色"])
    else:
        if "底色" in grp.inputs:
            grp.inputs["底色"].default_value = fallback_col

    emit = nodes.get("USDF_面部输出自发光")
    if emit is None or emit.type != "EMISSION":
        emit = nodes.new("ShaderNodeEmission")
        emit.name = "USDF_面部输出自发光"
        emit.label = "三渲二面部着色输出"
    emit.location = (out_node.location.x - 180, out_node.location.y + 220)
    emit.inputs["Strength"].default_value = 1.0

    links.new(grp.outputs["Result"], emit.inputs["Color"])
    links.new(emit.outputs["Emission"], out_node.inputs["Surface"])
    return True


def apply_sdf_to_face_slots(obj, polys, sdf_ng, shadow_tint=(0.78, 0.66, 0.69, 1.0)):
    """把 SDF 着色自动接入识别出的主脸槽及所有拆脸子槽（如 顎 / 顔_口周辺）。"""
    if obj is None or obj.type != "MESH" or not polys or sdf_ng is None:
        return 0
    base_uv_name = "UVMap"
    for uv in obj.data.uv_layers:
        if uv.name != "SDF_UV":
            base_uv_name = uv.name
            break
    slot_idxs = sorted({obj.data.polygons[pi].material_index for pi in polys if pi < len(obj.data.polygons)})
    cnt = 0
    for si in slot_idxs:
        if si < len(obj.data.materials):
            m = obj.data.materials[si]
            if m is not None and not m.library:
                if apply_sdf_shader_to_material(m, sdf_ng, shadow_tint=shadow_tint, base_uv_name=base_uv_name):
                    cnt += 1
    return cnt


# =============================================================================
# 操作符：刷新贴图与驱动器 / 一键接入面部 SDF 着色 / 仅插入遮罩节点组
# =============================================================================
class USDF_OT_update_face_sdf(bpy.types.Operator):
    """刷新并同步当前场景所有面部 SDF 贴图、通道模式与太阳光/头部驱动器"""
    bl_idname = "usdf.update_face_sdf"
    bl_label = "刷新贴图与驱动器"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        scene = context.scene
        ident = getattr(scene, "usdf_face_sdf_texture", "NONE")
        rel = resolve_sdf_filename(ident) if ident and ident != "NONE" else ""
        sun = scene.objects.get(scene.usdf_face_sun) if getattr(scene, "usdf_face_sun", "") else _scene_sun(scene)
        head = scene.objects.get(scene.usdf_face_head) if getattr(scene, "usdf_face_head", "") else None

        ng = ensure_face_sdf_group(sdf_path=rel or None, sun_obj=sun, head_obj=head)
        img = load_sdf_texture(rel) if rel else None
        cnt = 0
        for g in bpy.data.node_groups:
            if g.name.startswith(FACE_SDF_NAME) or g.nodes.get("SDF_双通道解码") is not None:
                if img:
                    tn = _find_sdf_tex_node(g)
                    if tn:
                        tn.image = img
                    _sync_face_ng_channel_mode(g, img)
                if sun and head:
                    bind_face_sdf_drivers(g, sun, head)
                cnt += 1
        self.report({"INFO"}, f"已刷新 {cnt} 组面部 SDF 节点与驱动器" + (f"（{rel}）" if rel else ""))
        return {"FINISHED"}


class USDF_OT_apply_sdf_to_face(bpy.types.Operator):
    """自动识别当前角色脸部（含拆脸子槽），一键接入实时响应太阳光的 SDF 面部着色"""
    bl_idname = "usdf.apply_sdf_to_face"
    bl_label = "一键接入脸部 SDF 着色"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        scene = context.scene
        try:
            obj, polys, _ = auto_sdf_baker.resolve_target_face_mesh_and_polys(context)
        except Exception as e:
            self.report({"ERROR"}, f"未识别到脸部网格：{e}")
            return {"CANCELLED"}

        sun = scene.objects.get(scene.usdf_face_sun) if getattr(scene, "usdf_face_sun", "") else _scene_sun(scene)
        head = scene.objects.get(scene.usdf_face_head) if getattr(scene, "usdf_face_head", "") else None
        if sun is None or head is None:
            sun, head, _ = auto_sdf_baker.auto_bind_head_and_sun(context, target_obj=obj, create_sun_if_missing=True)

        ident = getattr(scene, "usdf_face_sdf_texture", "NONE")
        rel = resolve_sdf_filename(ident) if ident and ident != "NONE" else ""
        ng = ensure_face_sdf_group(sdf_path=rel or None, sun_obj=sun, head_obj=head)
        if obj.data.uv_layers.get("SDF_UV") is not None:
            uv_n = ng.nodes.get("UV 贴图")
            if uv_n and uv_n.type == "UVMAP":
                uv_n.uv_map = "SDF_UV"

        tint = tuple(getattr(scene, "usdf_shadow_tint", (0.78, 0.66, 0.69))) + (1.0,)
        n_mat = apply_sdf_to_face_slots(obj, polys, ng, shadow_tint=tint)
        self.report({"INFO"}, f"已为「{obj.name}」的 {n_mat} 个脸部材质接入实时 SDF 阴影")
        return {"FINISHED"}


# =============================================================================
# 3D 视图右侧 N 面板（纯净独立：仅包含面部 SDF 全流程）
# =============================================================================
class USDF_PT_main_panel(bpy.types.Panel):
    bl_label = "通用面部 SDF"
    bl_idname = "USDF_PT_main_panel"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "面部 SDF"

    def draw(self, context):
        layout = self.layout
        draw_face_sdf_unified_panel(layout, context)


_CORE_CLASSES = (
    USDF_AddonPreferences,
    USDF_OT_update_face_sdf,
    USDF_OT_apply_sdf_to_face,
    USDF_PT_main_panel,
)


def _on_shadow_tint_update(self, context):
    tint = tuple(self.usdf_shadow_tint) + (1.0,)
    for mat in bpy.data.materials:
        if not mat.use_nodes or not mat.node_tree:
            continue
        grp = mat.node_tree.nodes.get("USDF_面部SDF组")
        if grp and grp.type == "GROUP" and "暗面色调" in grp.inputs and not grp.inputs["暗面色调"].is_linked:
            grp.inputs["暗面色调"].default_value = tint


def register():
    for cls in _CORE_CLASSES:
        bpy.utils.register_class(cls)
    for cls in AUTO_BAKE_CLASSES:
        bpy.utils.register_class(cls)

    bpy.types.Scene.usdf_face_sun = bpy.props.StringProperty(name="太阳灯", default="")
    bpy.types.Scene.usdf_face_head = bpy.props.StringProperty(name="头部参考", default="")
    bpy.types.Scene.usdf_face_sdf_texture = bpy.props.EnumProperty(
        name="SDF 贴图",
        items=get_sdf_texture_items,
    )
    bpy.types.Scene.usdf_auto_apply_shader = bpy.props.BoolProperty(
        name="烘焙后自动接入脸部着色",
        default=True,
        description="烘焙完成后自动将 SDF 阴影接入脸部材质（含拆脸下巴子槽），实时响应太阳光旋转",
    )
    bpy.types.Scene.usdf_shadow_tint = bpy.props.FloatVectorProperty(
        name="暗面色调",
        subtype="COLOR",
        size=3,
        min=0.0,
        max=1.0,
        default=(0.78, 0.66, 0.69),
        update=_on_shadow_tint_update,
        description="控制一键接入面部 SDF 着色器时的阴影冷暖偏色",
    )
    register_bake_props()


def unregister():
    unregister_bake_props()
    for attr in (
        "usdf_face_sun",
        "usdf_face_head",
        "usdf_face_sdf_texture",
        "usdf_auto_apply_shader",
        "usdf_shadow_tint",
    ):
        if hasattr(bpy.types.Scene, attr):
            delattr(bpy.types.Scene, attr)
    for cls in reversed(AUTO_BAKE_CLASSES):
        bpy.utils.unregister_class(cls)
    for cls in reversed(_CORE_CLASSES):
        bpy.utils.unregister_class(cls)
