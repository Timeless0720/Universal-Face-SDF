# SPDX-License-Identifier: GPL-3.0-or-later
"""Anime Face SDF Baker — Blender 4.2+ Official Extension entry point.

Zero-dependency 16-bit anime face Signed Distance Field (SDF) auto-baker,
interactive 3D viewport contour editor, render self-check calibrator, and
realtime 360-degree sun/head-driven toon face shader.
"""

import os
import math
import bpy
import numpy as np

from . import translations
from .translations import tr
from . import sdf_engine
from . import face_detect
from . import self_check
from . import viewport_edit
from . import bake_ops
from . import ui

FACE_SDF_NAME = "AnimeFaceSDF"
SDF_DECODER_NAME = "SDF_DualDecode"
SDF_UV_MIRROR_NAME = "SDF_UVMirror"


# =============================================================================
# Extension Preferences & Compliant Output Path Resolution
# =============================================================================
def _on_pref_lang_update(self, context):
    try:
        sc = getattr(context, "scene", None)
        if sc is not None and hasattr(sc, "afsb_ui_lang") and sc.afsb_ui_lang != self.ui_language:
            sc.afsb_ui_lang = self.ui_language
    except Exception:
        pass
    translations.sync_global_translations()


class AFSB_AddonPreferences(bpy.types.AddonPreferences):
    bl_idname = __package__

    ui_language: bpy.props.EnumProperty(
        name="UI Language",
        items=[
            ("AUTO", "Auto / 自动", "Automatically match Blender's interface language"),
            ("EN", "English\u200b", "Force English UI"),
            ("ZH", "简体中文", "强制使用简体中文界面"),
        ],
        default="AUTO",
        update=_on_pref_lang_update,
    )

    sdf_output_dir: bpy.props.StringProperty(
        name="SDF Texture Output Directory",
        subtype="DIR_PATH",
        default="",
        description="Leave blank to save next to the current .blend file (Face_SDF_Textures/) or in Blender's extension user folder",
    )

    def draw(self, context):
        from .translations import tr
        layout = self.layout
        layout.label(text=tr("Zero-dependency 16-bit anime face SDF baker (NumPy built-in)."), icon="SHADERFX", translate=False)
        layout.prop(self, "ui_language", text=tr("UI Language", "界面语言"), translate=False)
        layout.prop(self, "sdf_output_dir", text=tr("SDF Texture Output Directory", "SDF 贴图保存目录"), translate=False)
        row = layout.row()
        row.scale_y = 0.85
        row.label(
            text=f"{tr('Current Active Save Directory:')} {get_sdf_dir()}",
            icon="FILE_FOLDER",
            translate=False,
        )


def get_sdf_dir():
    """Resolve active SDF texture output directory (Blender Extension compliant):
    1. User-specified path in Extension Preferences;
    2. Next to current saved .blend file -> <blend_dir>/Face_SDF_Textures/;
    3. Fallback for unsaved scenes -> bpy.utils.extension_path_user(__package__, create=True).
    """
    try:
        addon = bpy.context.preferences.addons.get(__package__)
        if addon and getattr(addon, "preferences", None):
            raw = getattr(addon.preferences, "sdf_output_dir", "").strip()
            if raw:
                custom = bpy.path.abspath(raw)
                if custom:
                    return custom
    except Exception:
        pass
    blend_fp = getattr(bpy.data, "filepath", "")
    if blend_fp:
        return os.path.join(os.path.dirname(os.path.abspath(blend_fp)), "Face_SDF_Textures")
    try:
        return os.path.join(bpy.utils.extension_path_user(__package__, create=True), "textures")
    except Exception:
        return os.path.join(bpy.utils.user_resource("DATAFILES"), "anime_face_sdf_baker", "textures")


def _iter_sdf_files():
    exts = (".png", ".jpg", ".jpeg", ".tga", ".bmp", ".dds", ".webp")
    root = get_sdf_dir()
    if not os.path.exists(root):
        return []
    rel_files = []
    for fn in sorted(os.listdir(root)):
        fp = os.path.join(root, fn)
        if os.path.isfile(fp) and fn.lower().endswith(exts):
            rel_files.append(fn)
    for entry in sorted(os.listdir(root)):
        ep = os.path.join(root, entry)
        if os.path.isdir(ep):
            if entry in ("_sdf_projects", "工程文件_JSON") or entry.startswith("."):
                continue
            for root_d, _, fns in os.walk(ep):
                for fn in sorted(fns):
                    if fn.lower().endswith(exts):
                        rel = os.path.relpath(os.path.join(root_d, fn), root).replace("\\", "/")
                        rel_files.append(rel)
    return rel_files


_SDF_ITEMS_CACHE = []
_SDF_ID_MAP = {}


def get_sdf_texture_items(self, context):
    global _SDF_ITEMS_CACHE, _SDF_ID_MAP
    files = _iter_sdf_files()
    items = []
    id_map = {}
    for idx, rel in enumerate(files):
        ident = f"SDF_{idx}"
        id_map[ident] = rel
        display = os.path.splitext(rel)[0]
        if "/" in display:
            cat, nm = display.split("/", 1)
            label = f"[{cat}] {nm}"
        else:
            label = display
        items.append((ident, label, rel))
    if not items:
        items.append(("NONE", tr("(No SDF textures yet — click One-Click Bake)"), ""))
    _SDF_ITEMS_CACHE = items
    _SDF_ID_MAP = id_map
    return _SDF_ITEMS_CACHE


def resolve_sdf_filename(ident):
    if not ident or ident == "NONE":
        return ""
    if ident in _SDF_ID_MAP:
        return _SDF_ID_MAP[ident]
    get_sdf_texture_items(None, None)
    return _SDF_ID_MAP.get(ident, ident)


def _scene_sun(scene):
    for name in ("SDF_Sun", "SDF_太阳光", "三渲二太阳光", "太阳", "Sun"):
        o = scene.objects.get(name)
        if o and o.type == "LIGHT" and o.data.type == "SUN":
            return o
    for o in scene.objects:
        if o.type == "LIGHT" and o.data.type == "SUN":
            return o
    return None


def load_sdf_texture(filepath):
    if not filepath:
        return None
    fp = filepath
    if not os.path.isabs(fp):
        fp = os.path.join(get_sdf_dir(), fp)
    if not os.path.exists(fp):
        return None
    norm = os.path.normcase(os.path.abspath(fp))
    for img in bpy.data.images:
        try:
            if img.filepath and os.path.normcase(os.path.abspath(bpy.path.abspath(img.filepath))) == norm:
                img.reload()
                img.colorspace_settings.name = "Non-Color"
                img.alpha_mode = "CHANNEL_PACKED"
                return img
        except Exception:
            pass
    img = bpy.data.images.load(fp, check_existing=True)
    try:
        img.colorspace_settings.name = "Non-Color"
        img.alpha_mode = "CHANNEL_PACKED"
    except Exception:
        pass
    return img


def detect_sdf_is_single_channel(img):
    """Sample an SDF texture to detect whether it is Single-Channel Grayscale or Dual-Channel RGB."""
    if img is None:
        return False
    try:
        w, h = img.size[0], img.size[1]
        if w <= 0 or h <= 0:
            return False
        total = w * h * 4
        buf = np.empty(total, dtype=np.float32)
        img.pixels.foreach_get(buf)
        arr = buf.reshape((h, w, 4))
        step = max(1, min(w, h) // 64)
        sub = arr[::step, ::step, :3]
        rg_diff = np.abs(sub[:, :, 0] - sub[:, :, 1])
        gb_diff = np.abs(sub[:, :, 1] - sub[:, :, 2])
        return bool(np.percentile(rg_diff, 99) < 0.02 and np.percentile(gb_diff, 99) < 0.02)
    except Exception:
        return False


# =============================================================================
# Procedural Shader Node Groups (Zero External .blend Assets)
# =============================================================================
def _ensure_socket(nt, name, in_out, socket_type, default_value=None, min_value=None, max_value=None):
    """Find existing node group interface socket by name/direction or create it without breaking existing links."""
    for item in nt.interface.items_tree:
        if getattr(item, "item_type", "") == "SOCKET" and item.in_out == in_out and item.name == name:
            return item
    sock = nt.interface.new_socket(name, in_out=in_out, socket_type=socket_type)
    if default_value is not None:
        sock.default_value = default_value
    if min_value is not None:
        sock.min_value = min_value
    if max_value is not None:
        sock.max_value = max_value
    return sock


def ensure_sdf_uv_mirror_group():
    """Build or hot-upgrade SDF_UVMirror node group WITHOUT calling interface.clear() so parent links never break."""
    mg = bpy.data.node_groups.get(SDF_UV_MIRROR_NAME)
    if mg is None:
        mg = bpy.data.node_groups.new(SDF_UV_MIRROR_NAME, "ShaderNodeTree")

    # Preserve existing interface sockets (never call mg.interface.clear() on an existing group!)
    _ensure_socket(mg, "UV", "INPUT", "NodeSocketVector", default_value=(0.0, 0.0, 0.0))
    _ensure_socket(mg, "Light Dir X", "INPUT", "NodeSocketFloat", default_value=0.0, min_value=-1.0, max_value=1.0)
    _ensure_socket(mg, "Single-Channel Mirror", "INPUT", "NodeSocketFloat", default_value=0.0, min_value=0.0, max_value=1.0)
    _ensure_socket(mg, "UV", "OUTPUT", "NodeSocketVector")

    mg.nodes.clear()
    nodes, links = mg.nodes, mg.links
    n_in = nodes.new("NodeGroupInput")
    n_in.location = (-640, 0)
    n_out = nodes.new("NodeGroupOutput")
    n_out.location = (560, 0)

    sep = nodes.new("ShaderNodeSeparateXYZ")
    sep.location = (-400, 120)

    inv_u = nodes.new("ShaderNodeMath")
    inv_u.operation = "SUBTRACT"
    inv_u.inputs[0].default_value = 1.0
    inv_u.location = (-180, 220)

    is_left = nodes.new("ShaderNodeMath")
    is_left.operation = "LESS_THAN"
    is_left.inputs[1].default_value = 0.000001
    is_left.location = (-180, -40)

    is_single = nodes.new("ShaderNodeMath")
    is_single.operation = "GREATER_THAN"
    is_single.inputs[1].default_value = 0.5
    is_single.location = (-180, -200)

    do_flip = nodes.new("ShaderNodeMath")
    do_flip.operation = "MULTIPLY"
    do_flip.location = (40, -110)

    mix_u = nodes.new("ShaderNodeMix")
    mix_u.data_type = "FLOAT"
    mix_u.clamp_factor = True
    mix_u.location = (180, 120)

    comb = nodes.new("ShaderNodeCombineXYZ")
    comb.location = (380, 40)

    links.new(n_in.outputs["UV"], sep.inputs["Vector"])
    links.new(sep.outputs["X"], inv_u.inputs[1])
    links.new(n_in.outputs["Light Dir X"], is_left.inputs[0])
    links.new(n_in.outputs["Single-Channel Mirror"], is_single.inputs[0])
    links.new(is_left.outputs[0], do_flip.inputs[0])
    links.new(is_single.outputs[0], do_flip.inputs[1])
    links.new(do_flip.outputs[0], mix_u.inputs[0])
    links.new(sep.outputs["X"], mix_u.inputs[2])
    links.new(inv_u.outputs[0], mix_u.inputs[3])
    links.new(mix_u.outputs[0], comb.inputs["X"])
    links.new(sep.outputs["Y"], comb.inputs["Y"])
    links.new(sep.outputs["Z"], comb.inputs["Z"])
    links.new(comb.outputs["Vector"], n_out.inputs["UV"])
    return mg


def ensure_sdf_decoder_group():
    """Build or hot-upgrade SDF_DualDecode node group WITHOUT calling interface.clear() so parent links never break."""
    dg = bpy.data.node_groups.get(SDF_DECODER_NAME)
    if dg is None:
        dg = bpy.data.node_groups.new(SDF_DECODER_NAME, "ShaderNodeTree")

    # Preserve existing interface sockets (never call dg.interface.clear() on an existing group!)
    _ensure_socket(dg, "SDF Color", "INPUT", "NodeSocketColor", default_value=(1.0, 1.0, 1.0, 1.0))
    _ensure_socket(dg, "Light Progress", "INPUT", "NodeSocketFloat", default_value=0.0, min_value=0.0, max_value=1.0)
    _ensure_socket(dg, "Light Dir X", "INPUT", "NodeSocketFloat", default_value=0.0, min_value=-1.0, max_value=1.0)
    _ensure_socket(dg, "Softness", "INPUT", "NodeSocketFloat", default_value=0.035, min_value=0.001, max_value=0.25)
    _ensure_socket(dg, "Shadow Offset", "INPUT", "NodeSocketFloat", default_value=0.004, min_value=-0.25, max_value=0.25)
    _ensure_socket(dg, "Single-Channel Mode", "INPUT", "NodeSocketFloat", default_value=0.0, min_value=0.0, max_value=1.0)
    _ensure_socket(dg, "Light Mask", "OUTPUT", "NodeSocketFloat")

    dg.nodes.clear()
    nodes, links = dg.nodes, dg.links
    n_in = nodes.new("NodeGroupInput")
    n_in.location = (-960, 0)
    n_out = nodes.new("NodeGroupOutput")
    n_out.location = (820, 0)

    sep = nodes.new("ShaderNodeSeparateColor")
    sep.location = (-720, 220)

    gt_dir = nodes.new("ShaderNodeMath")
    gt_dir.operation = "GREATER_THAN"
    gt_dir.inputs[1].default_value = 0.0
    gt_dir.location = (-720, -40)

    sel_ch = nodes.new("ShaderNodeMix")
    sel_ch.data_type = "FLOAT"
    sel_ch.clamp_factor = True
    sel_ch.location = (-460, 140)

    add_off = nodes.new("ShaderNodeMath")
    add_off.operation = "ADD"
    add_off.location = (-460, -140)

    half_w = nodes.new("ShaderNodeMath")
    half_w.operation = "MULTIPLY"
    half_w.inputs[1].default_value = 0.5
    half_w.location = (-460, -320)

    sub_t = nodes.new("ShaderNodeMath")
    sub_t.operation = "SUBTRACT"
    sub_t.location = (-220, 60)

    neg_hw = nodes.new("ShaderNodeMath")
    neg_hw.operation = "MULTIPLY"
    neg_hw.inputs[1].default_value = -1.0
    neg_hw.location = (-220, -240)

    mr = nodes.new("ShaderNodeMapRange")
    mr.clamp = True
    mr.interpolation_type = "SMOOTHSTEP"
    mr.inputs["To Min"].default_value = 0.0
    mr.inputs["To Max"].default_value = 1.0
    mr.location = (40, 80)

    gt_dark = nodes.new("ShaderNodeMath")
    gt_dark.operation = "GREATER_THAN"
    gt_dark.inputs[1].default_value = 0.0005
    gt_dark.location = (40, -240)

    gt_lit = nodes.new("ShaderNodeMath")
    gt_lit.operation = "GREATER_THAN"
    gt_lit.inputs[1].default_value = 0.9995
    gt_lit.location = (40, -400)

    mul_dark = nodes.new("ShaderNodeMath")
    mul_dark.operation = "MULTIPLY"
    mul_dark.location = (280, 40)

    max_lit = nodes.new("ShaderNodeMath")
    max_lit.operation = "MAXIMUM"
    max_lit.location = (460, 40)

    cov_fac = nodes.new("ShaderNodeMath")
    cov_fac.operation = "MAXIMUM"
    cov_fac.use_clamp = True
    cov_fac.location = (460, -180)

    cov_mix = nodes.new("ShaderNodeMix")
    cov_mix.data_type = "FLOAT"
    cov_mix.clamp_factor = True
    cov_mix.inputs[2].default_value = 1.0
    cov_mix.location = (640, 40)

    links.new(n_in.outputs["SDF Color"], sep.inputs["Color"])
    links.new(n_in.outputs["Light Dir X"], gt_dir.inputs[0])

    # In dual-channel mode: Light Dir X > 0 (right light) -> Red (left dark, right lit);
    # Light Dir X <= 0 (left light) -> Green (left lit, right dark).
    # In single-channel mode: force Fac=1 -> always read Red (with UV mirrored by SDF_UVMirror).
    sel_fac = nodes.new("ShaderNodeMath")
    sel_fac.operation = "MAXIMUM"
    sel_fac.use_clamp = True
    sel_fac.location = (-580, 20)
    links.new(gt_dir.outputs[0], sel_fac.inputs[0])
    links.new(n_in.outputs["Single-Channel Mode"], sel_fac.inputs[1])

    links.new(sel_fac.outputs[0], sel_ch.inputs[0])
    links.new(sep.outputs["Green"], sel_ch.inputs[2])
    links.new(sep.outputs["Red"], sel_ch.inputs[3])

    links.new(n_in.outputs["Light Progress"], add_off.inputs[0])
    links.new(n_in.outputs["Shadow Offset"], add_off.inputs[1])
    links.new(n_in.outputs["Softness"], half_w.inputs[0])
    links.new(half_w.outputs[0], neg_hw.inputs[0])

    links.new(sel_ch.outputs[0], sub_t.inputs[0])
    links.new(add_off.outputs[0], sub_t.inputs[1])

    links.new(sub_t.outputs[0], mr.inputs["Value"])
    links.new(neg_hw.outputs[0], mr.inputs["From Min"])
    links.new(half_w.outputs[0], mr.inputs["From Max"])

    links.new(sel_ch.outputs[0], gt_dark.inputs[0])
    links.new(sel_ch.outputs[0], gt_lit.inputs[0])
    links.new(mr.outputs["Result"], mul_dark.inputs[0])
    links.new(gt_dark.outputs[0], mul_dark.inputs[1])
    links.new(mul_dark.outputs[0], max_lit.inputs[0])
    links.new(gt_lit.outputs[0], max_lit.inputs[1])

    links.new(sep.outputs["Blue"], cov_fac.inputs[0])
    links.new(n_in.outputs["Single-Channel Mode"], cov_fac.inputs[1])
    links.new(cov_fac.outputs[0], cov_mix.inputs[0])
    links.new(max_lit.outputs[0], cov_mix.inputs[3])
    links.new(cov_mix.outputs[0], n_out.inputs["Light Mask"])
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
    for pname in ("SDF_LightProgress", "值", "SDF_光照进度"):
        val_node = ng.nodes.get(pname)
        if val_node:
            try:
                val_node.outputs[0].driver_remove("default_value")
            except Exception:
                pass
            drv_val = val_node.outputs[0].driver_add("default_value").driver
            _setup_sun_head_driver(drv_val, f"acos(cos({inner}))/pi", sun_obj, head_obj)

    for dname in ("SDF_LightDirX", "SDF_光方向X"):
        dir_node = ng.nodes.get(dname)
        if dir_node:
            try:
                dir_node.outputs[0].driver_remove("default_value")
            except Exception:
                pass
            drv_dir = dir_node.outputs[0].driver_add("default_value").driver
            _setup_sun_head_driver(drv_dir, f"sin({inner})", sun_obj, head_obj)


def build_face_sdf_group(ng, image=None, sun_obj=None, head_obj=None):
    """Build standalone AnimeFaceSDF node group exposing both Result (RGBA) and Light Mask (0~1 Float)."""
    ng.nodes.clear()
    ng.interface.clear()

    out_res = ng.interface.new_socket("Result", in_out="OUTPUT", socket_type="NodeSocketColor")
    out_res.default_value = (1.0, 1.0, 1.0, 1.0)
    out_mask = ng.interface.new_socket("Light Mask", in_out="OUTPUT", socket_type="NodeSocketFloat")
    out_mask.default_value = 1.0

    in_color = ng.interface.new_socket("Base Color", in_out="INPUT", socket_type="NodeSocketColor")
    in_color.default_value = (1.0, 0.92, 0.88, 1.0)
    in_shadow = ng.interface.new_socket("Shadow Tint", in_out="INPUT", socket_type="NodeSocketColor")
    in_shadow.default_value = (0.76, 0.65, 0.68, 1.0)
    in_strength = ng.interface.new_socket("Shadow Strength", in_out="INPUT", socket_type="NodeSocketFloat")
    in_strength.default_value = 1.0
    in_strength.min_value = 0.0
    in_strength.max_value = 1.0
    in_soft = ng.interface.new_socket("Softness", in_out="INPUT", socket_type="NodeSocketFloat")
    in_soft.default_value = 0.035
    in_soft.min_value = 0.001
    in_soft.max_value = 0.25
    in_off = ng.interface.new_socket("Shadow Offset", in_out="INPUT", socket_type="NodeSocketFloat")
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

    group_in = mk("NodeGroupInput", "Group Input", "Group Input", (-1000, 180))
    group_out = mk("NodeGroupOutput", "Group Output", "Group Output", (680, 140))

    uv_node = mk("ShaderNodeUVMap", "SDF_UVMap", "SDF UV Layer", (-1180, -180))
    uv_node.uv_map = "UVMap"

    mg = ensure_sdf_uv_mirror_group()
    uv_mir = mk("ShaderNodeGroup", "SDF_UVMirror", "SDF UV Mirror (Auto)", (-940, -180))
    uv_mir.node_tree = mg
    uv_mir.width = 180

    is_single = detect_sdf_is_single_channel(image) if image else False
    uv_mir.inputs["Single-Channel Mirror"].default_value = 1.0 if is_single else 0.0

    tex_img = mk("ShaderNodeTexImage", "SDF_FaceTex", "SDF Face Texture (Non-Color)", (-700, -140))
    if image:
        tex_img.image = image
        try:
            image.colorspace_settings.name = "Non-Color"
            image.alpha_mode = "CHANNEL_PACKED"
        except Exception:
            pass

    val_node = mk("ShaderNodeValue", "SDF_LightProgress", "SDF Light Progress (0-1)", (-680, -450))
    dir_node = mk("ShaderNodeValue", "SDF_LightDirX", "SDF Light Dir X (sin)", (-680, -570))

    dg = ensure_sdf_decoder_group()
    dec = mk("ShaderNodeGroup", "SDF_DualDecode", "SDF Dual/Gray Decoder", (-340, -240))
    dec.node_tree = dg
    dec.width = 210
    dec.inputs["Single-Channel Mode"].default_value = 1.0 if is_single else 0.0

    mul_dark = mk("ShaderNodeMix", "ShadowMultiply", "Shadow Tint Multiply", (-60, 220))
    mul_dark.data_type = "RGBA"
    mul_dark.blend_type = "MULTIPLY"
    mul_dark.clamp_factor = True
    mul_dark.inputs[0].default_value = 1.0

    mix_str = mk("ShaderNodeMix", "ShadowStrengthMix", "Shadow Strength", (180, 220))
    mix_str.data_type = "RGBA"
    mix_str.clamp_factor = True

    mix_out = mk("ShaderNodeMix", "SDFMixOut", "SDF Light/Shadow Mix", (420, 160))
    mix_out.data_type = "RGBA"
    mix_out.clamp_factor = True

    links.new(uv_node.outputs["UV"], uv_mir.inputs["UV"])
    links.new(dir_node.outputs[0], uv_mir.inputs["Light Dir X"])
    links.new(uv_mir.outputs["UV"], tex_img.inputs["Vector"])
    links.new(tex_img.outputs["Color"], dec.inputs["SDF Color"])
    links.new(val_node.outputs[0], dec.inputs["Light Progress"])
    links.new(dir_node.outputs[0], dec.inputs["Light Dir X"])
    links.new(group_in.outputs["Softness"], dec.inputs["Softness"])
    links.new(group_in.outputs["Shadow Offset"], dec.inputs["Shadow Offset"])

    links.new(group_in.outputs["Base Color"], mul_dark.inputs[6])
    links.new(group_in.outputs["Shadow Tint"], mul_dark.inputs[7])

    links.new(group_in.outputs["Shadow Strength"], mix_str.inputs[0])
    links.new(group_in.outputs["Base Color"], mix_str.inputs[6])
    links.new(mul_dark.outputs[2], mix_str.inputs[7])

    links.new(dec.outputs["Light Mask"], mix_out.inputs[0])
    links.new(mix_str.outputs[2], mix_out.inputs[6])
    links.new(group_in.outputs["Base Color"], mix_out.inputs[7])

    links.new(mix_out.outputs[2], group_out.inputs["Result"])
    links.new(dec.outputs["Light Mask"], group_out.inputs["Light Mask"])

    if sun_obj and head_obj:
        bind_face_sdf_drivers(ng, sun_obj, head_obj)


def _find_sdf_tex_node(ng):
    dec = ng.nodes.get("SDF_DualDecode") or ng.nodes.get("SDF_双通道解码")
    if dec:
        for sname in ("SDF Color", "SDF颜色"):
            if sname in dec.inputs and dec.inputs[sname].is_linked:
                fn = dec.inputs[sname].links[0].from_node
                if fn.type == "TEX_IMAGE":
                    return fn
    for n in ng.nodes:
        if n.type == "TEX_IMAGE" and any(o.is_linked for o in n.outputs):
            return n
    for n in ng.nodes:
        if n.type == "TEX_IMAGE":
            return n
    return None


def _repair_broken_face_ng_links(ng):
    """Self-heal any disconnected internal links inside AnimeFaceSDF (e.g. from older v1.1.1 re-bake)."""
    uv_node = ng.nodes.get("SDF_UVMap")
    uv_mir = ng.nodes.get("SDF_UVMirror")
    tex_img = ng.nodes.get("SDF_FaceTex")
    val_node = ng.nodes.get("SDF_LightProgress")
    dir_node = ng.nodes.get("SDF_LightDirX")
    dec = ng.nodes.get("SDF_DualDecode")
    group_in = ng.nodes.get("Group Input")
    group_out = ng.nodes.get("Group Output")
    mix_out = ng.nodes.get("SDFMixOut")
    if not (uv_node and uv_mir and tex_img and val_node and dir_node and dec and group_in and group_out and mix_out):
        return
    links = ng.links

    def _ensure_link(out_sock, in_sock):
        if out_sock is None or in_sock is None:
            return
        if not in_sock.is_linked:
            links.new(out_sock, in_sock)

    _ensure_link(uv_node.outputs.get("UV"), uv_mir.inputs.get("UV"))
    _ensure_link(dir_node.outputs[0], uv_mir.inputs.get("Light Dir X"))
    _ensure_link(uv_mir.outputs.get("UV"), tex_img.inputs.get("Vector"))
    _ensure_link(tex_img.outputs.get("Color"), dec.inputs.get("SDF Color"))
    _ensure_link(val_node.outputs[0], dec.inputs.get("Light Progress"))
    _ensure_link(dir_node.outputs[0], dec.inputs.get("Light Dir X"))
    _ensure_link(group_in.outputs.get("Softness"), dec.inputs.get("Softness"))
    _ensure_link(group_in.outputs.get("Shadow Offset"), dec.inputs.get("Shadow Offset"))
    _ensure_link(dec.outputs.get("Light Mask"), mix_out.inputs[0])
    _ensure_link(dec.outputs.get("Light Mask"), group_out.inputs.get("Light Mask"))


def _sync_face_ng_channel_mode(ng, img):
    is_single = detect_sdf_is_single_channel(img)
    dec = ng.nodes.get("SDF_DualDecode") or ng.nodes.get("SDF_双通道解码")
    if dec is None:
        return is_single
    # Safe in-place hot-upgrade (preserves interface sockets so parent links stay intact!)
    if dec.node_tree and dec.node_tree.name == SDF_DECODER_NAME:
        ensure_sdf_decoder_group()
    for sname in ("Single-Channel Mode", "单通道模式"):
        if sname in dec.inputs:
            dec.inputs[sname].default_value = 1.0 if is_single else 0.0
    uv_mir = ng.nodes.get("SDF_UVMirror") or ng.nodes.get("SDF_UV镜像")
    if uv_mir:
        if uv_mir.node_tree and uv_mir.node_tree.name == SDF_UV_MIRROR_NAME:
            ensure_sdf_uv_mirror_group()
        for sname in ("Single-Channel Mirror", "单通道镜像"):
            if sname in uv_mir.inputs:
                uv_mir.inputs[sname].default_value = 1.0 if is_single else 0.0
    # Self-heal any broken links from previous buggy versions
    _repair_broken_face_ng_links(ng)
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

    if len(ng.nodes) < 8 or (ng.nodes.get("SDF_DualDecode") is None and ng.nodes.get("SDF_双通道解码") is None):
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


def _find_material_base_color_tex(mat):
    if mat is None or not mat.use_nodes or not mat.node_tree:
        return None, (1.0, 0.92, 0.88, 1.0)
    nt = mat.node_tree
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
    for n in nt.nodes:
        if n.type == "TEX_IMAGE" and n.image is not None:
            nm = n.image.name.lower()
            if "sdf" in nm or "toon" in nm or "sph" in nm or "spa" in nm:
                continue
            return n.image, (1.0, 1.0, 1.0, 1.0)
    return None, (1.0, 0.92, 0.88, 1.0)


def apply_sdf_shader_to_material(mat, sdf_ng, shadow_tint=(0.78, 0.66, 0.69, 1.0), base_uv_name="UVMap"):
    if mat is None or sdf_ng is None:
        return False
    mat.use_nodes = True
    nt = mat.node_tree
    nodes, links = nt.nodes, nt.links

    base_img, fallback_col = _find_material_base_color_tex(mat)
    out_node = next((n for n in nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output), None)
    if out_node is None:
        out_node = next((n for n in nodes if n.type == "OUTPUT_MATERIAL"), None)
    if out_node is None:
        out_node = nodes.new("ShaderNodeOutputMaterial")
        out_node.location = (600, 0)

    grp = nodes.get("AFSB_FaceSDFGroup")
    if grp is None or grp.type != "GROUP":
        grp = nodes.new("ShaderNodeGroup")
        grp.name = "AFSB_FaceSDFGroup"
        grp.label = tr("Anime Face SDF", "动画面部 SDF")
        grp.width = 240
    grp.node_tree = sdf_ng
    grp.location = (out_node.location.x - 520, out_node.location.y + 220)
    for sname in ("Shadow Tint", "暗面色调"):
        if sname in grp.inputs and not grp.inputs[sname].is_linked:
            grp.inputs[sname].default_value = shadow_tint

    tex_node = nodes.get("AFSB_FaceBaseTex")
    base_sock = grp.inputs.get("Base Color") or grp.inputs.get("底色")
    if base_img is not None:
        if tex_node is None or tex_node.type != "TEX_IMAGE":
            tex_node = nodes.new("ShaderNodeTexImage")
            tex_node.name = "AFSB_FaceBaseTex"
            tex_node.label = tr("Face Base Texture", "角色基础色贴图")
        tex_node.image = base_img
        tex_node.location = (grp.location.x - 340, grp.location.y + 40)
        uv_base = nodes.get("AFSB_BaseUV")
        if uv_base is None or uv_base.type != "UVMAP":
            uv_base = nodes.new("ShaderNodeUVMap")
            uv_base.name = "AFSB_BaseUV"
            uv_base.label = tr("Original Face UV", "原始面部 UV")
        uv_base.uv_map = base_uv_name or "UVMap"
        uv_base.location = (tex_node.location.x - 240, tex_node.location.y - 40)
        links.new(uv_base.outputs["UV"], tex_node.inputs["Vector"])
        if base_sock:
            links.new(tex_node.outputs["Color"], base_sock)
    elif base_sock:
        base_sock.default_value = fallback_col

    emit = nodes.get("AFSB_FaceEmission")
    if emit is None or emit.type != "EMISSION":
        emit = nodes.new("ShaderNodeEmission")
        emit.name = "AFSB_FaceEmission"
        emit.label = tr("Anime Face SDF Output", "自发光输出")
    emit.location = (out_node.location.x - 220, out_node.location.y + 220)
    emit.inputs["Strength"].default_value = 1.0

    links.new(grp.outputs["Result"], emit.inputs["Color"])
    links.new(emit.outputs["Emission"], out_node.inputs["Surface"])
    return True


def apply_sdf_to_face_slots(obj, polys, sdf_ng, shadow_tint=(0.78, 0.66, 0.69, 1.0)):
    if obj is None or obj.type != "MESH" or not polys or sdf_ng is None:
        return 0
    base_uv_name = "UVMap"
    for uv in obj.data.uv_layers:
        if uv.name != "SDF_UV":
            base_uv_name = uv.name
            break
    mat_idxs = sorted({obj.data.polygons[pi].material_index for pi in polys})
    applied = 0
    for mi in mat_idxs:
        if 0 <= mi < len(obj.data.materials):
            m = obj.data.materials[mi]
            if m is not None and apply_sdf_shader_to_material(m, sdf_ng, shadow_tint=shadow_tint, base_uv_name=base_uv_name):
                applied += 1
    return applied


# =============================================================================
# Core Operators
# =============================================================================
class AFSB_OT_update_face_sdf(bpy.types.Operator):
    """Refresh AnimeFaceSDF node groups, texture mode, and sun/head drivers"""
    bl_idname = "afsb.update_face_sdf"
    bl_label = "Refresh Face SDF"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def description(cls, context, properties):
        return tr(
            "Refresh AnimeFaceSDF node groups, texture channel mode, and sun/head drivers",
            "刷新动画面部 SDF 节点组、贴图单/双通道模式与太阳光/头骨驱动器",
        )

    def execute(self, context):
        scene = context.scene
        sun = scene.objects.get(scene.afsb_face_sun) if getattr(scene, "afsb_face_sun", "") else _scene_sun(scene)
        head = scene.objects.get(scene.afsb_face_head) if getattr(scene, "afsb_face_head", "") else None
        ident = getattr(scene, "afsb_face_sdf_texture", "NONE")
        rel = resolve_sdf_filename(ident) if ident and ident != "NONE" else ""
        img = load_sdf_texture(rel) if rel else None

        cnt = 0
        for g in bpy.data.node_groups:
            if g.name.startswith((FACE_SDF_NAME, "三渲二面部")) or g.nodes.get("SDF_DualDecode") is not None or g.nodes.get("SDF_双通道解码") is not None:
                if img:
                    tn = _find_sdf_tex_node(g)
                    if tn:
                        tn.image = img
                    _sync_face_ng_channel_mode(g, img)
                if sun and head:
                    bind_face_sdf_drivers(g, sun, head)
                cnt += 1
        self.report({"INFO"}, f"Refreshed {cnt} Face SDF node group(s)" + (f" ({rel})" if rel else ""))
        return {"FINISHED"}


class AFSB_OT_apply_sdf_to_face(bpy.types.Operator):
    """Auto-detect face slots (including split mouth/chin slots) and apply realtime AnimeFaceSDF shader"""
    bl_idname = "afsb.apply_sdf_to_face"
    bl_label = "Apply Face SDF Shader"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def description(cls, context, properties):
        return tr(
            "Auto-detect face slots (including split mouth/chin slots) and apply realtime AnimeFaceSDF shader",
            "自动识别脸部材质槽（含拆脸嘴周/下巴子槽）并一键接入实时二次元 SDF 面部着色",
        )

    def execute(self, context):
        scene = context.scene
        try:
            obj, polys, _ = face_detect.resolve_target_face_mesh_and_polys(context)
        except Exception as e:
            self.report({"ERROR"}, f"Could not detect face mesh: {e}")
            return {"CANCELLED"}

        sun = scene.objects.get(scene.afsb_face_sun) if getattr(scene, "afsb_face_sun", "") else _scene_sun(scene)
        head = scene.objects.get(scene.afsb_face_head) if getattr(scene, "afsb_face_head", "") else None
        if sun is None or head is None:
            sun, head, _ = bake_ops.auto_bind_head_and_sun(context, target_obj=obj, create_sun_if_missing=True)

        ident = getattr(scene, "afsb_face_sdf_texture", "NONE")
        rel = resolve_sdf_filename(ident) if ident and ident != "NONE" else ""
        ng = ensure_face_sdf_group(sdf_path=rel or None, sun_obj=sun, head_obj=head)
        if obj.data.uv_layers.get("SDF_UV") is not None:
            uv_n = ng.nodes.get("SDF_UVMap") or ng.nodes.get("UV 贴图")
            if uv_n and uv_n.type == "UVMAP":
                uv_n.uv_map = "SDF_UV"

        tint = tuple(getattr(scene, "afsb_shadow_tint", (0.78, 0.66, 0.69))) + (1.0,)
        n_mat = apply_sdf_to_face_slots(obj, polys, ng, shadow_tint=tint)
        self.report({"INFO"}, f"Applied realtime Face SDF shader to {n_mat} face material(s) on '{obj.name}'")
        return {"FINISHED"}


def _on_shadow_tint_update(self, context):
    tint = tuple(self.afsb_shadow_tint) + (1.0,)
    for mat in bpy.data.materials:
        if not mat.use_nodes or not mat.node_tree:
            continue
        grp = mat.node_tree.nodes.get("AFSB_FaceSDFGroup")
        if grp and grp.type == "GROUP":
            for sname in ("Shadow Tint", "暗面色调"):
                if sname in grp.inputs and not grp.inputs[sname].is_linked:
                    grp.inputs[sname].default_value = tint


_CORE_CLASSES = (
    AFSB_AddonPreferences,
    AFSB_OT_update_face_sdf,
    AFSB_OT_apply_sdf_to_face,
    ui.AFSB_PT_main_panel,
)


def register():
    translations.register()
    for cls in _CORE_CLASSES:
        bpy.utils.register_class(cls)
    for cls in bake_ops.BAKE_CLASSES:
        bpy.utils.register_class(cls)

    bpy.types.Scene.afsb_face_sun = bpy.props.StringProperty(
        name="Sun Light",
        default="",
        description="Sun light object driving the real-time 360-degree face SDF lighting",
    )
    bpy.types.Scene.afsb_face_head = bpy.props.StringProperty(
        name="Head Ref",
        default="",
        description="Empty reference object bound to the head bone to track head orientation",
    )
    bpy.types.Scene.afsb_face_sdf_texture = bpy.props.EnumProperty(
        name="SDF Texture",
        items=get_sdf_texture_items,
        description="Select an existing baked 16-bit SDF texture from the library",
    )
    bpy.types.Scene.afsb_auto_apply_shader = bpy.props.BoolProperty(
        name="Auto-Apply Shader After Bake",
        default=True,
        description="Automatically connect AnimeFaceSDF shader to detected face materials after baking",
    )
    bpy.types.Scene.afsb_shadow_tint = bpy.props.FloatVectorProperty(
        name="Shadow Tint",
        subtype="COLOR",
        size=3,
        min=0.0,
        max=1.0,
        default=(0.78, 0.66, 0.69),
        description="Multiply tint color for the face shadow area",
        update=_on_shadow_tint_update,
    )
    bake_ops.register_bake_props()


def unregister():
    bake_ops.unregister_bake_props()
    for attr in ("afsb_face_sun", "afsb_face_head", "afsb_face_sdf_texture", "afsb_auto_apply_shader", "afsb_shadow_tint"):
        if hasattr(bpy.types.Scene, attr):
            delattr(bpy.types.Scene, attr)
    for cls in reversed(bake_ops.BAKE_CLASSES):
        bpy.utils.unregister_class(cls)
    for cls in reversed(_CORE_CLASSES):
        bpy.utils.unregister_class(cls)
    translations.unregister()
