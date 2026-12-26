# SPDX-License-Identifier: GPL-3.0-or-later
"""3D Viewport N-Panel UI for Anime Face SDF Baker (100% consistent English / Simplified Chinese)."""

import os
import time
import numpy as np
import bpy

from .face_detect import _read_scene_tweaks, _has_active_tweaks, _parse_tri_v_offsets
from .viewport_edit import _modal_state
from .translations import tr
from . import bake_ops


def draw_face_sdf_panel(layout, context):
    """Draw the streamlined 3-step Anime Face SDF Baker panel."""
    scene = context.scene
    tw = _read_scene_tweaks(scene)
    has_tw = _has_active_tweaks(tw)

    # ===== Step 1: Auto-Bind Head Bone & Sun =====
    b1 = layout.box()
    r1 = b1.row(align=True)
    r1.scale_y = 1.3
    r1.operator("afsb.auto_bind_head_and_sun", text=tr("1. Auto-Bind Head Bone & Sun"), icon="LIGHT_SUN", translate=False)

    sun_n = getattr(scene, "afsb_face_sun", "") or ""
    head_n = getattr(scene, "afsb_face_head", "") or ""
    st = b1.row(align=True)
    st.scale_y = 0.85
    if sun_n and head_n:
        st.label(
            text=tr(f"Sun: {sun_n}  ·  Head: {head_n}", f"太阳: {sun_n}  ·  头部: {head_n}"),
            icon="CHECKMARK",
            translate=False,
        )
    else:
        st.label(text=tr("Not bound yet — click Step 1 above"), icon="INFO", translate=False)

    fold_bind = bool(getattr(scene, "afsb_ui_fold_bind", False))
    b1.prop(
        scene, "afsb_ui_fold_bind",
        text=tr("Manual Reference Objects & Directory"),
        icon="TRIA_DOWN" if fold_bind else "TRIA_RIGHT",
        emboss=False,
        translate=False,
    )
    if fold_bind:
        sub_b = b1.column(align=True)
        sub_b.prop_search(scene, "afsb_face_sun", scene, "objects", text=tr("Sun Light"), translate=False)
        sub_b.prop_search(scene, "afsb_face_head", scene, "objects", text=tr("Head Ref"), translate=False)
        from . import get_sdf_dir
        sdf_root = get_sdf_dir()
        p_row = sub_b.row(align=True)
        p_row.scale_y = 0.85
        p_row.label(text=f"{tr('Directory')}: {sdf_root}", icon="FILE_FOLDER", translate=False)

    # ===== Step 2: Select Texture / Bake Custom SDF =====
    b2 = layout.box()
    b2.label(text=tr("2. Select Texture / Bake Custom SDF"), icon="SHADERFX", translate=False)

    lib_row = b2.row(align=True)
    lib_row.prop(scene, "afsb_face_sdf_texture", text="", translate=False)
    lib_row.operator("afsb.update_face_sdf", text="", icon="FILE_REFRESH")

    b2.separator(factor=0.4)
    col_cfg = b2.column(align=True)
    col_cfg.prop(scene, "afsb_bake_name", text=tr("Character"), translate=False)
    row_fmt = col_cfg.row(align=True)
    row_fmt.prop(scene, "afsb_bake_format", text="", translate=False)
    row_fmt.prop(scene, "afsb_bake_resolution", text="", translate=False)
    tip_row = col_cfg.row(align=True)
    tip_row.scale_y = 0.78
    if getattr(scene, "afsb_bake_format", "DUAL") == "DUAL":
        tip_row.label(
            text=tr("RGB map requires this add-on's node group (use Grayscale for external shaders)"),
            icon="INFO",
            translate=False,
        )
    else:
        tip_row.label(
            text=tr("Standard grayscale map — works directly in external shaders & engines"),
            icon="CHECKMARK",
            translate=False,
        )

    # Primary dual buttons: Viewport Edit | One-Click Bake
    job = bake_ops._active_job
    if job is not None and job["proc"].poll() is None:
        el = int(time.perf_counter() - job["start_t"])
        pct = float(np.clip(job.get("progress", 0.05), 0.0, 1.0))
        stage = job.get("stage", tr("Baking in background...", "后台烘焙中..."))
        if job.get("is_preview"):
            tag_p = tr("[Preview]", "[预览]")
        elif job.get("pass_idx", 1) == 2:
            tag_p = tr("[Pass 2]", "[精修]")
        else:
            tag_p = tr("[Baking]", "[烘焙]")
        pbox = b2.box()
        pbox.label(text=f"{tag_p} {stage} ({el}s)", icon="TIME", translate=False)
        if hasattr(pbox, "progress"):
            pbox.progress(factor=pct, type="BAR", text=f"{int(pct * 100)}%")
    else:
        act = b2.row(align=True)
        act.scale_y = 1.3
        is_editing = bool(_modal_state.get("active", False))
        act.operator(
            "afsb.interactive_sdf_edit",
            text=tr("Editing (ESC Exit)") if is_editing else tr("Viewport Edit"),
            icon="GREASEPENCIL" if is_editing else "TRANSFORM_ORIGINS",
            depress=is_editing,
            translate=False,
        )
        act.operator(
            "afsb.auto_bake_face_sdf",
            text=tr("Bake with Tweaks") if has_tw else tr("One-Click Bake"),
            icon="RENDER_STILL",
            translate=False,
        )

    # Shader apply & shadow tint row
    b2.separator(factor=0.35)
    sh_row = b2.row(align=True)
    sh_row.prop(scene, "afsb_auto_apply_shader", text=tr("Auto-Apply Shader After Bake"), translate=False)
    sh_row.prop(scene, "afsb_shadow_tint", text="")
    sh_btn = b2.row(align=True)
    sh_btn.operator("afsb.apply_sdf_to_face", text=tr("Apply Face SDF Shader to Model"), icon="MATERIAL", translate=False)

    # Advanced fold
    fold_adv = bool(getattr(scene, "afsb_ui_fold_adv", False))
    has_saved_tw = bool(getattr(scene, "afsb_saved_tweaks_json", ""))
    adv_h = b2.row(align=True)
    adv_h.prop(
        scene, "afsb_ui_fold_adv",
        text=tr("Advanced Settings & Fine-Tuning (Edited)") if has_tw else tr("Advanced Settings & Fine-Tuning"),
        icon="TRIA_DOWN" if fold_adv else "TRIA_RIGHT",
        emboss=False,
        translate=False,
    )
    if has_saved_tw:
        adv_h.operator("afsb.restore_saved_tweaks", text="", icon="RECOVER_LAST")
    if has_tw:
        op_all = adv_h.operator("afsb.reset_bake_tweaks", text="", icon="LOOP_BACK")
        op_all.part = "ALL"

    if fold_adv:
        abox = b2.box()
        abox.prop(scene, "afsb_bake_category", text=tr("Subfolder"), translate=False)
        chk_row = abox.row(align=True)
        chk_row.enabled = not has_tw
        chk_row.prop(
            scene, "afsb_bake_auto_check",
            text=tr("Render Self-Check (Prevent Eye Overlap)") if not has_tw else tr("Self-Check Paused (Using Manual Tweaks)"),
            translate=False,
        )

        v_off = _parse_tri_v_offsets(tw.get("tri_v_offsets"))
        has_ve = any(abs(p[0]) > 1e-4 or abs(p[1]) > 1e-4 for p in v_off)
        c_tri = abox.column(align=True)
        c_tri.label(
            text=tr("Eye Triangle [Cyan] · Vertex Edited") if has_ve else tr("Eye Triangle [Cyan]"),
            icon="OUTLINER_OB_LIGHT",
            translate=False,
        )
        r_t1 = c_tri.row(align=True)
        r_t1.prop(scene, "afsb_tweak_tri_dy", text=tr("Up/Dn"), slider=False, translate=False)
        r_t1.prop(scene, "afsb_tweak_tri_dx", text=tr("In/Out"), slider=False, translate=False)
        c_tri.prop(scene, "afsb_tweak_tri_scale", text=tr("Scale"), slider=False, translate=False)

        c_nm = abox.column(align=True)
        c_nm.label(text=tr("Nose Shadow [Orange] / Lip Shadow [Pink]"), icon="MOD_SMOOTH", translate=False)
        r_n = c_nm.row(align=True)
        r_n.prop(scene, "afsb_tweak_nose_dy", text=tr("Nose Y"), slider=False, translate=False)
        r_n.prop(scene, "afsb_tweak_nose_scale", text=tr("Nose Sz"), slider=False, translate=False)
        r_m = c_nm.row(align=True)
        r_m.prop(scene, "afsb_tweak_mouth_dy", text=tr("Lip Y"), slider=False, translate=False)
        r_m.prop(scene, "afsb_tweak_mouth_scale", text=tr("Lip W"), slider=False, translate=False)

        act_adv = abox.row(align=True)
        act_adv.operator("afsb.quick_preview_bake_sdf", text=tr("512px Quick Preview"), icon="PLAY", translate=False)
        res_sub = act_adv.row(align=True)
        res_sub.enabled = has_saved_tw
        res_sub.operator("afsb.restore_saved_tweaks", text=tr("Restore", "恢复"), icon="RECOVER_LAST", translate=False)
        op_ra = act_adv.operator("afsb.reset_bake_tweaks", text=tr("Reset"), icon="LOOP_BACK", translate=False)
        op_ra.part = "ALL"

    # ===== Step 3: Current SDF Thumbnail Card =====
    card = bake_ops._get_display_sdf_card(context)
    if card is not None and os.path.exists(card.get("out_png", "")):
        b3 = layout.box()
        if card.get("is_scene_current"):
            b3.label(text=tr("3. Current SDF Texture"), icon="IMAGE_DATA", translate=False)
        elif card["is_preview"]:
            b3.label(text=tr("3. 512px Preview"), icon="IMAGE_DATA", translate=False)
        else:
            b3.label(
                text=tr(
                    f"3. Latest Bake ({card['res']}px · {card['dt']:.0f}s)",
                    f"③ 最新烘焙 ({card['res']}px · {card['dt']:.0f}秒)",
                ),
                icon="IMAGE_DATA",
                translate=False,
            )
        if card.get("icon_id", 0) > 0:
            thumb_row = b3.row()
            thumb_row.alignment = "CENTER"
            thumb_row.template_icon(icon_value=card["icon_id"], scale=6.0)
        dcol = b3.column(align=True)
        dcol.scale_y = 0.82
        disp_name = os.path.basename(card["out_png"]) if card["is_preview"] else card["rel_png"]
        dcol.label(text=disp_name, translate=False)
        if card.get("check_text"):
            dcol.label(text=card["check_text"], translate=False)
        brow = b3.row(align=True)
        brow.operator("afsb.view_baked_sdf_image", text=tr("Zoom Preview"), icon="ZOOM_IN", translate=False)
        brow.operator("afsb.open_baked_sdf_folder", text=tr("Open Folder"), icon="FILE_FOLDER", translate=False)

    # ===== Footer: Compact Language Switcher =====
    foot = layout.split(factor=0.34, align=True)
    foot.scale_y = 0.88
    foot.label(text=tr("Language", "语言"), icon="WORLD", translate=False)
    lang_row = foot.row(align=True)
    lang_row.prop(scene, "afsb_ui_lang", expand=True, translate=False)


class AFSB_PT_main_panel(bpy.types.Panel):
    bl_label = ""
    bl_idname = "AFSB_PT_main_panel"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Face SDF"

    def draw_header(self, context):
        self.layout.label(text=tr("Anime Face SDF Baker"), translate=False)

    def draw(self, context):
        draw_face_sdf_panel(self.layout, context)
