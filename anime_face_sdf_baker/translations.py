# SPDX-License-Identifier: GPL-3.0-or-later
"""Bilingual localization (English default + Simplified Chinese) with optional manual override."""

import bpy

_ZH_TRANSLATIONS = {
    # Panel & Category
    ("*", "Face SDF"): "面部 SDF",
    ("*", "Anime Face SDF Baker"): "动画面部 SDF 烘焙器",
    ("*", "Anime Face SDF"): "动画面部 SDF",

    # Shader Node Group Sockets & Labels
    ("*", "Shadow Strength"): "阴影强度",
    ("*", "Light Mask"): "亮部遮罩",
    ("*", "Shadow Tint"): "暗面色调",
    ("*", "Shadow Offset"): "阴影偏移",
    ("*", "Softness"): "柔边宽度",
    ("*", "Original Face UV"): "原始面部 UV",
    ("*", "Face Base Texture"): "角色基础色贴图",
    ("*", "Anime Face SDF Output"): "自发光输出",

    # Preferences
    ("*", "SDF Texture Output Directory"): "SDF 贴图保存目录",
    ("*", "UI Language"): "界面语言",
    ("*", "Auto (Follow Blender)"): "自动 (跟随 Blender)",
    ("*", "Leave blank to save next to the current .blend file (Face_SDF_Textures/) or in Blender's extension user folder"):
        "留空则默认保存在当前 .blend 同级目录（Face_SDF_Textures/），未保存工程则存入扩展用户目录",
    ("*", "Current Active Save Directory:"): "当前生效保存目录:",
    ("*", "Zero-dependency 16-bit anime face SDF baker (NumPy built-in)."):
        "零外部依赖 16-bit 二次元面部 SDF 自动烘焙工具（内置纯 NumPy 引擎）。",

    # Step 1
    ("*", "1. Auto-Bind Head Bone & Sun"): "① 一键绑定头骨与太阳光",
    ("*", "Manual Reference Objects & Directory"): "手动指定参考对象与设置",
    ("*", "Sun Light"): "太阳灯",
    ("*", "Head Ref"): "头部参考",
    ("*", "Directory"): "目录",
    ("*", "Not bound yet — click Step 1 above"): "未绑定 — 请先点击上方①一键绑定",

    # Step 2
    ("*", "2. Select Texture / Bake Custom SDF"): "② 切换已有贴图 / 制作专属 SDF",
    ("*", "Character"): "角色名",
    ("*", "Dual-Channel RGB (Requires Add-on Node)"): "双通道彩色 (须搭本插件节点)",
    ("*", "Grayscale (Universal Single-Channel)"): "通用灰度 (可单独通用)",
    ("*", "2048 High (16-bit)"): "2048 高清 (16-bit)",
    ("*", "1024 Fast (16-bit)"): "1024 快速 (16-bit)",
    ("*", "RGB map requires this add-on's node group (use Grayscale for external shaders)"):
        "彩色图须搭配本插件节点组使用（单独导出请选通用灰度）",
    ("*", "Standard grayscale map — works directly in external shaders & engines"):
        "标准单通道灰度图，可直接给其他着色器/引擎单独使用",
    ("*", "Viewport Edit"): "视口拖调",
    ("*", "Editing (ESC Exit)"): "拖调中 (ESC退)",
    ("*", "One-Click Bake"): "一键烘焙",
    ("*", "Bake with Tweaks"): "按微调烘焙",
    ("*", "Auto-Apply Shader After Bake"): "烘焙后自动接入着色",
    ("*", "Shadow Tint"): "暗面色调",
    ("*", "Apply Face SDF Shader to Model"): "一键接入当前模型脸部着色",
    ("*", "Refresh Face SDF Nodes & Drivers"): "刷新面部 SDF 节点与驱动器",

    # Advanced fold
    ("*", "Advanced Settings & Fine-Tuning"): "高级设置与精确微调",
    ("*", "Advanced Settings & Fine-Tuning (Edited)"): "高级设置与精确微调 (已微调)",
    ("*", "Subfolder"): "分类子目录",
    ("*", "Render Self-Check (Prevent Eye Overlap)"): "烘焙后渲染自检校位（防顶眼角）",
    ("*", "Self-Check Paused (Using Manual Tweaks)"): "渲染自检已暂停（以手动微调为准）",
    ("*", "Eye Triangle [Cyan]"): "眼角倒三角 [青]",
    ("*", "Eye Triangle [Cyan] · Vertex Edited"): "眼角倒三角 [青] · 含手捏角点",
    ("*", "Nose Shadow [Orange] / Lip Shadow [Pink]"): "水滴鼻影 [橙] / 下唇阴影 [粉]",
    ("*", "Up/Dn"): "上下",
    ("*", "In/Out"): "内外",
    ("*", "Scale"): "大小",
    ("*", "Nose Y"): "鼻上下",
    ("*", "Nose Sz"): "鼻大小",
    ("*", "Lip Y"): "唇上下",
    ("*", "Lip W"): "唇宽窄",
    ("*", "512px Quick Preview"): "512px 极速预览",
    ("*", "Reset"): "重置",

    # Step 3
    ("*", "3. Current SDF Texture"): "③ 当前 SDF 贴图",
    ("*", "3. 512px Preview"): "③ 512px 预览成图",
    ("*", "Zoom Preview"): "放大看图",
    ("*", "Open Folder"): "定位文件",

    # Properties & Operators
    ("*", "Character Name"): "角色名称",
    ("*", "Leave blank to infer from the active mesh name"): "留空将自动从当前选中模型名提取",
    ("*", "SDF Format"): "SDF 格式",
    ("*", "Dual-Channel RGB works with atlas/off-center UVs (requires this add-on's node group). Grayscale exports a standard single-channel map for any external shader or game engine."):
        "双通道彩色免改原UV通吃大合图，但不可直接塞进普通着色器，须搭配本插件节点组使用；若要给外部着色器/引擎单独用请选择通用灰度。",
    ("*", "Resolution"): "分辨率",
    ("*", "Optional subfolder name inside the SDF texture root (leave blank to save directly in root)"):
        "可选自定义子文件夹名（留空则直接保存在贴图根目录；填写后自动创建对应子目录归档）",
    ("*", "After Pass 1 baking, silently render a 256px ortho check image (~0.5s) to detect eye-corner overlap and auto-refine if needed"):
        "首遍烘焙后静默渲染 256px 正脸自检图（约 0.5s），若检测到倒三角顶眼角或偏低则自动回填偏移并精修重烘",
    ("*", "Refresh Face SDF"): "刷新面部 SDF",
    ("*", "Apply Face SDF Shader"): "一键接入脸部 SDF 着色",
    ("*", "Interactive Viewport SDF Edit"): "3D 视口交互拖调 SDF",
    ("*", "Toggle SDF Viewport Overlay"): "切换 SDF 视口预览",
    ("*", "Reset SDF Tweaks"): "重置 SDF 微调参数",
    ("*", "View Baked SDF Image"): "查看烘焙的 SDF 大图",
    ("*", "Auto-Bind Head & Sun"): "一键绑定头骨与太阳光",
    ("*", "Open SDF Output Folder"): "打开 SDF 贴图目录",
    ("*", "512px Quick Preview Bake"): "512px 极速预览烘焙",
    ("*", "Auto-Bake Face SDF"): "一键烘焙专属 SDF",
    ("*", "(No SDF textures yet — click One-Click Bake)"): "(暂无贴图 — 请点击下方一键烘焙)",

    # Background Bake Stages
    ("*", "Initializing NumPy SDF engine..."): "初始化纯 NumPy SDF 引擎...",
    ("*", "1/6 Projecting 3D face depth"): "1/6 投影 3D 面部深度",
    ("*", "2/6 Compiling 13-frame SDF (Grayscale)"): "2/6 编译 13 帧 SDF 距离场 (灰度极速)",
    ("*", "2/6 Compiling 13-frame SDF (Dual-RGB)"): "2/6 编译 13 帧 SDF 距离场 (双通道)",
    ("*", "3/6 Smoothing SDF transitions"): "3/6 平滑 SDF 过渡场",
    ("*", "4/6 Baking SDF pixels to UV"): "4/6 烘焙像素至 UV 贴图",
    ("*", "5/6 Inpainting seams & padding edges"): "5/6 嘴洞补齐与边缘外扩",
    ("*", "6/6 Writing 16-bit lossless PNG"): "6/6 导出 16-bit 无损 PNG",
    ("*", "Bake complete"): "烘焙完成",
    ("*", "Starting background bake..."): "正在启动后台烘焙...",
    ("*", "Starting 512px preview bake..."): "正在启动 512px 预览烘焙...",
}

TRANSLATIONS_DICT = {
    "zh_HANS": _ZH_TRANSLATIONS,
    "zh_CN": _ZH_TRANSLATIONS,
}


def get_ui_lang_mode():
    """Return active language override: 'AUTO', 'EN', or 'ZH'."""
    try:
        sc = getattr(bpy.context, "scene", None)
        if sc is not None and hasattr(sc, "afsb_ui_lang"):
            val = getattr(sc, "afsb_ui_lang", "AUTO")
            if val in ("EN", "ZH"):
                return val
    except Exception:
        pass
    try:
        addon = bpy.context.preferences.addons.get(__package__)
        if addon and getattr(addon, "preferences", None):
            val = getattr(addon.preferences, "ui_language", "AUTO")
            if val in ("EN", "ZH"):
                return val
    except Exception:
        pass
    return "AUTO"


def is_zh():
    """Return True when UI should render in Simplified Chinese."""
    mode = get_ui_lang_mode()
    if mode == "EN":
        return False
    if mode == "ZH":
        return True
    try:
        loc = str(getattr(bpy.app.translations, "locale", "") or "").lower()
        return loc.startswith("zh")
    except Exception:
        return False


def tr(en_text, zh_text=None):
    """Translate any static or dynamic UI string consistently without mixed-language leaks."""
    if is_zh():
        if zh_text is not None:
            return zh_text
        return _ZH_TRANSLATIONS.get(("*", en_text), en_text)
    return en_text


def register():
    try:
        bpy.app.translations.register(__package__, TRANSLATIONS_DICT)
    except Exception:
        pass


def unregister():
    try:
        bpy.app.translations.unregister(__package__)
    except Exception:
        pass
