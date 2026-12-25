<div align="center">

# Anime Face SDF Baker · 通用面部 SDF 工具箱 `v1.1.0`

**零外部依赖的 Blender 二次元角色 16-bit 面部 SDF 自动烘焙与实时光影扩展**  
**Zero-dependency 16-bit Anime Face SDF Auto-Baker & Real-Time Lighting Extension for Blender**

![Blender](https://img.shields.io/badge/Blender-4.2%20~%205.3%2B-orange?logo=blender&logoColor=white)
![Version](https://img.shields.io/badge/Version-v1.1.0-blue)
![Size](https://img.shields.io/badge/安装包体积-仅%20100%20KB-brightgreen)
![License](https://img.shields.io/badge/License-GPL--3.0--or--later-lightgrey)
![Language](https://img.shields.io/badge/UI-中文%20%2F%20English%20自动切换-blueviolet)

<br>

![Anime Face SDF Baker v1.1.0 Before/After & 360° Lighting](./docs/featured_v110.png)

### 👉 [点击前往 Releases 下载最新版安装包 (`anime_face_sdf_baker-1.1.0.zip`)](https://github.com/Timeless0720/Universal-Face-SDF/releases)

</div>

> ⚠️ **下载必看**：请务必在右侧 **[Releases](https://github.com/Timeless0720/Universal-Face-SDF/releases)** 页面下载 **`anime_face_sdf_baker-1.1.0.zip`** 直接安装（**无需解压**，Blender 4.2+ 直接把 `.zip` 拖进 Blender 窗口即可一键安装！）。**不要**点击绿色的 `Code -> Download ZIP`。

---

## 🎉 v1.1.0 重大更新亮点

![Blender 5.3 UI & Viewport Interactive Editing](./docs/preview_ui_v110.png)

1. **⌨️ 全面适配 Blender 原生快捷键（`G / R / S / Alt+R`）**
   - 在「视口拖调」模式下支持原生 **`G`**（移动五官）、**`R`**（原位刚体对称旋转眼角倒三角，不拉伸不变形）、**`S`**（缩放当前悬停或最近操作的五官）、**`Alt+R`**（重置全部并支持 `Ctrl+Z` 撤回）。
   - 变换过程中左键/`Enter`/`Space` 确认，右键/`ESC` 取消本次变换而不退出拖调；**滚轮彻底归还给 Blender 原生镜头缩放**，凑近微调细节再也不怕误触！
2. **🎯 Blender 5.3 清晰 2D 圆点角点手柄 & 严丝合缝贴合圆角**
   - 修复 Blender 5.3 Vulkan/OpenGL Core 下手捏角点退化为 1px 看不见的问题，改用 2D 实心带描边圆点绘制，并且 6 个角点精准落在三次贝塞尔圆角曲线上。
3. **🛡️ 防手滑自动备份 + 一键「恢复 (Restore)」**
   - 每次点击「重置」、512px 预览或正式烘焙前自动将当前微调参数备份进 `.blend` 场景中；点错重置随时点旁边的 **「恢复」** 按钮一键找回（再次点击可在两组参数间来回对比）。
4. **🔒 「视口拖调」只读保护，彻底防阴影跳变**
   - 打开视口拖调时严格只读，不再改写网格已有 `SDF_UV` 层，旋转头部或重复打开拖调都不会导致现有阴影错位。
5. **👄 唇影调节范围大幅放宽（`-8% ~ +12%`）**
   - 针对 Q 版、大头及高嘴位角色大幅放宽下唇阴影上下可调上限，各种画风脸型都能精准落位。
6. **⚡ 独立轻量纯 NumPy 后台烘焙进程**
   - 后台烘焙改用 Blender 内嵌 Python 独立运行纯 NumPy 引擎，不再嵌套启动第二个 Blender，内存占用更低、启动更快、视口全程零卡顿。
7. **🌐 100% 中英双语 UI + Blender 4.2~5.3+ 官方扩展规范**
   - 内置 `blender_manifest.toml`，支持直接拖拽 `.zip` 进 Blender 窗口安装；面板底部支持 `Auto / EN / 中文` 一键切换语言。

---

## 🖼️ 两种 16-bit 输出格式区别（必看）

| 格式 | 适用场景 | 能否脱离本插件单独使用？ |
| :--- | :--- | :--- |
| **双通道彩色 (默认)** | 免改原 UV，通吃大合图、偏心 UV 与非对称脸 | ❌ **不可直接塞进普通单通道节点**，须搭配本插件自动生成的 **`AnimeFaceSDF`** 节点组使用（老手可直接拉出 `亮部遮罩` 接入自定义着色器） |
| **通用灰度 (单通道)** | 标准黑底左暗右亮单通道黑白灰度图 | ✅ **可完全脱离本插件单独使用**，直接兼容外部三渲二着色器、Unity / UE / VRChat 等引擎 |

---

## ⌨️ 视口拖调快捷键速查

| 按键 | 功能 |
| :--- | :--- |
| **左键拖拽 / `G`** | 移动眼角倒三角 / 水滴鼻影 / 下唇阴影（角点模式下捏单个角点） |
| **`R`** | 原位对称旋转眼角倒三角 |
| **`S`** | 缩放当前悬停或最近选中的五官阴影（`60% ~ 150%`） |
| **`Tab`** | 一键切换「整体拖调」 ↔ 「手捏倒三角角点」 |
| **`←` / `→`** | 实时旋转太阳光角度检查真实阴影 |
| **`P`** | 512px 极速上脸预览（约 5 秒，不退出拖调模式） |
| **`Alt+R`** | 重置全部五官参数（自动备份，支持 `Ctrl+Z` 撤销或点面板「恢复」） |
| **`Ctrl+Z` / `Ctrl+Y`** | 多步撤销 / 重做 |
| **`Enter` / `ESC`** | 立即正式烘焙 / 退出拖调 |

---

## 🚀 10 秒安装与使用步骤

1. 前往 **[Releases](https://github.com/Timeless0720/Universal-Face-SDF/releases)** 下载 **`anime_face_sdf_baker-1.1.0.zip`**（**无需解压**）。
2. **安装（二选一）**：
   - **最简单（Blender 4.2+）**：直接把 `anime_face_sdf_baker-1.1.0.zip` **拖进 Blender 窗口** → 点确定即可！
   - **传统方式**：`编辑` → `偏好设置` → `插件` → 右上角下拉选择 **`从磁盘安装...`** → 选中压缩包并勾选启用。
   > 若之前安装过旧版 `Universal Face SDF v1.0.0`，建议先在插件列表里取消勾选/卸载旧版再装 v1.1.0，避免右侧边栏同时出现两个标签页。
3. 在 3D 视图按 **`N`** 键打开右侧 **`面部 SDF` / `Face SDF`** 面板。
4. 点击 **① 一键绑定头骨与太阳光** → 点击 **② 一键烘焙**（需要微调时点 **视口拖调**）。
5. 选中场景中的 `SDF_太阳光`，按 **`R` + `Z`** 即可 360° 实时旋转二次元面部光影！

---

## 📜 演示模型致谢 (Demo Model Credit)

- 本项目封面、演示视频及界面展示图中使用的二次元角色演示模型，采用 **腱鞘炎の人 (Kensyouen)** 大佬开源分享的 **["Just a girl"](https://sketchfab.com/3d-models/just-a-girl-b2359160a4f54e76b5ae427a55d9594d)**，遵循 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 知识共享署名协议（仅为了直观展示实时 SDF 光影效果而去除了原贴图中的手绘固定阴影，特别感谢大佬的开源分享）。

---

## 🤝 反馈与支持

- 遇到任何问题或想要新功能，欢迎提交 [Issue](https://github.com/Timeless0720/Universal-Face-SDF/issues) 或在 B 站评论区留言！
- 如果这个插件帮到了你，欢迎点一颗免费的 **⭐ Star** 支持！
