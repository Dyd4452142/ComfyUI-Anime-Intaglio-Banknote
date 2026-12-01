# ComfyUI-Anime-Intaglio-Banknote（二次元七色深墨双版凹印纪念券）

<p align="center">
  <a href="README.md">English</a> | <b>简体中文</b>
</p>

> **一句话核心**：在 ComfyUI 里把任意二次元/原创 2D 插画（或直接从扩散模型 `VAEDecode` 拉线）一键变成**博物馆级七色深墨凹印纪念钞**——**0 鬼画符烂字、0 扭曲花纹**，同步输出**平铺连号双钞 + 核桃木实拍 + 1:1 精检 + 实体烫金/击凸专色通道 + 3D 倾角摇摆全息扫光短视频**！

---

## 核心亮点（v1.0.0）

1. **3 枚即装即用的 ComfyUI 原生节点**（零额外 pip 依赖，直接 `git clone` 进 `custom_nodes/` 重启即用）：
   - `IntaglioBanknoteTheme`：内置 8 套原创主题配色、**5 大文化版式**、13 枚矢量防伪箔纹与自定义中英文标题/冠字号；
   - `IntaglioBanknoteComposer`：PyTorch CUDA 加速七色凹印合成器（显存 `< 250 MB`，内置自动清缓存 + OOM 自动回退 CPU + `batch_size > 1` 连号批出 + Bypass 彩图误接自愈），同步吐出 **6 路输出**：连号双钞 + 核桃木实拍 + 1:1 精检 + **实体烫金专色板 (`foil_mask`)** + **凹印击凸高度板 (`emboss_heightmap`)**；
   - `IntaglioAnimatedFoilPreview`：GPU 3D 倾角透视 + 真实浮雕法线 Blinn-Phong 高光 + 衍射彩虹全息扫光（~3.4 秒渲染 `960px @ 30fps` MP4 与 `ffmpeg` 双通道调色板 `25fps` 高清无抖动 GIF！）。
2. **PyTorch CUDA 4 级多网格复相位求解器**：`1152×1620` 核心雕刻从 CPU `13.05s` 提速至 **`2.80s`（`4.66×`）**，1:1 画质与原版高精度 CPU 算法完全对齐。
3. **五大文化版式模板（竖版 + 横版全适配）**：
   - `classic_museum`（经典博物院） · `eastern_scroll`（东方 24K 洒金古卷竖排朱印） · `gothic_cathedral`（哥特尖拱玫瑰窗） · `cyber_foil`（未来高分子赛博防伪券） · `art_deco_1920s`（1920s 鎏金装饰艺术证券版）。

---

## 效果总览

![单图流端到端实证](examples/live_e2e_pipeline_proof.jpg)

> 完整高清 25fps 动图与 30fps 视频见 [v1.0.0 Release 附件](https://github.com/Dyd4452142/ComfyUI-Anime-Intaglio-Banknote/releases/tag/v1.0.0)：[竖版 25fps 高清 GIF](https://github.com/Dyd4452142/ComfyUI-Anime-Intaglio-Banknote/releases/download/v1.0.0/artdeco_vertical_3d_foil_25fps.gif) · [横版 25fps 高清 GIF](https://github.com/Dyd4452142/ComfyUI-Anime-Intaglio-Banknote/releases/download/v1.0.0/artdeco_horizontal_3d_foil_25fps.gif) · [竖版 30fps MP4](https://github.com/Dyd4452142/ComfyUI-Anime-Intaglio-Banknote/releases/download/v1.0.0/artdeco_vertical_3d_foil_30fps.mp4)

![3D 全息扫光关键帧分镜](examples/3d_foil_video_storyboard.jpg)

![五大文化版式总对比墙](examples/five_cultural_layouts_wall.jpg)

---

## 快速安装与使用

### 方式 A · ComfyUI 自定义节点（推荐）
```bash
cd ComfyUI/custom_nodes
git clone https://github.com/Dyd4452142/ComfyUI-Anime-Intaglio-Banknote.git
# 重启 ComfyUI 即可，无需额外安装任何 pip 包！
```
直接拖入 `workflows/` 里的任意工作流：
- `workflows/00_one_click_5layouts_and_3d_foil.json`：完整 2.5D 抽层 + 五大版式 + 双专色板 + 3D 扫光视频；
- `workflows/03_zero_vram_single_image_minimal.json`：**零第三方插件依赖！**只装本仓库就能直接单图出钞（0 显存 CPU 也稳跑）。

### 方式 B · 独立 Python 命令行
```bash
pip install -r requirements.txt
python banknote_intaglio_engine.py \
  --plate ./my_art.png --auto-layers \
  --orientation vertical --layout art_deco_1920s \
  --device auto --export-print-channels --animate-foil \
  --theme-config ./configs/02_art_deco_1925.json \
  --serial DC192501 --output-dir ./outputs
```

---

## 合规与开源声明
- **纯虚构艺术收藏品**：本项目仅用于创作**纯虚构二次元/原创收藏艺术纪念券**（默认印有 `NON-CIRCULATING · COLLECTOR ART EDITION`），严禁仿冒真实央行名称、国徽、法定货币符号或现实流通货币版面。
- **非商业演示声明**：`examples/` 中出现的同人示例角色仅用于非商业艺术排版效果展示，与对应版权方无任何官方关联。
- - **版本规范**：遵循 [语义化版本（SemVer）](https://semver.org/lang/zh-CN/)（`1.0.x` 修复补丁 / `1.x.0` 新增版式与特性 / `2.0.0` 破坏性接口变更），详见 [CHANGELOG.md](CHANGELOG.md)。
- 代码采用 [MIT 协议](LICENSE)开源，内置字体采用 [SIL OFL 1.1](assets/fonts/FONTS_LICENSE_OFL.txt) 开源协议，欢迎 PR 贡献新版式与矢量徽章（详见 [CONTRIBUTING.md](CONTRIBUTING.md)）。
