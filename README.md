# ComfyUI-Anime-Intaglio-Banknote

<p align="center">
  <b>English</b> | <a href="README_CN.md">简体中文</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/License-MIT-green.svg" alt="MIT License" />
  <img src="https://img.shields.io/badge/ComfyUI-Custom%20Nodes-blue.svg" alt="ComfyUI Custom Nodes" />
  <img src="https://img.shields.io/badge/PyTorch%20CUDA-4.66x%20Speedup%20%3C250MB-orange.svg" alt="GPU Accelerated" />
  <img src="https://img.shields.io/badge/Layouts-5%20Cultural%20Templates-purple.svg" alt="5 Cultural Layouts" />
</p>

> **Turn any 2D anime or original illustration into a museum-grade 7-ink dual-plate engraved collector banknote — right inside ComfyUI or CLI — with 0 garbled text, 0 broken guilloché, physical print spot plates, and a 3D tilting holographic foil video!**

Why can you wire this node directly after any diffusion model (`VAEDecode` from Flux / Krea-2 / SDXL / Anime models) and get **100% deterministic, razor-sharp typography & security engraving**?
Because diffusion only paints the character illustration it excels at — while the entire banknote stylization, complex phase-field copperplate hatching, guilloché rosettes, vector typography, spot-foil masks, and 3D holographic lighting are computed by a **deterministic PyTorch CUDA graphics engine** (`< 250 MB` VRAM, automatic 0-VRAM CPU fallback).

---

## Highlights (v1.0.0)

1. **3 Plug-and-Play ComfyUI Nodes** (zero extra pip packages beyond standard ComfyUI):
   - `IntaglioBanknoteTheme`: Choose from 8 built-in themes, **5 cultural layouts**, 13 vector security medallions, and custom titles/serials.
   - `IntaglioBanknoteComposer`: Hardened GPU-accelerated 7-ink intaglio composer (`< 250 MB` VRAM, auto `soft_empty_cache()` + OOM CPU fallback, `batch_size > 1` auto-serial increment, bypassed-RGB self-healing guard) emitting **6 outputs**: flat twin serial notes, walnut desk pair, 1:1 native pixel audit, **Spot Hot-Foil Mask**, and **Intaglio Emboss Heightmap**.
   - `IntaglioAnimatedFoilPreview`: GPU 3D perspective tilt + Blinn-Phong engraved-relief specular + optical diffraction rainbow hologram sweep (`960px @ 30fps` H.264 MP4 + `720px @ 25fps` jitter-free `ffmpeg` palettegen GIF + ComfyUI `IMAGE` batch in **~3.4s**!).
2. **PyTorch CUDA 4-Level Multigrid Complex Stripe Solver**: Cuts core engraving (`1152×1620`) from `13.05s` CPU down to **`2.80s` CUDA (`4.66×` speedup)** with identical 1:1 museum quality (based on Ostromoukhov SIGGRAPH '99, Hertzmann-Zorin SIGGRAPH '00, Zander EG '04, and Knöppel-Crane SIGGRAPH '15).
3. **5 Distinct Cultural Banknote Layouts** (Vertical + Horizontal):
   - `classic_museum` — Classic museum dual-plate (guilloché + iridescent ribbon + engraved `BodoniModa` denomination)
   - `eastern_scroll` — 24K gold-flecked antique Xuan-silk paper + Ming key-fret frame + vertical CJK calligraphy + carved vermilion seal
   - `gothic_cathedral` — Pointed Gothic ogive arch + 12-fold cathedral rose window + symmetrical twin foil pilasters
   - `cyber_foil` — Titanium-pearl polymer substrate + UV fluorescent fibers + electric holographic ribbon + geometric diffraction matrix
   - `art_deco_1920s` — 1920s gilded champagne chevron rag + obsidian-gold ziggurat frame + radiant Gatsby sunburst crowns

---

## Visual Showcase

### Single-Graph Live ComfyUI End-to-End Pipeline (Diffusion → 2.5D → Art Deco 1920s + Physical Print Plates)
![Live End-to-End Pipeline Proof](examples/live_e2e_pipeline_proof.jpg)

### 3D Tilting Holographic Foil & Emboss Relief Sweep (30fps MP4 / 25fps GIF)
> Watch the full HD animated previews attached to the [v1.0.0 Release](https://github.com/Dyd4452142/ComfyUI-Anime-Intaglio-Banknote/releases/tag/v1.0.0): [Vertical 25fps HD GIF](https://github.com/Dyd4452142/ComfyUI-Anime-Intaglio-Banknote/releases/download/v1.0.0/artdeco_vertical_3d_foil_25fps.gif) · [Horizontal 25fps HD GIF](https://github.com/Dyd4452142/ComfyUI-Anime-Intaglio-Banknote/releases/download/v1.0.0/artdeco_horizontal_3d_foil_25fps.gif) · [30fps MP4](https://github.com/Dyd4452142/ComfyUI-Anime-Intaglio-Banknote/releases/download/v1.0.0/artdeco_vertical_3d_foil_30fps.mp4)

![3D Holographic Foil Video Storyboard](examples/3d_foil_video_storyboard.jpg)

### All 5 Cultural Layouts (Matched Vertical + Horizontal Pairs)
![Five Cultural Layouts Master Wall](examples/five_cultural_layouts_wall.jpg)

---

## Installation

### Option A · ComfyUI Custom Node (Recommended — 1 Command)
```bash
cd ComfyUI/custom_nodes
git clone https://github.com/Dyd4452142/ComfyUI-Anime-Intaglio-Banknote.git
# Restart ComfyUI — no extra pip packages required!
```
Drag any workflow from `workflows/` directly into ComfyUI:
- `workflows/00_one_click_5layouts_and_3d_foil.json` — Full 2.5D (`BiRefNet + DepthAnythingV2 + LineArt`) → 5 Layouts → Spot Print Plates → 3D Holographic MP4/GIF.
- `workflows/03_zero_vram_single_image_minimal.json` — **Zero external custom nodes required!** Drop any image into `LoadImage` and click Queue.

### Option B · Standalone Python CLI (No ComfyUI Required)
```bash
pip install -r requirements.txt  # Install CUDA PyTorch for 4.66x GPU acceleration

# Single-image quick start (0-VRAM auto-layers fallback) + 3D holographic video + print plates
python banknote_intaglio_engine.py \
  --plate ./my_illustration.png --auto-layers \
  --orientation vertical --layout art_deco_1920s \
  --device auto --export-print-channels --animate-foil \
  --theme-config ./configs/02_art_deco_1925.json \
  --serial DC192501 --output-dir ./outputs
```

---

## Hardware & VRAM Compatibility (0 GB CPU → 96 GB GPU)

| Hardware Tier | 2.5D Layer Extraction | Intaglio & 3D Foil Engine |
| :--- | :--- | :--- |
| **0 GB / CPU / MacBook** | Use `workflows/03_zero_vram_single_image_minimal.json` or CLI `--auto-layers` | `device=cpu`, `quality=fast` (~8s) or `standard` |
| **8 GB Laptop (RTX 4050/4060)** | `workflows/02_extract_25d_layers_8gb_lite.json` (`DepthV2-Small`, `<4.5 GB`) | `device=auto` (`<250 MB` VRAM, auto OOM CPU fallback) |
| **12–16 GB (RTX 4070Ti / 4080)** | `workflows/01_extract_25d_layers_12gb_plus.json` (`DepthV2-Large`, 1280px) | `device=auto`, `quality=standard` + 30fps 3D Foil Video |
| **24–96 GB (RTX 4090 / PRO 6000)** | Pull `1536–2048px` extractors | `device=cuda`, `quality=ultra`, CLI `--print-300dpi --export-print-channels` |

---

## Compliance, Licenses & Disclaimers

- **Strictly Fictional Collector Art**: This software is solely for creating **fictional anime / original commemorative art prints** (`NON-CIRCULATING · COLLECTOR ART EDITION`). **Do not** impersonate real central banks, national emblems, legal tender symbols, or circulating currency layouts.
- **Non-Commercial Showcase Disclaimer**: Any fan-art characters appearing in `examples/` are shown purely as non-commercial artistic layout demonstrations and have no official affiliation with any respective rights holders.
- **Open-Source Licenses**: Code is released under the [MIT License](LICENSE). Bundled fonts (`BodoniModa`, `Cinzel`, `GentiumBookPlus`, `KaiseiTokumin`) are licensed under [SIL OFL 1.1](assets/fonts/FONTS_LICENSE_OFL.txt).

- **Versioning**: Follows [Semantic Versioning (SemVer)](https://semver.org/) — see [CHANGELOG.md](CHANGELOG.md) for release history (`MAJOR.MINOR.PATCH`).

Contributions, new cultural templates, and custom vector foil emblems are warmly welcome — see [CONTRIBUTING.md](CONTRIBUTING.md)!
