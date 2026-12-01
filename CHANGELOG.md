# Changelog

All notable changes to **ComfyUI-Anime-Intaglio-Banknote** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html):
- **`PATCH` (`1.0.x`)**: Backwards-compatible bug fixes, typography/layout polish, and stability patches.
- **`MINOR` (`1.x.0`)**: New cultural banknote layouts, new vector foil medallions, new optional node widgets/outputs.
- **`MAJOR` (`x.0.0`)**: Breaking changes to ComfyUI node signatures, output ordering, or CLI flags.

---

## [1.0.0] - 2026-12-01

### Added
- **3 ComfyUI Custom Nodes** (zero extra pip dependencies beyond standard ComfyUI):
  - `IntaglioBanknoteTheme`: 8 original neutral museum theme presets, 5 cultural layouts, 13 vector security medallions, and custom title/serial controls.
  - `IntaglioBanknoteComposer`: 7-ink dual-plate copperplate engraving engine with `batch_size > 1` auto-serial increment, automatic VRAM flush + CUDA OOM CPU fallback, bypassed-RGB preprocessor guard, and 6 outputs (twin serial flat notes, walnut desk pair, 1:1 native pixel audit, physical `foil_mask`, and `emboss_heightmap`).
  - `IntaglioAnimatedFoilPreview`: GPU-accelerated 3D tilting & optical diffraction hologram sweep animator exporting `960px @ 30fps` H.264 MP4, jitter-free `25fps` two-pass `ffmpeg` palettegen GIF, and ComfyUI `IMAGE` frame batch.
- **PyTorch CUDA 4-Level Multigrid Complex Stripe Solver**: `4.66×` core engraving speedup (`13.05s` CPU → `2.80s` CUDA, `< 250 MB` VRAM) with automatic pure-CPU zero-VRAM fallback.
- **5 Cultural Banknote Layout Templates** (vertical + horizontal): `classic_museum`, `eastern_scroll`, `gothic_cathedral`, `cyber_foil`, and `art_deco_1920s`.
- **4 Model-Agnostic ComfyUI Workflows** (`00` full one-click, `01` 12GB+ 2.5D extractors, `02` 8GB lite extractors, `03` zero-dependency minimal single-image).
- **Single-Source `__version__`** in `__init__.py` & `banknote_intaglio_engine.py`, synchronized with `pyproject.toml`.
- **Bilingual Documentation** (`README.md` English + `README_CN.md` Simplified Chinese) and cross-agent Skill (`skill/anime-intaglio-banknote/SKILL.md`).
