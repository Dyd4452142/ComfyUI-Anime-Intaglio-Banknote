---
name: anime-intaglio-banknote
description: Turn any 2D anime or original character illustration into a 7-ink dual-plate engraved collector banknote (vertical + horizontal + walnut twin-serial desk + 1:1 pixel audit + physical spot-foil/emboss print plates + 3D tilting holographic video) using GPU-accelerated phase-field engraving (`banknote_intaglio_engine.py` / ComfyUI custom nodes).
---

# Anime Intaglio Banknote Skill (v1.0.0 · Open-Source Edition)

This skill guides AI coding agents and creators to run the deterministic GPU/CPU intaglio engraving & 5-cultural-layout banknote pipeline located at `../../banknote_intaglio_engine.py` (or directly inside ComfyUI via `IntaglioBanknoteTheme`, `IntaglioBanknoteComposer`, and `IntaglioAnimatedFoilPreview`).

> **Compliance & Safety**: Strictly for **FICTIONAL / collector art prints** (`NON-CIRCULATING · COLLECTOR ART EDITION`). Never impersonate real central banks, national emblems, or legal tender.

## 5 Cultural Layouts (`--layout`)
- `classic_museum` · `eastern_scroll` · `gothic_cathedral` · `cyber_foil` · `art_deco_1920s`

## Quick CLI Invocation
```bash
python ../../banknote_intaglio_engine.py \
  --plate ./illustration.png --auto-layers \
  --orientation vertical --layout art_deco_1920s \
  --device auto --export-print-channels --animate-foil \
  --theme-config ../../configs/02_art_deco_1925.json \
  --serial DC192501 --output-dir ./outputs
```
