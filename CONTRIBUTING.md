# Contributing to ComfyUI-Anime-Intaglio-Banknote

Thank you for your interest in improving **ComfyUI-Anime-Intaglio-Banknote** (MIT Licensed)!

## Great Ideas for Pull Requests
1. **New Cultural Banknote Layouts** (`compose_vertical_note` / `compose_horizontal_note` in `banknote_intaglio_engine.py`):
   - Ukiyo-e Woodblock Frame / Byzantine Gold Mosaic Icon / Art Nouveau (Mucha-inspired) Floral Arch
   - Double-sided Collector Card Sheet with 3mm print bleed, crop marks & back watermark layer
2. **Custom Vector Foil Security Emblems (~10 lines of code!)**:
   - Search `# --- Community Extension Hook` inside `_draw_foil_motif()` in `banknote_intaglio_engine.py` to add your own geometric seals, crests, flowers, or symbols.
3. **CMYK / Vector Pre-Press Exporter**:
   - Build on top of v2.1's `foil_mask` and `emboss_heightmap` to output CMYK ICC + PDF/SVG spot plates for real cotton-rag specialty printers.
4. **Original Theme JSON Presets**:
   - Drop a new neutral/original theme JSON into `configs/` — `IntaglioBanknoteTheme` picks it up automatically!

## Mandatory Compliance Rule
- All PRs and derivatives must preserve the **fictional collector art print** positioning (`NON-CIRCULATING · COLLECTOR ART EDITION`). **Never** imitate real central banks, national emblems, legal tender symbols, or real currency designs.
