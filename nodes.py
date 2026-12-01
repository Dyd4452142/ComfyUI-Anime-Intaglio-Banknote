"""ComfyUI Custom Nodes for 7-Ink Dual-Plate Anime Intaglio Banknotes (v1.0.0 · GPU + 5 Cultural Layouts + Print Channels + 3D Foil Video).

Drag-and-drop nodes:
  1. IntaglioBanknoteTheme       — Pick 1 of 8 built-in themes, 5 cultural layouts, 11 gold-foil medallions & custom titles
  2. IntaglioBanknoteComposer    — Hardened GPU-accelerated (CUDA/CPU auto, OOM fallback, batch_size>1, bypass RGB guard)
                                   7-ink intaglio engraving + walnut twin desk + 1:1 audit + physical print spot plates!
  3. IntaglioAnimatedFoilPreview — GPU 3D tilting & iridescent diffraction hologram sweep preview (IMAGE batch + MP4 / GIF)
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image

from . import banknote_intaglio_engine as eng

NODE_DIR = Path(__file__).resolve().parent
CONFIGS_DIR = NODE_DIR / "configs"
FONTS_DIR = NODE_DIR / "assets" / "fonts"


def _list_theme_presets() -> list[str]:
    if CONFIGS_DIR.exists():
        stems = sorted(p.stem for p in CONFIGS_DIR.glob("*.json"))
        if stems:
            return stems
    return ["default_classic"]


def _pil_to_comfy_image(im: Image.Image) -> torch.Tensor:
    arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0)  # (1, H, W, 3)


def _comfy_image_slice_to_u8(tensor: torch.Tensor, idx: int = 0) -> np.ndarray:
    b_idx = min(idx, int(tensor.shape[0]) - 1)
    arr = tensor[b_idx].detach().cpu().numpy()
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    elif arr.shape[-1] == 4:
        arr = arr[..., :3]
    return np.clip(arr * 255.0, 0, 255).astype(np.uint8)


def _comfy_mask_slice_to_f32(tensor: torch.Tensor, idx: int = 0) -> np.ndarray:
    b_idx = min(idx, int(tensor.shape[0]) - 1)
    arr = tensor[b_idx].detach().cpu().numpy().astype(np.float32)
    if arr.ndim == 3:
        arr = arr[..., 0] if arr.shape[-1] == 1 else arr.mean(axis=-1)
    return np.clip(arr, 0.0, 1.0)


def _soft_free_comfy_vram() -> None:
    """Ask ComfyUI model_management to flush cached VRAM before running our CUDA phase-field solver
    so wiring directly after Krea-2 / Flux / SDXL VAEDecode on 8GB-12GB GPUs never hits OOM."""
    try:
        import comfy.model_management as mm  # type: ignore

        mm.soft_empty_cache()
    except Exception:
        pass
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass


def _is_bypassed_rgb_layer(layer_u8: np.ndarray, ref_rgb_u8: np.ndarray, name: str) -> bool:
    """Detect if a user accidentally pressed 'Bypass' on DepthAnythingV2/LineArt in ComfyUI,
    which forwards the raw RGB illustration straight into a grayscale depth/lineart slot."""
    if layer_u8.ndim == 3 and layer_u8.shape[-1] >= 3:
        spread = float(np.mean(layer_u8.max(axis=-1).astype(np.float32) - layer_u8.min(axis=-1).astype(np.float32)))
        if spread > 12.0:
            print(
                f"  [IntaglioBanknote] Detected chromatic RGB input on `{name}` (likely a bypassed preprocessor); "
                f"ignoring bypassed color image and auto-synthesizing clean `{name}` instead!",
                flush=True,
            )
            return True
    try:
        ref_cmp = ref_rgb_u8
        if ref_cmp.shape[:2] != layer_u8.shape[:2]:
            ref_cmp = cv2.resize(ref_cmp, (layer_u8.shape[1], layer_u8.shape[0]), interpolation=cv2.INTER_AREA)
        mae = float(np.mean(np.abs(layer_u8.astype(np.float32) - ref_cmp.astype(np.float32))))
        if mae < 6.0:
            print(
                f"  [IntaglioBanknote] `{name}` matches raw RGB plate (MAE={mae:.1f}, bypassed node); "
                f"auto-synthesizing clean `{name}` instead!",
                flush=True,
            )
            return True
    except Exception:
        pass
    return False


def _find_comfy_face_yolo() -> str | None:
    try:
        import folder_paths  # type: ignore

        cand = Path(folder_paths.models_dir) / "ultralytics" / "bbox" / "face_yolov8m.pt"
        if cand.exists():
            return str(cand)
    except Exception:
        pass
    for guess in [
        NODE_DIR.parent.parent / "models" / "ultralytics" / "bbox" / "face_yolov8m.pt",
        NODE_DIR / "models" / "face_yolov8m.pt",
    ]:
        if guess.exists():
            return str(guess)
    return None


def _get_comfy_output_dir() -> Path:
    try:
        import folder_paths  # type: ignore

        return Path(folder_paths.get_output_directory())
    except Exception:
        return NODE_DIR.parent.parent / "output"


class IntaglioBanknoteTheme:
    """Configure preset theme, 5 cultural banknote layouts, custom gold-foil medallions, and ticket copy."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        presets = _list_theme_presets()
        motifs = ["from_preset"] + list(eng.FOIL_MOTIFS)
        return {
            "required": {
                "preset": (presets, {"default": presets[0]}),
                "layout_style": (list(eng.LAYOUT_STYLES), {"default": "classic_museum"}),
                "foil_motif_1": (motifs, {"default": "from_preset"}),
                "foil_motif_2": (motifs, {"default": "from_preset"}),
                "serial": ("STRING", {"default": "ART00001", "multiline": False}),
                "denomination": ("STRING", {"default": "100", "multiline": False}),
                "year": ("STRING", {"default": "2027", "multiline": False}),
                "press": ("STRING", {"default": "COLLECTOR PRESS", "multiline": False}),
            },
            "optional": {
                "title_1": ("STRING", {"default": "", "multiline": False}),
                "title_2": ("STRING", {"default": "", "multiline": False}),
                "cjk_title": ("STRING", {"default": "", "multiline": False}),
            },
        }

    RETURN_TYPES = ("BANKNOTE_THEME",)
    RETURN_NAMES = ("theme",)
    FUNCTION = "build_theme"
    CATEGORY = "Intaglio Banknote"

    def build_theme(
        self,
        preset: str,
        layout_style: str,
        foil_motif_1: str,
        foil_motif_2: str,
        serial: str,
        denomination: str,
        year: str,
        press: str,
        title_1: str = "",
        title_2: str = "",
        cjk_title: str = "",
    ) -> tuple[dict[str, Any]]:
        th = json.loads(json.dumps(eng.DEFAULT_THEME))
        cfg_p = CONFIGS_DIR / f"{preset}.json"
        if cfg_p.exists():
            th.update(json.loads(cfg_p.read_text(encoding="utf-8")))
        th["_layout_style"] = layout_style
        th["_serial"] = serial.strip() or "ART00001"
        if denomination.strip():
            th["denomination"] = denomination.strip()
        if year.strip():
            th["year"] = year.strip()
        if press.strip():
            th["press"] = press.strip()
        if foil_motif_1 != "from_preset":
            th["foil_motifs"][0] = foil_motif_1
        if foil_motif_2 != "from_preset":
            th["foil_motifs"][1] = foil_motif_2
        if title_1.strip():
            th["title_1"] = title_1.strip()
        if title_2.strip():
            th["title_2"] = title_2.strip()
        if cjk_title.strip():
            th["cjk_title"] = cjk_title.strip()
            th["cjk_title_v"] = cjk_title.strip()
            th["cjk_title_h"] = cjk_title.strip()
            th["cjk_short"] = cjk_title.strip()
        return (th,)


class IntaglioBanknoteComposer:
    """Hardened GPU-accelerated 7-Ink Dual-Plate Anime Intaglio Banknote Composer (v1.0.0 · 5 Layouts + Print Spot Channels)."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "image": ("IMAGE",),
                "orientation": (["vertical", "horizontal"], {"default": "vertical"}),
                "layout_style": (["from_theme"] + list(eng.LAYOUT_STYLES), {"default": "from_theme"}),
                "device": (["auto", "cuda", "cpu"], {"default": "auto"}),
                "quality": (["standard", "fast", "ultra"], {"default": "standard"}),
                "spacing": ("FLOAT", {"default": 6.0, "min": 3.5, "max": 10.0, "step": 0.2}),
                "auto_yolo_face": ("BOOLEAN", {"default": True}),
                "face_box": ("STRING", {"default": "", "multiline": False}),
                "desk_seed": ("INT", {"default": 201, "min": 0, "max": 999999}),
            },
            "optional": {
                "theme": ("BANKNOTE_THEME",),
                "fg_mask": ("MASK",),
                "depth_map": ("IMAGE",),
                "lineart": ("IMAGE",),
            },
        }

    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE", "IMAGE", "IMAGE", "IMAGE")
    RETURN_NAMES = ("note_serial_1", "note_serial_2", "walnut_desk_pair", "audit_1to1", "foil_mask", "emboss_heightmap")
    FUNCTION = "compose"
    CATEGORY = "Intaglio Banknote"

    def compose(
        self,
        image: torch.Tensor,
        orientation: str,
        layout_style: str,
        device: str,
        quality: str,
        spacing: float,
        auto_yolo_face: bool,
        face_box: str,
        desk_seed: int,
        theme: dict[str, Any] | None = None,
        fg_mask: torch.Tensor | None = None,
        depth_map: torch.Tensor | None = None,
        lineart: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if device != "cpu":
            _soft_free_comfy_vram()

        th = json.loads(json.dumps(theme)) if theme is not None else json.loads(json.dumps(eng.DEFAULT_THEME))
        eff_layout = th.get("_layout_style", "classic_museum") if layout_style == "from_theme" else layout_style
        cur_serial = str(th.get("_serial", "ART00001"))
        yolo_p = _find_comfy_face_yolo() if auto_yolo_face else None

        batch_n = int(image.shape[0])
        out_n1, out_n2, out_desk, out_aud, out_foil, out_emb = [], [], [], [], [], []

        for b in range(batch_n):
            rgb_u8 = _comfy_image_slice_to_u8(image, b)
            mask_arr = _comfy_mask_slice_to_f32(fg_mask, b) if fg_mask is not None else None
            depth_arr = _comfy_image_slice_to_u8(depth_map, b) if depth_map is not None else None
            lineart_arr = _comfy_image_slice_to_u8(lineart, b) if lineart is not None else None

            # Guard against accidentally bypassed ComfyUI preprocessors forwarding raw RGB
            if depth_arr is not None and _is_bypassed_rgb_layer(depth_arr, rgb_u8, "depth_map"):
                depth_arr = None
            if lineart_arr is not None and _is_bypassed_rgb_layer(lineart_arr, rgb_u8, "lineart"):
                lineart_arr = None

            n1, n2, desk, aud, foil_m, emb_h = eng.render_banknote_suite_from_arrays(
                rgb_arr=rgb_u8,
                theme=th,
                orientation=orientation,
                layout=eff_layout,
                serial=cur_serial,
                quality=quality,
                device=device,
                spacing=spacing,
                mask_arr=mask_arr,
                depth_arr=depth_arr,
                lineart_arr=lineart_arr,
                face_model_path=yolo_p,
                face_box_str=face_box.strip() or None,
                fonts_dir=str(FONTS_DIR) if FONTS_DIR.exists() else None,
                desk_seed=desk_seed + b,
                return_channels=True,
            )
            out_n1.append(_pil_to_comfy_image(n1))
            out_n2.append(_pil_to_comfy_image(n2))
            out_desk.append(_pil_to_comfy_image(desk))
            out_aud.append(_pil_to_comfy_image(aud))
            out_foil.append(_pil_to_comfy_image(foil_m.convert("RGB")))
            out_emb.append(_pil_to_comfy_image(emb_h.convert("RGB")))
            # Increment by +2 so next batch item gets its own clean consecutive twin pair
            cur_serial = eng._increment_serial(eng._increment_serial(cur_serial))

        return (
            torch.cat(out_n1, dim=0),
            torch.cat(out_n2, dim=0),
            torch.cat(out_desk, dim=0),
            torch.cat(out_aud, dim=0),
            torch.cat(out_foil, dim=0),
            torch.cat(out_emb, dim=0),
        )


class IntaglioAnimatedFoilPreview:
    """GPU-accelerated 3D tilting & diffraction holographic rainbow sweep animator (outputs IMAGE batch + MP4/GIF)."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "note_image": ("IMAGE",),
                "num_frames": ("INT", {"default": 90, "min": 16, "max": 240, "step": 2}),
                "fps": ("INT", {"default": 30, "min": 12, "max": 60, "step": 1}),
                "output_width": ("INT", {"default": 960, "min": 384, "max": 1920, "step": 16}),
                "tilt_deg": ("FLOAT", {"default": 15.0, "min": 4.0, "max": 28.0, "step": 0.5}),
                "hologram_strength": ("FLOAT", {"default": 0.90, "min": 0.0, "max": 1.6, "step": 0.05}),
                "emboss_specular": ("FLOAT", {"default": 0.62, "min": 0.0, "max": 1.6, "step": 0.05}),
                "backdrop": (["dark_walnut", "obsidian_velvet", "champagne_linen"], {"default": "dark_walnut"}),
                "device": (["auto", "cuda", "cpu"], {"default": "auto"}),
                "save_mp4": ("BOOLEAN", {"default": True}),
                "save_gif": ("BOOLEAN", {"default": False}),
                "filename_prefix": ("STRING", {"default": "banknote_3d_foil", "multiline": False}),
            },
            "optional": {
                "foil_mask": ("IMAGE",),
                "emboss_heightmap": ("IMAGE",),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("frames", "media_path")
    OUTPUT_NODE = True
    FUNCTION = "render_preview"
    CATEGORY = "Intaglio Banknote"

    def render_preview(
        self,
        note_image: torch.Tensor,
        num_frames: int,
        fps: int,
        output_width: int,
        tilt_deg: float,
        hologram_strength: float,
        emboss_specular: float,
        backdrop: str,
        device: str,
        save_mp4: bool,
        save_gif: bool,
        filename_prefix: str,
        foil_mask: torch.Tensor | None = None,
        emboss_heightmap: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, str]:
        if device != "cpu":
            _soft_free_comfy_vram()

        note_pil = Image.fromarray(_comfy_image_slice_to_u8(note_image, 0), mode="RGB")
        foil_pil = Image.fromarray(_comfy_image_slice_to_u8(foil_mask, 0), mode="RGB").convert("L") if foil_mask is not None else None
        emb_pil = Image.fromarray(_comfy_image_slice_to_u8(emboss_heightmap, 0), mode="RGB").convert("L") if emboss_heightmap is not None else None

        frames_u8 = eng.render_animated_foil_preview(
            note_rgb=note_pil,
            foil_mask_L=foil_pil,
            emboss_height_L=emb_pil,
            num_frames=num_frames,
            output_width=output_width,
            tilt_deg=tilt_deg,
            hologram_strength=hologram_strength,
            emboss_specular=emboss_specular,
            backdrop=backdrop,
            device=device,
        )

        saved_paths: list[str] = []
        if save_mp4 or save_gif:
            out_dir = _get_comfy_output_dir()
            out_dir.mkdir(parents=True, exist_ok=True)
            ts = time.strftime("%Y%m%d_%H%M%S")
            stem = (filename_prefix.strip() or "banknote_3d_foil").replace("\\", "_").replace("/", "_")
            mp4_p = (out_dir / f"{stem}_{ts}.mp4") if save_mp4 else None
            gif_p = (out_dir / f"{stem}_{ts}.gif") if save_gif else None
            media = eng.export_frames_to_media(frames_u8, mp4_path=mp4_p, gif_path=gif_p, fps=fps)
            saved_paths.extend(media.values())
            print(f"  [IntaglioAnimatedFoilPreview] Exported 3D holographic video -> {media}", flush=True)

        batch_arr = np.stack(frames_u8, axis=0).astype(np.float32) / 255.0
        return (torch.from_numpy(batch_arr), " | ".join(saved_paths))


NODE_CLASS_MAPPINGS = {
    "IntaglioBanknoteTheme": IntaglioBanknoteTheme,
    "IntaglioBanknoteComposer": IntaglioBanknoteComposer,
    "IntaglioAnimatedFoilPreview": IntaglioAnimatedFoilPreview,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "IntaglioBanknoteTheme": "凹印纪念钞 · 主题与五大版式配置 (Banknote Theme)",
    "IntaglioBanknoteComposer": "凹印纪念钞 · GPU极速七色凹印合成器 (Intaglio Composer)",
    "IntaglioAnimatedFoilPreview": "凹印纪念钞 · 3D倾角摇摆全息扫光视频 (3D Foil Preview)",
}
