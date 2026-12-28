"""ComfyUI-KandinskySRGlue: one node that runs Kandinsky ImageSR 2.0 (kandinskylab/Kandinsky-ImageSR-2.0).

Prompt-free one-step image super-resolution, x2 or x4. Wraps the official Diffusers pipeline
(bundled in vendor/, from kandinskylab/kandinsky-image-sr @ 6c24057, MIT), loading weights from
models/kandinsky_image_sr/Kandinsky-ImageSR-2.0-7d5b5ed when present (pre-staged by Graydient's concept_mapping) and
falling back to the same pinned Hugging Face revision otherwise.
"""
import os

import numpy as np
import torch

import comfy.model_management as mm
import folder_paths

MODEL_ID = "kandinskylab/Kandinsky-ImageSR-2.0"
# Pinned: upstream replaced config + weights on main (2026-11-28, 26 timesteps, single file), which the package
# version below cannot load. The folder name carries the revision so files of two revisions never mix.
MODEL_REVISION = "7d5b5ed7def0b45b98f398c0b295a6b1658863db"
LOCAL_DIR = "Kandinsky-ImageSR-2.0-7d5b5ed"
_PIPE = {"pipe": None, "src": None}


def _model_source():
    local = os.path.join(folder_paths.models_dir, "kandinsky_image_sr", LOCAL_DIR)
    if os.path.isfile(os.path.join(local, "model_index.json")):
        return local
    return MODEL_ID


def _ensure_package():
    """Use the bundled kandinsky_image_sr (see README), and install its two real dependencies if the platform's
    pip step skipped them. diffusers must be >=0.43: 0.41 forces huggingface-hub<2, which breaks transformers 5.x."""
    import importlib.util
    import subprocess
    import sys
    vendor = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor")
    if vendor not in sys.path:
        sys.path.insert(0, vendor)
    missing = [spec for mod, spec in (("diffusers", "diffusers==0.43.0"), ("accelerate", "accelerate"))
               if importlib.util.find_spec(mod) is None]
    if missing:
        print(f"[KandinskySRGlue] installing missing packages: {missing}")
        subprocess.check_call([sys.executable, "-m", "pip", "install", *missing])
        importlib.invalidate_caches()


def _get_pipe():
    src = _model_source()
    if _PIPE["pipe"] is None or _PIPE["src"] != src:
        _ensure_package()
        from kandinsky_image_sr import KandinskyImageSRPipeline
        kw = {"revision": MODEL_REVISION} if src == MODEL_ID else {}
        print(f"[KandinskySRGlue] loading weights from {src} {kw or ''}")
        pipe = KandinskyImageSRPipeline.from_pretrained(src, dtype=torch.bfloat16, **kw)
        _PIPE["pipe"], _PIPE["src"] = pipe, src
    return _PIPE["pipe"]


class KandinskyImageSRUpscale:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE",),
            "upscale_factor": ("INT", {"default": 4, "min": 2, "max": 4, "step": 1,
                                       "tooltip": "2 or 4 (3 is treated as 4)"}),
            "creativity": ("INT", {"default": 4, "min": 0, "max": 8, "step": 1,
                                   "tooltip": "0 = most faithful, 8 = most invented detail; 4 = model default"}),
            "overlap": ("FLOAT", {"default": 0.25, "min": 0.0, "max": 0.75, "step": 0.05}),
            "tile_batch_size": ("INT", {"default": 1, "min": 1, "max": 8, "step": 1}),
        }}

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "run"
    CATEGORY = "image/upscaling"

    def run(self, image, upscale_factor, creativity, overlap, tile_batch_size):
        factor = 2 if int(upscale_factor) <= 2 else 4
        device = mm.get_torch_device()
        pipe = _get_pipe().to(device)
        outs = []
        try:
            for i in range(image.shape[0]):
                arr = (image[i, :, :, :3].clamp(0, 1).cpu().numpy() * 255.0).round().astype(np.uint8)
                with torch.inference_mode():
                    res = pipe(arr, upscale_factor=factor, creativity=int(creativity), overlap=float(overlap),
                               tile_batch_size=int(tile_batch_size), output_type="np")
                out = res.images
                out = torch.from_numpy(np.asarray(out)).float().clamp(0, 1)
                outs.append(out[0] if out.ndim == 4 else out)
        finally:
            # free VRAM for whatever runs next; weights stay cached in system RAM
            pipe.to("cpu")
            mm.soft_empty_cache()
        return (torch.stack(outs, 0),)


NODE_CLASS_MAPPINGS = {"KandinskyImageSRUpscale": KandinskyImageSRUpscale}
NODE_DISPLAY_NAME_MAPPINGS = {"KandinskyImageSRUpscale": "Kandinsky ImageSR 2.0 Upscale"}
