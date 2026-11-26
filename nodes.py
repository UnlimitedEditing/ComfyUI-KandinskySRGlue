"""ComfyUI-KandinskySRGlue: one node that runs Kandinsky ImageSR 2.0 (kandinskylab/Kandinsky-ImageSR-2.0).

Prompt-free one-step image super-resolution, x2 or x4. Wraps the official Diffusers pipeline
(`pip install --no-deps git+https://github.com/kandinskylab/kandinsky-image-sr`), loading weights from
models/kandinsky_image_sr/Kandinsky-ImageSR-2.0 when present (pre-staged by Graydient's concept_mapping) and
falling back to the Hugging Face repo id otherwise.
"""
import os

import numpy as np
import torch

import comfy.model_management as mm
import folder_paths

MODEL_ID = "kandinskylab/Kandinsky-ImageSR-2.0"
_PIPE = {"pipe": None, "src": None}


def _model_source():
    local = os.path.join(folder_paths.models_dir, "kandinsky_image_sr", "Kandinsky-ImageSR-2.0")
    if os.path.isfile(os.path.join(local, "model_index.json")):
        return local
    return MODEL_ID


PKG_ZIP = "https://github.com/kandinskylab/kandinsky-image-sr/archive/6c2405796cf7576b0cffff27acd103d667b91ca8.zip"


def _ensure_package():
    """Safety net: the site's Basics form can wipe requirements.pip, so install the official package on demand."""
    try:
        import kandinsky_image_sr  # noqa: F401
        return
    except ImportError:
        pass
    import subprocess
    import sys
    print("[KandinskySRGlue] kandinsky_image_sr missing, installing it now")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "diffusers==0.41.0", "accelerate", "loguru", "pydantic", "omegaconf"])
    subprocess.check_call([sys.executable, "-m", "pip", "install", PKG_ZIP, "--no-deps"])


def _get_pipe():
    src = _model_source()
    if _PIPE["pipe"] is None or _PIPE["src"] != src:
        _ensure_package()
        from kandinsky_image_sr import KandinskyImageSRPipeline
        pipe = KandinskyImageSRPipeline.from_pretrained(src, dtype=torch.bfloat16)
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
