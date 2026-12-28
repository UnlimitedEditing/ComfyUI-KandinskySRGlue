# ComfyUI-KandinskySRGlue

Single node, **Kandinsky ImageSR 2.0 Upscale**, wrapping the official
[Kandinsky-ImageSR-2.0](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0) Diffusers pipeline (MIT).
Prompt-free one-step image super-resolution, x2 or x4, `creativity` 0-8.

Install: `pip install "diffusers>=0.43" accelerate`. The official `kandinsky_image_sr` package (MIT, commit `6c24057`) is
bundled unmodified in `vendor/`: its own metadata pins `huggingface-hub<2`, which conflicts with current transformers 5.x.
Weights (~10.4 GB) go in `ComfyUI/models/kandinsky_image_sr/Kandinsky-ImageSR-2.0-7d5b5ed/` (HF repo at revision `7d5b5ed`, not `main`);
if absent the node downloads them from the Hub on first use.
