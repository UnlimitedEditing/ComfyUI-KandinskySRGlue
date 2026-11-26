# ComfyUI-KandinskySRGlue

Single node, **Kandinsky ImageSR 2.0 Upscale**, wrapping the official
[Kandinsky-ImageSR-2.0](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0) Diffusers pipeline (MIT).
Prompt-free one-step image super-resolution, x2 or x4, `creativity` 0-8.

Install: `pip install diffusers>=0.41 accelerate` then
`pip install --no-deps git+https://github.com/kandinskylab/kandinsky-image-sr`.
Weights (~10.4 GB) go in `ComfyUI/models/kandinsky_image_sr/Kandinsky-ImageSR-2.0/` (same layout as the HF repo);
if absent the node downloads them from the Hub on first use.
