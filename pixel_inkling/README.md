# Pixel-Inkling Studio (`ft-inkling` + `modal` + `white-circle` + `openrouter` + `lovable`)

Tri-resolution (`32×32`, `64×64`, `128×128`) multimodal programmatic pixel-art post-training for `thinkingmachines/Inkling-2-Mini` built with **White Circle Halo**.

## Why Executable `PixelCanvas` Instead of Row-RLE (`PX1`)?

Our first ablation trained `Inkling-2-Mini` on `20,400` row-RLE (`PX1`) pixel grids: strict validity collapsed to `18.52%` at `64×64` and produced unrecognizable blobs because 1D raster scanlines destroy 2D spatial coherence. Switching to an AST-sandboxed executable **`PixelCanvas`** DSL (`pixel_inkling/canvas.py`) unlocked crisp silhouettes, multi-ramp shading, dithering, and clean scaling all the way to **`128×128`** — while supporting 5 studio modes in a single post-trained model:

1. **Tri-Resolution Sprites & 16-Bit Landscapes (`32×32`, `64×64`, `128×128`)** — from scratch, zero pre-drawn assets.
2. **4-Frame Looping Pixel-Art Animations** (`pixel_inkling/anim_and_edit.py`).
3. **Interactive Natural-Language Sprite Editing** (`base script + edit instruction -> edited script`).
4. **Universal LPC 4-Direction RPG Character Rig + Custom VFX** (`pixel_inkling/lpc_rig.py`, zero-occlusion `<= 4%` gate, 48 credited open-license artists in `pixel_inkling/LPC_ATTRIBUTION.md`).
5. **Multimodal Visual Self-Refinement** (`pixel_inkling/visual_refine.py`) using `Inkling-2-Mini`'s native vision tower (`[Turn-1 PNG] + Turn-1 code -> visual critique + Turn-2 rewrite`).

## Reproducible Evaluation (Clean Halo Checkout, Zero Tokens Required)

Inside the stock Halo 1.3.0 Blackwell/Hopper image:

```bash
python -m pixel_inkling.eval_canvas \
  --model thinkingmachines/Inkling-2-Mini \
  --eval_data pixel_inkling/eval_banks/eval_prompts_55.jsonl \
  --seeds 42,43,44 \
  --batch_size 25 \
  --output_dir /tmp/pixel_inkling_eval_base

python -m pixel_inkling.eval_canvas \
  --model thomasjvu/pixel-inkling-v2-mini \
  --eval_data pixel_inkling/eval_banks/eval_prompts_55.jsonl \
  --seeds 42,43,44 \
  --batch_size 25 \
  --output_dir /tmp/pixel_inkling_eval_final
```

## Full End-to-End Halo + Modal + White Circle Pipeline

1. **Provision White Circle Policies (Halo native policy API):**
   ```bash
   modal run pixel_inkling/modal_canvas_app.py::setup_whitecircle_policies
   ```
2. **Synthesize & Verify Datasets (`2,694` text rows + `224` VLM self-refinement pairs):**
   - `pixel_inkling/canvas_synth.py` (OpenRouter 4-model ensemble for `32×32`/`64×64`)
   - `pixel_inkling/anim_and_edit.py`, `pixel_inkling/synth_128_and_luna.py`, `pixel_inkling/lpc_rig.py`, `pixel_inkling/visual_refine.py`
3. **Halo Multi-Stage Post-Training on Modal `1× B200`:**
   - Stage-1A Packed LoRA SFT: `scripts/training/sft.py pixel_inkling/configs/inkling2_mini_canvas_sft.yaml`
   - Stage-1B Studio Polish + LPC Rig + `128×128` Tri-Res Continuation SFT
   - Stage-1C Halo Native SFT-VLM (`packing: false`): `scripts/training/sft.py pixel_inkling/configs/inkling2_mini_vlm_refine_sft.yaml`
   - Stage-2 Halo Offline GRPO (DAPO + KL + White Circle + CLIP + Craft):
     ```bash
     modal run pixel_inkling/modal_canvas_app.py::sample_offline_grpo --whitecircle-weight 0.25
     modal run pixel_inkling/modal_canvas_app.py::train_offline_grpo
     modal run pixel_inkling/modal_canvas_app.py::merge_lora \
       --base-model /mnt/halo/checkpoints/inkling2-mini-studio-vlm-merged \
       --adapter-path /mnt/halo/checkpoints/inkling2-mini-canvas-offline-grpo \
       --output-dir /mnt/halo/checkpoints/pixel-inkling-v2-final
     ```
4. **Live Studio API on Modal:**
   ```bash
   modal deploy pixel_inkling/modal_serve.py
   ```
5. **CPU Tests (inside Halo image):**
   ```bash
   pytest -q pixel_inkling/tests
   ```
