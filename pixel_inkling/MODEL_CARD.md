---
license: apache-2.0
base_model: thinkingmachines/Inkling-2-Mini
library_name: transformers
pipeline_tag: image-text-to-text
tags:
  - halo-competition
  - white-circle
  - inkling-2-mini
  - pixel-art
  - sft
  - vlm
  - offline-grpo
---

# Pixel-Inkling v4

**Created for the White Circle Halo Competition (`ft-inkling` track).**

`thomasjvu/pixel-inkling-v4-mini` is `thinkingmachines/Inkling-2-Mini` post-trained with Halo to draw pixel art by writing `PixelCanvas` programs, a small sandboxed Python drawing language (`pixel_inkling/canvas.py`). The program runs and produces the picture, so one model covers 32, 64 and 128 px characters and landscapes and 4-frame animations. v4 continues from our v2 model (`thomasjvu/pixel-inkling-v2-mini`). The weights here are the three v4 LoRA adapters merged into v2.

The public app shows saved outputs from the test runs: https://pixel-inkling-playground.lovable.app

## Results

Test prompts that do not overlap the training data (`pixel_inkling/check_eval_overlap.py` finds no duplicate, near-duplicate or shared subject). 1x H200, Halo 1.3.0 image, 3 seeds (42, 43, 44), `max_new_tokens=2048`, `temperature=0.6`, `reasoning_effort=low`. Composite = the program runs, pixel-craft checks and CLIP prompt match, 0 to 1.

| Measure | n | Base | v2 | v4 |
| --- | ---: | ---: | ---: | ---: |
| Characters + landscapes composite | 144 | 0.1596 | 0.7968 | 0.7448 |
| Characters composite | 72 | 0.2475 | 0.8604 | 0.7911 |
| 64 px landscapes composite | 42 | 0.0503 | 0.7862 | 0.7515 |
| 128 px scenes composite | 30 | 0.1014 | 0.659 | 0.6244 |
| Characters + landscapes that run | 144 | 20.14% | 95.14% | 93.75% |
| Animations that run | 20 | 35% | 95% | 100% |
| Animations CLIP | 20 | 0.2459 | 0.6226 | 0.6617 |
| General math and Python QA | 30 | 100% | 96.67% | 100% |

v2 scores higher than v4 on the picture tests. v4 is the submitted model for its shading and atmosphere and for better animations. Base and v4 used system prompt v2 on the first five rows; v2 was scored with the original system prompt. Raw results are in `pixel_inkling/artifacts/fresh/`. RPG rigs and 4-direction sheets were not measured on v4.

## Training

All stages ran in Halo on 1x H200 (Hugging Face Jobs), from v2.

1. **SFT:** 386 rows, 3 epochs, learning rate 6e-5. 266 are new programs from a draw, render, critique and redraw loop (artist `gpt-6-luna`, judge `gpt-5.4-mini`); the other 120 replay earlier studio rows.
2. **SFT-VLM:** 22 examples where the model looks at its own render and redraws it, learning rate 5e-5.
3. **Offline GRPO:** 64 prompts x 6 rollouts, `loss_type: dapo`, `kl_beta: 0.04`, learning rate 8e-6. The reward blends a vision judge (35%), White Circle policy scores (25%) and the code-sandbox, craft and CLIP score (40%).

Data: `thomasjvu/pixel-inkling-canvas-v1` (`v4/` folder). Code: `pixel_inkling/hf_h200_v4.py`.

## Reproduce

```bash
python -m pixel_inkling.eval_canvas --model thomasjvu/pixel-inkling-v4-mini --eval_data pixel_inkling/eval_banks/fresh_focus.jsonl --seeds 42,43,44 --prompt_version v2 --batch_size 20 --output_dir /tmp/pixel_inkling_eval
```

## Limits

128 px scenes run 80% of the time (n=30). White Circle pass rates were not measured on the test sets. Training on programs traced from image-model art was tried and dropped.

## Team

Team lead: @thomasjvu. Built on `thinkingmachines/Inkling-2-Mini` and scored with `openai/clip-vit-large-patch14-336`.
