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
  - multimodal
---

# Pixel-Inkling v2 (`thinkingmachines/Inkling-2-Mini` Post-Trained with Halo)

**Created for the White Circle Halo Competition (`ft-inkling` track — Best Inkling Post-Training).**

`thomasjvu/pixel-inkling-v2-mini` is a multi-stage post-trained checkpoint of `thinkingmachines/Inkling-2-Mini` trained end-to-end with **White Circle Halo** (Packed LoRA SFT → Multi-Resolution Continuation SFT → Native SFT-VLM → Offline GRPO DAPO + KL shaped by the live White Circle 10-Policy API + CLIP ViT-L/14-336 + Deterministic Pixel-Art Craft Verifier).

Instead of emitting raster rows (an early run-length encoded format broke down at larger sizes), **Pixel-Inkling v2** generates executable, AST-sandboxed **`PixelCanvas`** programs across **`32×32`**, **`64×64`**, and **`128×128`** canvases with 5 unified studio capabilities:

1. **Tri-Resolution Static Sprites & 16-Bit Landscapes (`32×32`, `64×64`, `128×128`)** — from scratch, zero pre-drawn assets.
2. **4-Frame Looping Pixel-Art Animations** — smooth inter-frame motion with consistent shading & outlines.
3. **Interactive Natural-Language Sprite Editing** — targeted code edits preserving untouched regions.
4. **4-Direction Universal LPC RPG Character Rigs + Custom VFX** — zero-occlusion (`<= 4%`) custom particle/aura/shadow VFX composited with open-license Universal LPC 64×64 walk layers (`CC-BY-SA 3.0 / GPL 3.0`, 48 credited pixel artists).
5. **Multimodal Visual Self-Refinement** — uses `Inkling-2-Mini`'s native vision tower (`AutoModelForImageTextToText`) to inspect its own rendered Turn-1 PNG, diagnose missing details or errors, and rewrite an upgraded Turn-2 `PixelCanvas` program.

## Measured Results

`1x B200`, Halo `1.3.0`, test prompts that do not overlap the training data (checked by `pixel_inkling/check_eval_overlap.py`). Raw results are in `pixel_inkling/artifacts/fresh/`.

| Measure | Base `Inkling-2-Mini` | Pixel-Inkling v2 |
| --- | ---: | ---: |
| 128 px composite (20 prompts x 3 seeds) | 0.3243 | **0.7298** |
| 128 px program runs | 38.33% | 91.67% |
| 128 px cut off by length limit | 71.67% | 10.00% |
| Animation program runs (`n=20`) | 35% | 95% |
| Animation CLIP | 0.2459 | 0.6226 |
| RPG rig program runs (`n=20`) | 25% | 100% |
| RPG rig CLIP | 0.1593 | 0.5867 |
| 4-direction sheet from scratch runs (`n=20`) | 0% | 30% |
| General math/Python QA (`n=30`) | 100% | 96.67% |

On the 32 and 64 px set (55 prompts x 3 seeds) v2 scores 0.8129 composite with 98.18% of programs running. The base model has not been scored on that set yet.

## Training Details (White Circle Halo)

- **Base Model:** `thinkingmachines/Inkling-2-Mini`
- **Training Dataset:** `thomasjvu/pixel-inkling-canvas-v1` (`2,694` verified text SFT programs + `224` multimodal PNG visual self-refinement pairs)
- **Framework:** White Circle Halo (`scripts/training/sft.py`, `scripts/training/grpo/offline.py`, `scripts/before_training/create_whitecircle_policies.py`, `halo.rewards.whitecircle.WhiteCircleScorer`)
- **Hardware:** Modal `B200` GPUs (including 4× parallel B200 `.starmap()` rollout generation for Stage-2 Offline GRPO)
- **Stage-2 Offline GRPO Config:** `loss_type: dapo`, `kl_beta: 0.04`, `advantage_method: quantile_norm`, `best_completion_emphasis: 1.5`, `learning_rate: 1e-5`, LoRA `r=64, alpha=128`, reward = `0.75 * (Sandbox + Craft + CLIP) + 0.25 * WhiteCircle_10Policy_API` (`576/576` rollouts scored, `94/96` high-variance groups kept).

## Reproducible Evaluation

Inside the stock Halo `1.3.0` image:

```bash
python -m pixel_inkling.eval_canvas --model thomasjvu/pixel-inkling-v2-mini --eval_data pixel_inkling/eval_banks/fresh_prompts_128.jsonl --seeds 42,43,44 --batch_size 20 --output_dir /tmp/pixel_inkling_eval
```

## Team & Competition

- **Competition:** White Circle Halo Competition
- **Track:** `ft-inkling` (Best Inkling Post-Training)
- **Team lead:** `@thomasjvu`
