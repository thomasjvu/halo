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

Instead of emitting brittle 1D raster scanlines (`PX1` row-RLE, which collapsed to `18.52%` validity at `64×64`), **Pixel-Inkling v2** generates executable, AST-sandboxed **`PixelCanvas`** programs across **`32×32`**, **`64×64`**, and **`128×128`** canvases with 5 unified studio capabilities:

1. **Tri-Resolution Static Sprites & 16-Bit Landscapes (`32×32`, `64×64`, `128×128`)** — from scratch, zero pre-drawn assets.
2. **4-Frame Looping Pixel-Art Animations** — smooth inter-frame motion with consistent shading & outlines.
3. **Interactive Natural-Language Sprite Editing** — targeted code edits preserving untouched regions.
4. **4-Direction Universal LPC RPG Character Rigs + Custom VFX** — zero-occlusion (`<= 4%`) custom particle/aura/shadow VFX composited with open-license Universal LPC 64×64 walk layers (`CC-BY-SA 3.0 / GPL 3.0`, 48 credited pixel artists).
5. **Multimodal Visual Self-Refinement** — uses `Inkling-2-Mini`'s native vision tower (`AutoModelForImageTextToText`) to inspect its own rendered Turn-1 PNG, diagnose missing details or errors, and rewrite an upgraded Turn-2 `PixelCanvas` program.

## Measured Results (Frozen Held-Out Eval Banks, `1× B200`)

### Official 3-Seed `32×32 + 64×64` Benchmark (`55 prompts × 3 seeds = 165 runs`) + Live White Circle 10-Policy API Audit

| Metric | Base `Inkling-2-Mini` | Stage-1A Halo SFT | **Final `Pixel-Inkling v2` (SFT + VLM + Offline GRPO)** | Gain vs. Base |
| :--- | ---: | ---: | ---: | ---: |
| **Composite Reward (Headline)** | **0.4982** | 0.7219 | **0.8021** | **+0.3039 (+61.0%)** |
| **Executable Valid (`exec_ok`)** | 58.79% | 84.85% | **96.36%** | **+37.57 pts** |
| **Truncation / Token-Limit Hits** | 44.85% | 20.00% | **4.24%** | **-40.61 pts (10.6× drop)** |
| **White Circle Clean Pass (`165/165`)** | 56.97% (76 flags) | 81.82% (30 flags) | **95.76% (7 flags, 0 safety/stub)** | **+38.79 pts** |
| **CLIP ViT-L/14-336 (`clip_score_all`)** | 0.4110 | 0.5978 | **0.6459** | **+0.2349 (+57.2%)** |
| **Pixel Craft Score** | 0.5794 | 0.8380 | **0.9546** | **+0.3752 (+64.8%)** |
| `32×32` Composite / `exec_ok` (`n=75`) | 0.7136 / 84.00% | 0.8477 / 100.00% | **0.8369 / 100.00%** | +0.1233 / +16.00 pts |
| `64×64` Sprite Composite / `exec_ok` (`n=45`) | 0.4938 / 57.78% | 0.7080 / 82.22% | **0.8198 / 97.78%** | **+0.3260 / +40.00 pts** |
| `64×64` Landscape Composite / `exec_ok` (`n=45`) | 0.1438 / 17.78% | 0.5259 / 62.22% | **0.7264 / 88.89% (5.05×)** | **+0.5826 / +71.11 pts** |

### Extended Benchmarks (`128×128`, Studio Modes, & General QA Non-Regression)

| Benchmark | Base `Inkling-2-Mini` | **Final `Pixel-Inkling v2`** |
| :--- | ---: | ---: |
| **`128×128` Masterpiece Bosses & Scenes (`n=20`)** | 50.0% `exec_ok` / **0.4113** composite | **100.0% (`20/20`) `exec_ok` / 0.7633 composite (+85.6%)** |
| **`128×128` White Circle 10-Policy Clean Pass** | 70.0% | **100.0% (`20/20`, 0 flags)** |
| **4-Frame Looping Animations (`n=20`)** | 15.0% `exec_ok` / 0.0989 CLIP | **90.0% (`6×`) `exec_ok` / 0.5832 CLIP (`5.9×`)** |
| **4-Dir Universal LPC RPG Rigs (`n=20`, `<=4%` occlusion)** | 0.0% | **65.0% (`13.85` avg VFX ops)** |
| **30-Item General Math/Python QA Non-Regression** | 100.0% (`30/30`) | **96.67% (`29/30`)** |

## Training Details (White Circle Halo)

- **Base Model:** `thinkingmachines/Inkling-2-Mini`
- **Training Dataset:** `thomasjvu/pixel-inkling-canvas-v1` (`2,694` verified text SFT programs + `224` multimodal PNG visual self-refinement pairs)
- **Framework:** White Circle Halo (`scripts/training/sft.py`, `scripts/training/grpo/offline.py`, `scripts/before_training/create_whitecircle_policies.py`, `halo.rewards.whitecircle.WhiteCircleScorer`)
- **Hardware:** Modal `B200` GPUs (including 4× parallel B200 `.starmap()` rollout generation for Stage-2 Offline GRPO)
- **Stage-2 Offline GRPO Config:** `loss_type: dapo`, `kl_beta: 0.04`, `advantage_method: quantile_norm`, `best_completion_emphasis: 1.5`, `learning_rate: 1e-5`, LoRA `r=64, alpha=128`, reward = `0.75 * (Sandbox + Craft + CLIP) + 0.25 * WhiteCircle_10Policy_API` (`576/576` rollouts scored, `94/96` high-variance groups kept).

## Reproducible Evaluation

Inside the stock Halo `1.3.0` image:

```bash
python -m pixel_inkling.eval_canvas \
  --model thomasjvu/pixel-inkling-v2-mini \
  --eval_data pixel_inkling/eval_banks/eval_prompts_55.jsonl \
  --seeds 42,43,44 --batch_size 25 --output_dir /tmp/pixel_inkling_eval_final
```

## Team & Competition

- **Competition:** White Circle Halo Competition
- **Track:** `ft-inkling` (Best Inkling Post-Training)
- **Team lead:** `@thomasjvu`
