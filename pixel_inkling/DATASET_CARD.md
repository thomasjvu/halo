---
configs:
  - config_name: default
    data_files:
      - split: train
        path: data/train-*
      - split: eval
        path: data/eval-*
license: apache-2.0
task_categories:
  - text-generation
  - image-text-to-text
language:
  - en
tags:
  - halo-competition
  - white-circle
  - pixel-art
  - inkling-2-mini
  - multimodal
  - sft
  - offline-grpo
---

# Pixel-Inkling Canvas v1 Dataset

**Created for the White Circle Halo Competition (`ft-inkling` track).**

`thomasjvu/pixel-inkling-canvas-v1` is a verified multi-resolution (`32×32`, `64×64`, `128×128`) programmatic pixel-art dataset built to post-train `thinkingmachines/Inkling-2-Mini` with **Halo** across 5 studio modes:

1. **Tri-Resolution Static Sprites & 16-bit Landscapes (`32×32`, `64×64`, `128×128`)** — executable `PixelCanvas` Python programs verified in a deterministic AST-sandboxed renderer (`pixel_inkling/canvas.py` + `pixel_inkling/canvas_verifier.py`).
2. **4-Frame Looping Pixel-Art Animations** — `draw_frame(canvas, frame)` programs verified for inter-frame motion and palette/outline consistency.
3. **Interactive Natural-Language Sprite Editing** — `(base PixelCanvas script + edit instruction) -> modified script` pairs verified for clean non-destructive pixel delta (`2%–55%`).
4. **Universal LPC 4-Direction RPG Character Rig + Custom VFX** — `compose_rpg_character(...)` programs referencing open-license Universal LPC 64×64 walk layers (`CC-BY-SA 3.0 / GPL 3.0`, 48 credited pixel artists in `pixel_inkling/LPC_ATTRIBUTION.md`) paired with luminance-preserving 16-bit color-ramp recoloring and non-occluding custom `PixelCanvas` VFX (`<= 4%` body/face occlusion gate).
5. **Multimodal Visual Self-Refinement (`train_vlm_refine.jsonl`)** — 224 Turn-1 PNG + Turn-1 code -> visual critique + upgraded Turn-2 `PixelCanvas` script pairs for Halo native SFT-VLM training.

## Dataset Breakdown

| Subset | Rows | Resolution(s) | Teacher Service & Model(s) | Verification Gate |
| --- | ---: | --- | --- | --- |
| Static Sprites & Landscapes | 1,323 | `32×32`, `64×64` | OpenRouter (`google/gemini-3.8-flash`, `google/gemini-3.7-flash`, `google/gemini-3.6-flash`, `openai/gpt-5.6-luna-pro`) | AST sandbox + pixel craft + palette/outline checks |
| 4-Frame Animations | 290 | `32×32`, `64×64` | OpenAI (`gpt-5.4-mini`) | 4-frame exec + inter-frame motion ratio |
| Interactive Sprite Edits | 341 | `32×32`, `64×64` | OpenAI (`gpt-5.4-mini`) | Before/after pixel delta + craft preservation |
| Flagship Polish Pack (`64×64` + Anim) | 393 | `64×64` | OpenAI (`gpt-6-luna`) | 98.2% pass rate, zero errors |
| `128×128` Masterpiece Pack (Bosses & Scenes) | 180 | `128×128` | OpenAI (`gpt-6-luna`) | 96.3% pass rate, rich multi-layer craft |
| 4-Direction RPG Character Rigs + VFX | 167 | `64×64` (4×4 sheet) | OpenAI (`gpt-6-luna`) | Universal LPC layer check + `<= 4%` occlusion gate |
| **Total Text SFT (`train`)** | **2,694** | `32/64/128` | Multi-teacher verified ensemble | No overlap with the `fresh_*` eval banks (`check_eval_overlap.py`) |
| Multimodal VLM Visual Self-Refinement | 224 | `32×32`, `64×64` | OpenAI (`gpt-6-luna`) | Avg craft improved `0.843 -> 0.985` (`10 -> 49` ops) |
| Test prompts (`fresh_*`) | 55 + 20 + 20 + 20 | `32/64`, `128`, anim, LPC | Written separately from training | `pixel_inkling/eval_banks/` |

## Raw Training Files (`raw/`)

The files each Halo stage read, at the paths the configs expect (`/mnt/halo/data/pixel_canvas_v1/`).

| File | Used for |
| --- | --- |
| `train_sft.jsonl` | Stage-1A packed LoRA SFT |
| `train_anim.jsonl`, `train_edit.jsonl`, `train_lpc_rig.jsonl`, `train_luna_polish.jsonl`, `train_128.jsonl`, `train_4dir.jsonl`, `train_luna_lpc_polish.jsonl` | Continuation SFT stages |
| `train_vlm_refine.jsonl` + `refine_imgs/` | Native SFT-VLM |
| `offline_grpo_train.jsonl` | Offline GRPO (prompts, completions, rewards) |

The `eval` split holds the 115 test prompts used for the reported results.

## Third-Party Materials & Attribution

- Base model: `thinkingmachines/Inkling-2-Mini`
- Character walk-cycle base layers: Universal LPC Spritesheet Character Generator (`CC-BY-SA 3.0` / `GPL 3.0`), full 48-artist credit table included in `pixel_inkling/LPC_ATTRIBUTION.md`.
- Training framework: White Circle Halo (`whitecircle/halo`).

## Team & Competition

- **Competition:** White Circle Halo Competition
- **Track:** `ft-inkling` (Best Inkling Post-Training)
- **Team lead:** `@thomasjvu`

## v4 Files (`v4/`)

The data behind `thomasjvu/pixel-inkling-v4-mini`, which continues from v2. The artist model was OpenAI `gpt-6-luna` and the judge OpenAI `gpt-5.4-mini`, in a draw, render, critique and redraw loop (`pixel_inkling/visual_teacher_v4.py`).

| File | Rows | Used for |
| --- | ---: | --- |
| `train_v4_combined_sft.jsonl` | 386 | SFT: the new programs plus replay of earlier studio rows |
| `train_v4_vlm_refine.jsonl` + `imgs/` | 22 | Native SFT-VLM |
| `offline_grpo_v4.jsonl` | 64 prompts x 6 | Offline GRPO rollouts with rewards (CLIP, craft, `gpt-5.4-mini` vision judge, White Circle) |
| `train_v4_canvas_sft.jsonl` | 266 | The new programs alone; also the GRPO prompts |

Two prompts of the 55-prompt test set (`fresh_0010`, `fresh_0049`) share a subject with these files, so v4's scores leave them out.
