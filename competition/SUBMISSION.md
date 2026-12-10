# Submission

## Track

- Track: `ft-inkling`
- Model: `thinkingmachines/Inkling-2-Mini`
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: `modal`, `white-circle`, `openrouter`, `lovable`
- Team lead: `@thomasjvu`
- Branch of the public fork that holds the final code: `work`

## What changed and why

We post-trained `thinkingmachines/Inkling-2-Mini` with White Circle Halo into **Pixel-Inkling v2**, a tri-resolution (`32×32`, `64×64`, `128×128`) multimodal programmatic pixel-art studio supporting static sprites/landscapes, 4-frame animations, natural-language sprite editing, 4-direction Universal LPC RPG character rigs with custom VFX, and multimodal visual self-refinement via `Inkling-2-Mini`'s native vision tower. After an early 20,380-image lossless Row-RLE (`PX1`) ablation collapsed to `18.52%` validity at `64×64`, we switched to an AST-sandboxed executable `PixelCanvas` DSL (`pixel_inkling/canvas.py`) and trained a 5-stage Halo pipeline: packed LoRA SFT → multi-resolution polish & `128×128` SFT → Halo native SFT-VLM (`packing: false`) → Stage-2 Halo Offline GRPO (`DAPO`, `kl_beta=0.04`, `best_completion_emphasis=1.5`) shaped by a live White Circle 10-policy API reward (`0.25` weight) plus deterministic Sandbox/Craft and CLIP ViT-L/14-336 (`0.75` weight).

## Result

Measured on `1× B200` inside the Halo `1.3.0` image on 55 disjoint frozen prompts × 3 seeds (`42, 43, 44`, `n=165`, `batch_size=25`, `max_new_tokens=2048`, `temperature=0.6`, `reasoning_effort=low`):

- **Headline composite reward (`0-1`):** `0.4982` (base) → **`0.8021`** (final, `+61.0%`)
- **Executable validity (`exec_ok_pct`, `n=165`):** `58.79%` → **`96.36%`**
- **Truncation rate (`hit_limit_pct`, `n=165`):** `44.85%` → **`4.24%`**
- **CLIP ViT-L/14-336 (`clip_score_all`, `n=165`):** `0.4110` → **`0.6459`**
- **Craft score (`n=165`):** `0.5839` → **`0.9546`**
- **White Circle 10-policy clean pass (`n=165`):** `0.5697` → **`0.9576`**
- **`32×32` composite (`n=75`):** `0.7136` → **`0.8369`**
- **`64×64` sprite composite (`n=45`):** `0.4938` → **`0.8198`**
- **`64×64` landscape composite (`n=45`):** `0.1438` → **`0.7264`**
- **`128×128` bosses & scenes (`n=20`):** `0.4113` (`50.0%` valid, `0.7000` WC pass) → **`0.7633`** (**`100.0%`** valid, **`1.0000`** WC pass)
- **4-frame animations `exec_ok_rate` (`n=20`):** `0.1500` → **`0.9000`**
- **4-dir Universal LPC RPG rigs `exec_ok_rate` (`n=20`):** `0.0000` → **`0.6500`**
- **30-item general math/Python QA accuracy:** `1.0000` → `0.9667`

## How to reproduce

```bash
python -m pixel_inkling.eval_canvas --model thomasjvu/pixel-inkling-v2-mini --eval_data pixel_inkling/eval_banks/eval_prompts_55.jsonl --seeds 42,43,44 --batch_size 25 --output_dir /tmp/pixel_inkling_eval_final
```

Needs `1` `B200` GPU and takes `14` minutes (also runs cleanly against `thinkingmachines/Inkling-2-Mini` for the base side, zero tokens and zero extra installs required).

## What it builds on

- `thinkingmachines/Inkling-2-Mini` (`https://huggingface.co/thinkingmachines/Inkling-2-Mini`)
- `openai/clip-vit-large-patch14-336` (`https://huggingface.co/openai/clip-vit-large-patch14-336`)
- Universal LPC Spritesheet Character Generator (`https://github.com/sanderfrenken/Universal-LPC-Spritesheet-Character-Generator`, `CC-BY-SA 3.0` / `GPL 3.0`; 48 credited pixel artists in `pixel_inkling/LPC_ATTRIBUTION.md`)

## Limits

General math/Python QA dipped slightly from `1.0000` (`30/30`) to `0.9667` (`29/30`). The optional 4-direction RPG character rig mode requires the open-license Universal LPC spritesheet assets at runtime and currently passes `65%` of prompts under our strict `<=4%` body/face occlusion gate. Serverless Modal B200 inference incurs a ~20s cold start on first request.

## Acknowledgment

- Rules read and accepted by: `@thomasjvu`, 2026-12-02
