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

We post-trained `thinkingmachines/Inkling-2-Mini` with White Circle Halo into **Pixel-Inkling v2**. Instead of emitting pixels, the model writes a program in `PixelCanvas`, a small sandboxed Python drawing language (`pixel_inkling/canvas.py`), so one model covers 32, 64 and 128 px sprites and scenes, 4-frame animations, edits by instruction, Universal LPC RPG character rigs and redraws after looking at its own render. An early attempt to train on run-length encoded pixel rows broke down at larger sizes, which is why we switched to code.

Training in Halo: LoRA SFT, further SFT passes for polish, RPG rigs and 128 px, native SFT-VLM (`packing: false`), then offline GRPO (DAPO, `kl_beta=0.04`, `best_completion_emphasis=1.5`). The GRPO reward is 25% White Circle policy scores and 75% code sandbox, pixel craft and CLIP ViT-L/14-336 (576 rollouts, 576 scored, 94 of 96 groups kept).

## Result

Measured on `1x B200` in the Halo `1.3.0` image. The test prompts do not overlap the training data: `pixel_inkling/check_eval_overlap.py` finds no duplicate, near-duplicate or shared subject. 128 px: 20 prompts x 3 seeds (`42, 43, 44`, `n=60`, `batch_size=20`, `max_new_tokens=2048`, `temperature=0.6`, `reasoning_effort=low`).

| Measure | Base | Trained |
| --- | ---: | ---: |
| **128 px composite (headline)** | **0.3243** | **0.7298** |
| 128 px program runs | 38.33% | 91.67% |
| 128 px cut off by length limit | 71.67% | 10.00% |
| 128 px CLIP | 0.2694 | 0.5626 |
| Animation program runs (`n=20`) | 35% | 95% |
| RPG rig program runs (`n=20`) | 25% | 100% |
| 4-direction sheet from scratch runs (`n=20`) | 0% | 30% |
| General math/Python QA (`n=30`) | 100% | 96.67% |

On the 55-prompt 32 and 64 px set (`n=165`) the trained model scores `0.8129` composite with `98.18%` of programs running. The base model has not been scored on that set yet.

## How to reproduce

```bash
python -m pixel_inkling.eval_canvas --model thomasjvu/pixel-inkling-v2-mini --eval_data pixel_inkling/eval_banks/fresh_prompts_128.jsonl --seeds 42,43,44 --batch_size 20 --output_dir /tmp/pixel_inkling_eval
```

Needs 1 B200 and takes about 18 minutes including model load. Run it with `--model thinkingmachines/Inkling-2-Mini` for the base side.

## What it builds on

- `thinkingmachines/Inkling-2-Mini` (`https://huggingface.co/thinkingmachines/Inkling-2-Mini`)
- `openai/clip-vit-large-patch14-336` (`https://huggingface.co/openai/clip-vit-large-patch14-336`)
- Universal LPC Spritesheet Character Generator (`https://github.com/sanderfrenken/Universal-LPC-Spritesheet-Character-Generator`, `CC-BY-SA 3.0` / `GPL 3.0`; 48 credited pixel artists in `pixel_inkling/LPC_ATTRIBUTION.md`)

## Limits

General math/Python QA slips from 30/30 to 29/30. 128 px scenes run 83.33% of the time, and 4-direction sheets drawn from scratch only 30%. RPG rigs need the Universal LPC spritesheet assets at runtime. White Circle pass rates were not measured on the new test sets. An earlier eval bank near-duplicated training prompts, so nothing measured on it is reported here. There is no hosted live demo, because GPU credits ran out; the public app shows saved outputs from the test runs.

## Acknowledgment

- Rules read and accepted by: `@thomasjvu`, 2026-12-02
