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

We post-trained `thinkingmachines/Inkling-2-Mini` with White Circle Halo into **Pixel-Inkling v4**, a model that draws pixel art by writing a program in `PixelCanvas`, a small sandboxed Python drawing language (`pixel_inkling/canvas.py`). An early attempt to train on run-length encoded pixel rows broke down at larger sizes, which is why we switched to code. The submission focuses on characters and landscapes.

v4 continues from our v2 model. Halo SFT on 386 rows, 266 of them new programs from a draw, render, critique and redraw loop, then native SFT-VLM on 22 render-and-redraw examples, then one round of offline GRPO (64 prompts x 6 rollouts, DAPO, `kl_beta=0.04`). The reward blends a vision judge, White Circle policy scores, and the code-sandbox, pixel-craft and CLIP ViT-L/14-336 score. Everything ran on 1x H200 through Hugging Face Jobs (`pixel_inkling/hf_h200_v4.py`).

## Result

1x H200, Halo `1.3.0` image. The 48 test prompts (24 characters, 14 landscapes at 64 px, 10 scenes at 128 px) do not overlap the training data: `pixel_inkling/check_eval_overlap.py` finds 0 failing items against all 18 training files. 3 seeds (`42, 43, 44`, `n=144`), `batch_size=20`, `max_new_tokens=2048`, `temperature=0.6`, `reasoning_effort=low`, system prompt v2 for base and v4.

| Measure | Base | v4 |
| --- | ---: | ---: |
| **Characters + landscapes composite (headline)** | **0.1596** | **0.7448** |
| Programs that run | 20.14% | 93.75% |
| Characters composite (`n=72`) | 0.2475 | 0.7911 |
| 64 px landscapes composite (`n=42`) | 0.0503 | 0.7515 |
| 128 px scenes composite (`n=30`) | 0.1014 | 0.6244 |
| Animations that run (`n=20`) | 35% | 100% |
| General math/Python QA (`n=30`) | 100% | 100% |

Our earlier v2 model scores higher on this set (0.7968, scored with the original system prompt), so v4 is not the strongest scorer we have. We submit v4 for its shading and atmosphere and for its animations. The manifest lists the other measured points, and a few of them (marked `*`) score the base with the original system prompt.

## How to reproduce

```bash
python -m pixel_inkling.eval_canvas --model thomasjvu/pixel-inkling-v4-mini --eval_data pixel_inkling/eval_banks/fresh_focus.jsonl --seeds 42 --prompt_version v2 --batch_size 20 --output_dir /tmp/pixel_inkling_eval
```

One seed on 1 H200, about 17 minutes including the model download. The 3-seed headline takes 45 to 50 minutes, so the rerun command uses one. Run it with `--model thinkingmachines/Inkling-2-Mini` for the base side.

## What it builds on

- `thinkingmachines/Inkling-2-Mini` (`https://huggingface.co/thinkingmachines/Inkling-2-Mini`)
- `openai/clip-vit-large-patch14-336` (`https://huggingface.co/openai/clip-vit-large-patch14-336`)
- Universal LPC Spritesheet Character Generator (`https://github.com/sanderfrenken/Universal-LPC-Spritesheet-Character-Generator`, `CC-BY-SA 3.0` / `GPL 3.0`; 48 credited pixel artists in `pixel_inkling/LPC_ATTRIBUTION.md`)

## Limits

v2 scores higher than v4 on characters and landscapes. 128 px scenes run 80% of the time on v4. RPG rigs and 4-direction sheets were not measured on v4. White Circle pass rates were not measured on the test sets. There is no hosted live demo, because GPU credits ran out; the public app shows saved outputs from the test runs.

## Acknowledgment

- Rules read and accepted by: `@thomasjvu`, 2026-12-02
