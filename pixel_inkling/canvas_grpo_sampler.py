"""Sample K candidates per prompt from Stage-1 PixelCanvas SFT and score for Halo Offline GRPO.

Scores every candidate with deterministic PixelCanvas execution + Pixel-Art Craft + CLIP ViT-L/14-336
visual-text alignment, drops degenerate zero-variance groups, and writes Halo Offline GRPO JSONL.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch

from pixel_inkling.canvas_prompts import CANVAS_SYSTEM_PROMPT, build_canvas_user_prompt
from pixel_inkling.canvas_verifier import verify_canvas_script
from pixel_inkling.codec import render_rgba
from pixel_inkling.eval_canvas import generate_canvas_batch
from pixel_inkling.eval_pixel_inkling import CLIPScorer, load_inkling_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Sample scored Offline GRPO rollouts for PixelCanvas.")
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--adapter", type=str, default="")
    parser.add_argument("--train_jsonl", type=Path, required=True)
    parser.add_argument("--output_jsonl", type=Path, required=True)
    parser.add_argument("--num_prompts", type=int, default=200)
    parser.add_argument("--group_size", type=int, default=6)
    parser.add_argument("--prompts_per_batch", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.85)
    parser.add_argument("--max_new_tokens", type=int, default=2048)
    parser.add_argument("--reasoning_effort", type=str, default="low")
    parser.add_argument("--seed", type=int, default=200)
    args = parser.parse_args()

    rows = [json.loads(ln) for ln in args.train_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    rng = random.Random(args.seed)
    rng.shuffle(rows)
    selected = rows[: args.num_prompts]
    selected.sort(key=lambda r: (int(r["width"]), int(r["height"])))

    model, tokenizer = load_inkling_model(args.model, adapter_path=args.adapter or None)
    scorer = CLIPScorer(device="cuda" if torch.cuda.is_available() else "cpu")

    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    kept = 0
    dropped = 0
    ppb = max(1, int(args.prompts_per_batch))

    with args.output_jsonl.open("w", encoding="utf-8") as f:
        for batch_start in range(0, len(selected), ppb):
            batch_rows = selected[batch_start : batch_start + ppb]
            meta: list[tuple[str, int, int, bool, list[dict[str, str]]]] = []
            gen_items: list[tuple[str, int, int, bool]] = []

            for row in batch_rows:
                w, h = int(row["width"]), int(row["height"])
                transparent = bool(row.get("transparent", True))
                prompt = row["prompt"]
                prompt_msgs = [
                    {"role": "system", "content": CANVAS_SYSTEM_PROMPT},
                    {"role": "user", "content": build_canvas_user_prompt(prompt, w, h, transparent)},
                ]
                meta.append((prompt, w, h, transparent, prompt_msgs))
                for _ in range(args.group_size):
                    gen_items.append((prompt, w, h, transparent))

            batch_outs = generate_canvas_batch(
                model=model,
                tokenizer=tokenizer,
                items=gen_items,
                seed=args.seed + batch_start * 100,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                reasoning_effort=args.reasoning_effort,
            )

            for p_idx, (prompt, w, h, transparent, prompt_msgs) in enumerate(meta):
                group_outs = batch_outs[p_idx * args.group_size : (p_idx + 1) * args.group_size]
                completions: list[list[dict[str, str]]] = []
                rewards: list[float] = []

                for gen_text, _, _ in group_outs:
                    exec_res, _ = verify_canvas_script(gen_text, width=w, height=h, transparent=transparent)
                    clip_val: float | None = None
                    if exec_res.ok and exec_res.image is not None:
                        arr = np.asarray(exec_res.image, dtype=np.uint8)
                        rgb = render_rgba(arr, scale=max(1, 256 // max(w, h)), background=(128, 128, 128))
                        clip_val = scorer.score(rgb, prompt)
                    _, metrics = verify_canvas_script(
                        gen_text,
                        width=w,
                        height=h,
                        transparent=transparent,
                        clip_score=clip_val,
                    )
                    completions.append([{"role": "assistant", "content": gen_text}])
                    rewards.append(round(float(metrics.composite_reward), 4))

                if max(rewards) - min(rewards) < 0.03:
                    dropped += 1
                    continue

                f.write(
                    json.dumps(
                        {"prompt": prompt_msgs, "completions": completions, "rewards": rewards},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                kept += 1

            done = min(batch_start + ppb, len(selected))
            if done % 20 == 0 or done == len(selected):
                print(f"[{done}/{len(selected)}] kept={kept} dropped={dropped}", flush=True)

    print(f"Done! Wrote {kept} Offline GRPO groups to {args.output_jsonl} (dropped {dropped}).", flush=True)


if __name__ == "__main__":
    main()
