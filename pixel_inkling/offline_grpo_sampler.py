"""Sample K candidates per prompt from Stage-1 SFT and score them for Halo Offline GRPO.

Writes Halo Offline GRPO JSONL rows with exact required columns:
    {"prompt": [...], "completions": [[...], ...], "rewards": [float, ...]}

Usage:
    python -m pixel_inkling.offline_grpo_sampler \
        --model thinkingmachines/Inkling-2-Mini \
        --adapter /mnt/halo/checkpoints/inkling2-mini-pixel-sft \
        --train_jsonl /mnt/halo/data/pixel_inkling_v1/train_sft.jsonl \
        --output_jsonl /mnt/halo/data/pixel_inkling_v1/offline_grpo_train.jsonl \
        --num_prompts 400 --group_size 6
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import torch

from pixel_inkling.codec import render_rgba
from pixel_inkling.eval_pixel_inkling import CLIPScorer, generate_px1_batch, load_inkling_model
from pixel_inkling.prompts import build_offline_grpo_prompt
from pixel_inkling.verifier import verify_px1


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate scored Offline GRPO groups for Pixel-Inkling.")
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--adapter", type=str, default="")
    parser.add_argument("--train_jsonl", type=Path, required=True)
    parser.add_argument("--output_jsonl", type=Path, required=True)
    parser.add_argument("--num_prompts", type=int, default=400)
    parser.add_argument("--group_size", type=int, default=6)
    parser.add_argument("--prompts_per_batch", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--max_new_tokens", type=int, default=1536)
    parser.add_argument("--seed", type=int, default=100)
    args = parser.parse_args()

    rows = [json.loads(ln) for ln in args.train_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    rng = random.Random(args.seed)
    # Stratify 60% 32x32 / 40% 64x64 when both resolutions exist, then group by size to eliminate batch stragglers.
    rows_32 = [r for r in rows if int(r["width"]) <= 32]
    rows_64 = [r for r in rows if int(r["width"]) > 32]
    rng.shuffle(rows_32)
    rng.shuffle(rows_64)
    if rows_32 and rows_64:
        n_64 = min(len(rows_64), int(args.num_prompts * 0.4))
        n_32 = min(len(rows_32), args.num_prompts - n_64)
        selected = rows_32[:n_32] + rows_64[:n_64]
    else:
        rng.shuffle(rows)
        selected = rows[: args.num_prompts]
    selected.sort(key=lambda r: (int(r["width"]), int(r["height"])))

    model, tokenizer = load_inkling_model(args.model, adapter_path=args.adapter or None)
    scorer = CLIPScorer(device="cuda" if torch.cuda.is_available() else "cpu")

    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    kept = 0
    dropped_degenerate = 0

    ppb = max(1, int(args.prompts_per_batch))
    with args.output_jsonl.open("w", encoding="utf-8") as f:
        for batch_start in range(0, len(selected), ppb):
            batch_rows = selected[batch_start : batch_start + ppb]
            batch_meta: list[tuple[str, int, int, list[dict[str, str]]]] = []
            gen_items: list[tuple[str, int, int, int, bool]] = []

            for row in batch_rows:
                w, h = int(row["width"]), int(row["height"])
                transparent = bool(row.get("transparent", True))
                caption = row.get("baseten_caption") or row.get("caption") or ""
                if not caption:
                    user_msg = row["messages"][1]["content"]
                    caption = user_msg.split("of:", 1)[-1].strip() if "of:" in user_msg else user_msg
                prompt_msgs = build_offline_grpo_prompt(caption, w, h, transparent=transparent)
                batch_meta.append((caption, w, h, prompt_msgs))
                for _ in range(args.group_size):
                    gen_items.append((caption, w, h, 24, transparent))

            batch_max_w = max(w for _, w, _, _ in batch_meta)
            batch_max_tokens = min(args.max_new_tokens, 1536 if batch_max_w <= 32 else args.max_new_tokens)

            # Generate all K candidates for `ppb` prompts in a single batched forward pass!
            batch_outs = generate_px1_batch(
                model=model,
                tokenizer=tokenizer,
                items=gen_items,
                seed=args.seed + batch_start * 100,
                max_new_tokens=batch_max_tokens,
                temperature=args.temperature,
            )

            for p_idx, (caption, w, h, prompt_msgs) in enumerate(batch_meta):
                group_outs = batch_outs[p_idx * args.group_size : (p_idx + 1) * args.group_size]
                completions: list[list[dict[str, str]]] = []
                rewards: list[float] = []

                for gen_text, _, _ in group_outs:
                    parsed, _ = verify_px1(gen_text, expected_width=w, expected_height=h, max_colors=24)
                    vis_score: float | None = None
                    if parsed.grid is not None:
                        img = render_rgba(parsed.grid, scale=max(1, 256 // max(w, h)), background=(128, 128, 128))
                        vis_score = scorer.score(img, caption)
                    _, metrics = verify_px1(
                        gen_text,
                        expected_width=w,
                        expected_height=h,
                        max_colors=24,
                        visual_alignment_score=vis_score,
                    )
                    completions.append([{"role": "assistant", "content": gen_text}])
                    rewards.append(round(float(metrics.composite_reward), 4))

                if max(rewards) - min(rewards) < 0.02:
                    dropped_degenerate += 1
                    continue

                out_row: dict[str, Any] = {
                    "prompt": prompt_msgs,
                    "completions": completions,
                    "rewards": rewards,
                }
                f.write(json.dumps(out_row, ensure_ascii=False) + "\n")
                kept += 1

            done = min(batch_start + ppb, len(selected))
            if done % 20 == 0 or done == len(selected):
                print(f"[{done}/{len(selected)}] kept={kept}, dropped_degenerate={dropped_degenerate}", flush=True)

    print(f"Done! Wrote {kept} Offline GRPO groups to {args.output_jsonl} (dropped {dropped_degenerate} degenerate).")


if __name__ == "__main__":
    main()
