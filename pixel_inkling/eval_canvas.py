"""Reproducible 3-seed evaluation harness for PixelCanvas (Base vs. Halo SFT vs. Halo Offline GRPO).

Runs batched left-padded generation on thinkingmachines/Inkling-2-Mini (+ optional PEFT adapter),
executes every script in the deterministic PixelCanvas sandbox, scores Pixel-Art Craft + CLIP
ViT-L/14-336 visual-text alignment, and saves rendered PNGs + summary metrics.

Usage:
    python -m pixel_inkling.eval_canvas \
        --model thinkingmachines/Inkling-2-Mini \
        --adapter /mnt/halo/checkpoints/inkling2-mini-canvas-sft/checkpoint-... \
        --eval_data /mnt/halo/data/pixel_canvas_v1/eval_prompts.jsonl \
        --seeds 42,43,44 --batch_size 20 --output_dir /mnt/halo/evals/canvas_sft
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from pixel_inkling.canvas_prompts import CANVAS_SYSTEM_PROMPT, CANVAS_V2_SYSTEM_PROMPT, build_canvas_user_prompt
from pixel_inkling.canvas_verifier import verify_canvas_script
from pixel_inkling.codec import render_rgba, save_comparison_sheet
from pixel_inkling.eval_pixel_inkling import CLIPScorer, load_inkling_model


def load_eval_items(eval_data: str, max_items: int | None = None) -> list[dict[str, Any]]:
    path = Path(eval_data)
    if path.exists():
        rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    else:
        from datasets import load_dataset  # noqa: PLC0415

        repo_id, _, split = eval_data.partition("@")
        rows = list(load_dataset(repo_id, split=split or "eval"))
    return rows[:max_items] if max_items is not None else rows


def _extract_final_channel(raw_with_special: str, fallback_clean: str) -> str:
    if "<|content_text|>" in raw_with_special:
        return raw_with_special.rsplit("<|content_text|>", 1)[1].split("<|end_message|>", 1)[0].strip()
    return fallback_clean.strip()


@torch.inference_mode()
def generate_canvas_batch(
    model: Any,
    tokenizer: Any,
    items: list[tuple[str, int, int, bool]],
    seed: int,
    max_new_tokens: int,
    temperature: float,
    reasoning_effort: str = "low",
    system_prompt: str = CANVAS_SYSTEM_PROMPT,
) -> list[tuple[str, int, bool]]:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    tokenizer.padding_side = "left"
    prompts = []
    for desc, w, h, transparent in items:
        msgs = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": build_canvas_user_prompt(desc, w, h, transparent)},
        ]
        try:
            p = tokenizer.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=True,
                reasoning_effort=reasoning_effort,
            )
        except TypeError:
            p = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        prompts.append(p)

    inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
    prompt_len = int(inputs["input_ids"].shape[1])

    out_ids = model.generate(
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        max_new_tokens=max_new_tokens,
        do_sample=temperature > 0.0,
        temperature=temperature if temperature > 0.0 else None,
        top_p=0.95 if temperature > 0.0 else None,
        pad_token_id=tokenizer.pad_token_id,
    )

    pad_id = tokenizer.pad_token_id
    results: list[tuple[str, int, bool]] = []
    for i in range(len(items)):
        gen_ids = out_ids[i, prompt_len:]
        non_pad = int((gen_ids != pad_id).sum().item()) if pad_id is not None else int(gen_ids.shape[0])
        raw_special = tokenizer.decode(gen_ids, skip_special_tokens=False)
        clean = tokenizer.decode(gen_ids, skip_special_tokens=True)
        text = _extract_final_channel(raw_special, clean)
        hit_limit = non_pad >= max_new_tokens
        results.append((text, non_pad, hit_limit))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Inkling-2-Mini on 32x32 + 64x64 PixelCanvas.")
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--adapter", type=str, default="")
    parser.add_argument("--eval_data", type=str, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--seeds", type=str, default="42,43,44")
    parser.add_argument("--batch_size", type=int, default=20)
    parser.add_argument("--max_items", type=int, default=None)
    parser.add_argument("--max_new_tokens", type=int, default=2048)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--reasoning_effort", type=str, default="low")
    parser.add_argument("--prompt_version", type=str, choices=("v1", "v2"), default="v1")
    parser.add_argument("--skip_clip", action="store_true")
    args = parser.parse_args()
    sys_prompt = CANVAS_V2_SYSTEM_PROMPT if args.prompt_version == "v2" else CANVAS_SYSTEM_PROMPT

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    rows = load_eval_items(args.eval_data, max_items=args.max_items)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    renders_dir = args.output_dir / "renders"
    renders_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading model {args.model} (adapter={args.adapter or 'none'})...", flush=True)
    model, tokenizer = load_inkling_model(args.model, adapter_path=args.adapter or None)
    scorer = None if args.skip_clip else CLIPScorer(device="cuda" if torch.cuda.is_available() else "cpu")

    records: list[dict[str, Any]] = []
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_res: dict[str, list[dict[str, Any]]] = defaultdict(list)
    gallery_32: list[Image.Image] = []
    gallery_64: list[Image.Image] = []

    bs = max(1, int(args.batch_size))
    for seed in seeds:
        for batch_start in range(0, len(rows), bs):
            batch_rows = rows[batch_start : batch_start + bs]
            batch_items = [
                (r["prompt"], int(r["width"]), int(r["height"]), bool(r.get("transparent", True)))
                for r in batch_rows
            ]
            batch_outs = generate_canvas_batch(
                model=model,
                tokenizer=tokenizer,
                items=batch_items,
                seed=seed + batch_start,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                reasoning_effort=args.reasoning_effort,
                system_prompt=sys_prompt,
            )

            for offset, (row, (gen_text, gen_tokens, hit_limit)) in enumerate(zip(batch_rows, batch_outs, strict=True)):
                idx = batch_start + offset
                w, h = int(row["width"]), int(row["height"])
                transparent = bool(row.get("transparent", True))
                prompt = row["prompt"]
                cat = row.get("category", f"{w}x{h}")

                exec_res, _ = verify_canvas_script(gen_text, width=w, height=h, transparent=transparent)
                clip_val: float | None = None
                render_rel: str | None = None
                if exec_res.ok and exec_res.image is not None:
                    arr = np.asarray(exec_res.image, dtype=np.uint8)
                    rgb = render_rgba(arr, scale=max(1, 256 // max(w, h)), background=(128, 128, 128))
                    if scorer is not None:
                        clip_val = scorer.score(rgb, prompt)
                    if seed == seeds[0]:
                        out_png = renders_dir / f"seed{seed}_{idx:03d}_{w}x{h}.png"
                        render_rgba(arr, scale=max(1, 256 // max(w, h))).save(out_png)
                        render_rel = str(out_png.relative_to(args.output_dir))
                        if w <= 32 and len(gallery_32) < 12:
                            gallery_32.append(exec_res.image)
                        elif w > 32 and len(gallery_64) < 12:
                            gallery_64.append(exec_res.image)

                _, final_m = verify_canvas_script(
                    gen_text,
                    width=w,
                    height=h,
                    transparent=transparent,
                    clip_score=clip_val,
                )

                rec = {
                    "seed": seed,
                    "id": row.get("id", str(idx)),
                    "category": cat,
                    "resolution": f"{w}x{h}",
                    "transparent": transparent,
                    "prompt": prompt,
                    "exec_ok": final_m.exec_ok,
                    "op_count": final_m.op_count,
                    "palette_colors": final_m.palette_colors,
                    "craft_score": round(final_m.craft_score, 4),
                    "clip_score": round(clip_val, 4) if clip_val is not None else None,
                    "composite_reward": round(final_m.composite_reward, 4),
                    "gen_tokens": gen_tokens,
                    "hit_token_limit": hit_limit,
                    "error": final_m.error,
                    "render_path": render_rel,
                    "raw_generation": gen_text,
                }
                records.append(rec)
                by_cat[cat].append(rec)
                by_res[f"{w}x{h}"].append(rec)

            done_n = min(batch_start + bs, len(rows))
            recent = records[-len(batch_rows) :]
            n_ok = sum(1 for r in recent if r["exec_ok"])
            avg_comp = sum(r["composite_reward"] for r in recent) / len(recent)
            print(f"[seed={seed} {done_n}/{len(rows)}] exec_ok={n_ok}/{len(recent)} avg_comp={avg_comp:.3f}", flush=True)

    def _agg(items: list[dict[str, Any]]) -> dict[str, float]:
        n = max(1, len(items))
        clips = [float(x["clip_score"]) for x in items if x["clip_score"] is not None]
        return {
            "count": float(len(items)),
            "exec_ok_pct": round(100.0 * sum(1 for x in items if x["exec_ok"]) / n, 2),
            "hit_limit_pct": round(100.0 * sum(1 for x in items if x["hit_token_limit"]) / n, 2),
            "avg_ops": round(sum(x["op_count"] for x in items) / n, 1),
            "avg_colors": round(sum(x["palette_colors"] for x in items) / n, 1),
            "craft_score": round(sum(x["craft_score"] for x in items) / n, 4),
            "clip_score_valid": round(sum(clips) / max(1, len(clips)), 4) if clips else 0.0,
            "clip_score_all": round(sum(clips) / n, 4),
            "composite_score": round(sum(x["composite_reward"] for x in items) / n, 4),
        }

    summary = {
        "model": args.model,
        "adapter": args.adapter,
        "seeds": seeds,
        "reasoning_effort": args.reasoning_effort,
        "overall": _agg(records),
        "by_resolution": {k: _agg(v) for k, v in sorted(by_res.items())},
        "by_category": {k: _agg(v) for k, v in sorted(by_cat.items())},
    }

    (args.output_dir / "eval_records.jsonl").write_text(
        "\n".join(json.dumps(r) for r in records) + "\n",
        encoding="utf-8",
    )
    (args.output_dir / "eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if gallery_32:
        save_comparison_sheet(gallery_32, args.output_dir / "gallery_32x32.png", scale=4)
    if gallery_64:
        save_comparison_sheet(gallery_64, args.output_dir / "gallery_64x64.png", scale=2)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
