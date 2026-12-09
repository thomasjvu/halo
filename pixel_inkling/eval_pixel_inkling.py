"""Reproducible 3-seed evaluation harness for Pixel-Inkling (Base vs. SFT vs. SFT+RL).

Runs on any HuggingFace model ID or local checkpoint (+ optional LoRA adapter),
renders generated PX1 sprites, computes deterministic structural validity + SigLIP
visual-text alignment, and writes machine-readable metrics + visual PNG galleries.

Usage:
    python -m pixel_inkling.eval_pixel_inkling \
        --model thinkingmachines/Inkling-2-Mini \
        --adapter /mnt/halo/checkpoints/inkling2-mini-pixel-sft \
        --eval_data /mnt/halo/data/pixel_inkling_v1/eval_prompts.jsonl \
        --seeds 42,43,44 \
        --output_dir /tmp/pixel_inkling_eval
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from pixel_inkling.codec import render_rgba, save_comparison_sheet
from pixel_inkling.prompts import SYSTEM_PROMPT, build_text_to_sprite_prompt
from pixel_inkling.verifier import verify_px1


class CLIPScorer:
    """Computes cosine similarity between rendered pixel art PNGs and text prompts using CLIP ViT-L/14-336.

    Uses a pure BPE tokenizer (no sentencepiece dependency) so it runs unmodified in the stock Halo image.
    """

    def __init__(self, model_id: str = "openai/clip-vit-large-patch14-336", device: str = "cuda") -> None:
        from transformers import CLIPModel, CLIPProcessor  # noqa: PLC0415

        self.device = device
        self.processor = CLIPProcessor.from_pretrained(model_id)
        self.model = CLIPModel.from_pretrained(model_id, dtype=torch.bfloat16).to(device).eval()

    @torch.inference_mode()
    def score(self, image: Image.Image, prompt: str) -> float:
        inputs = self.processor(
            text=[f"pixel art sprite of {prompt}"],
            images=[image],
            padding=True,
            truncation=True,
            return_tensors="pt",
        ).to(self.device)
        outputs = self.model(**inputs)
        img_emb = outputs.image_embeds / outputs.image_embeds.norm(dim=-1, keepdim=True)
        txt_emb = outputs.text_embeds / outputs.text_embeds.norm(dim=-1, keepdim=True)
        cos = float((img_emb * txt_emb).sum().item())
        # CLIP ViT-L/14 cosine similarity typically spans [0.15, 0.38]; map smoothly to [0, 1].
        return max(0.0, min(1.0, (cos - 0.12) / 0.28))


# Backwards-compatible alias for downstream callers.
SigLIPScorer = CLIPScorer


def load_eval_rows(eval_data: str, max_items: int | None = None) -> list[dict[str, Any]]:
    path = Path(eval_data)
    if path.exists():
        rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    else:
        from datasets import load_dataset  # noqa: PLC0415

        repo_id, _, split = eval_data.partition("@")
        ds = load_dataset(repo_id, split=split or "eval")
        rows = list(ds)
    return rows[:max_items] if max_items is not None else rows


def load_inkling_model(model_id: str, adapter_path: str | None = None):
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer  # noqa: PLC0415

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = "<|endoftext|>"

    try:
        model = AutoModelForImageTextToText.from_pretrained(
            model_id,
            dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
    except Exception:
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
    if adapter_path:
        from peft import PeftModel  # noqa: PLC0415

        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    return model, tokenizer


@torch.inference_mode()
def generate_px1_batch(
    model: Any,
    tokenizer: Any,
    items: list[tuple[str, int, int, int, bool]],
    seed: int,
    max_new_tokens: int,
    temperature: float,
) -> list[tuple[str, int, bool]]:
    """Generate a batch of PX1 sprites/scenes in parallel with left-padding."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    tokenizer.padding_side = "left"
    prompts = [
        tokenizer.apply_chat_template(
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_text_to_sprite_prompt(caption, w, h, max_colors, transparent)},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        for caption, w, h, max_colors, transparent in items
    ]
    inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
    prompt_len = int(inputs["input_ids"].shape[1])

    out_ids = model.generate(
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        tokenizer=tokenizer,
        stop_strings=["</pixel_art>"],
        max_new_tokens=max_new_tokens,
        do_sample=temperature > 0.0,
        temperature=temperature if temperature > 0.0 else None,
        top_p=0.95 if temperature > 0.0 else None,
        pad_token_id=tokenizer.pad_token_id,
    )

    results: list[tuple[str, int, bool]] = []
    pad_id = tokenizer.pad_token_id
    for i in range(len(items)):
        gen_ids = out_ids[i, prompt_len:]
        if pad_id is not None:
            non_pad = int((gen_ids != pad_id).sum().item())
        else:
            non_pad = int(gen_ids.shape[0])
        text = tokenizer.decode(gen_ids, skip_special_tokens=True)
        # Trim any trailing text after closing tag in case another batch item kept decoding.
        end_idx = text.find("</pixel_art>")
        if end_idx != -1:
            text = text[: end_idx + len("</pixel_art>")]
        hit_limit = non_pad >= max_new_tokens and end_idx == -1
        results.append((text, non_pad, hit_limit))
    return results


@torch.inference_mode()
def generate_px1(
    model: Any,
    tokenizer: Any,
    caption: str,
    width: int,
    height: int,
    max_colors: int,
    seed: int,
    max_new_tokens: int,
    temperature: float,
) -> tuple[str, int, bool]:
    return generate_px1_batch(
        model=model,
        tokenizer=tokenizer,
        items=[(caption, width, height, max_colors, True)],
        seed=seed,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
    )[0]


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Inkling-2-Mini on multi-res Pixel Art.")
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--adapter", type=str, default="")
    parser.add_argument("--eval_data", type=str, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--seeds", type=str, default="42,43,44")
    parser.add_argument("--max_items", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_new_tokens", type=int, default=1536)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--skip_siglip", action="store_true", help="Skip CLIP visual scoring (structural only)")
    args = parser.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    rows = load_eval_rows(args.eval_data, max_items=args.max_items)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    renders_dir = args.output_dir / "renders"
    renders_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading model {args.model} (adapter={args.adapter or 'none'})...", flush=True)
    model, tokenizer = load_inkling_model(args.model, adapter_path=args.adapter or None)
    siglip = None if args.skip_siglip else CLIPScorer(device="cuda" if torch.cuda.is_available() else "cpu")

    per_seed_records: list[dict[str, Any]] = []
    by_res: dict[str, list[dict[str, Any]]] = defaultdict(list)
    sample_images: list[Image.Image] = []

    bs = max(1, int(args.batch_size))
    for seed in seeds:
        for batch_start in range(0, len(rows), bs):
            batch_rows = rows[batch_start : batch_start + bs]
            batch_items = [
                (
                    r["caption"],
                    int(r["width"]),
                    int(r["height"]),
                    int(r.get("max_colors", 24)),
                    bool(r.get("transparent", True)),
                )
                for r in batch_rows
            ]
            batch_outs = generate_px1_batch(
                model=model,
                tokenizer=tokenizer,
                items=batch_items,
                seed=seed + batch_start,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
            )

            for offset, (row, (gen_text, gen_tokens, hit_limit)) in enumerate(zip(batch_rows, batch_outs, strict=True)):
                idx = batch_start + offset
                w, h = int(row["width"]), int(row["height"])
                max_colors = int(row.get("max_colors", 24))
                caption = row["caption"]

                parsed, _ = verify_px1(gen_text, expected_width=w, expected_height=h, max_colors=max_colors)
                vis_score: float | None = None
                render_rel: str | None = None
                if parsed.grid is not None:
                    rendered_rgb = render_rgba(
                        parsed.grid, scale=max(1, 256 // max(w, h)), background=(128, 128, 128)
                    )
                    if siglip is not None:
                        vis_score = siglip.score(rendered_rgb, caption)
                    if seed == seeds[0] and idx < 24:
                        out_png = renders_dir / f"seed{seed}_{idx:03d}_{w}x{h}.png"
                        render_rgba(parsed.grid, scale=max(1, 256 // max(w, h))).save(out_png)
                        render_rel = str(out_png.relative_to(args.output_dir))
                        if len(sample_images) < 12:
                            sample_images.append(render_rgba(parsed.grid, scale=1))

                _, final_metrics = verify_px1(
                    gen_text,
                    expected_width=w,
                    expected_height=h,
                    max_colors=max_colors,
                    visual_alignment_score=vis_score,
                )

                rec = {
                    "seed": seed,
                    "id": row.get("id", str(idx)),
                    "resolution": f"{w}x{h}",
                    "caption": caption,
                    "strict_valid": final_metrics.strict_valid,
                    "parseable": final_metrics.parseable,
                    "width_accuracy": final_metrics.width_accuracy,
                    "height_accuracy": final_metrics.height_accuracy,
                    "structural_score": final_metrics.structural_score,
                    "siglip_score": vis_score,
                    "composite_reward": final_metrics.composite_reward,
                    "error_count": final_metrics.error_count,
                    "gen_tokens": gen_tokens,
                    "hit_token_limit": hit_limit,
                    "render_path": render_rel,
                    "raw_generation": gen_text,
                }
                per_seed_records.append(rec)
                by_res[f"{w}x{h}"].append(rec)

            done_n = min(batch_start + bs, len(rows))
            batch_strict = sum(1 for r in per_seed_records[-len(batch_rows) :] if r["strict_valid"])
            batch_struct = sum(r["structural_score"] for r in per_seed_records[-len(batch_rows) :]) / len(batch_rows)
            print(
                f"[seed={seed} {done_n}/{len(rows)}] "
                f"batch_strict={batch_strict}/{len(batch_rows)} avg_struct={batch_struct:.3f}",
                flush=True,
            )

    def _agg(items: list[dict[str, Any]]) -> dict[str, float]:
        n = max(1, len(items))
        sig_vals = [x["siglip_score"] for x in items if x["siglip_score"] is not None]
        return {
            "count": float(len(items)),
            "strict_valid_pct": round(100.0 * sum(1 for x in items if x["strict_valid"]) / n, 2),
            "parseable_pct": round(100.0 * sum(1 for x in items if x["parseable"]) / n, 2),
            "structural_score": round(sum(x["structural_score"] for x in items) / n, 4),
            "siglip_score": round(sum(sig_vals) / max(1, len(sig_vals)), 4) if sig_vals else 0.0,
            "composite_score": round(sum(x["composite_reward"] for x in items) / n, 4),
        }

    summary = {
        "model": args.model,
        "adapter": args.adapter,
        "seeds": seeds,
        "overall": _agg(per_seed_records),
        "by_resolution": {res: _agg(items) for res, items in sorted(by_res.items())},
    }

    (args.output_dir / "eval_records.jsonl").write_text(
        "\n".join(json.dumps(r) for r in per_seed_records) + "\n",
        encoding="utf-8",
    )
    (args.output_dir / "eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if sample_images:
        save_comparison_sheet(sample_images, args.output_dir / "sample_sheet.png", scale=4)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
