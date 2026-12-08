"""Build deduplicated multi-resolution (32x32, 64x64, 128x128) PX1 datasets for Halo SFT & eval.

Usage:
    python -m pixel_inkling.dataset_builder \
        --output_dir ./data/pixel_inkling_v1 \
        --n_32 4000 --n_64 4000 --n_128 2000 \
        --eval_per_res 50 \
        --push_to_hub thomasjvu/pixel-inkling-v1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from pixel_inkling.codec import encode_px1, quantize_sprite
from pixel_inkling.prompts import build_sft_text_messages
from pixel_inkling.verifier import verify_px1


def compute_dhash(image: Image.Image, hash_size: int = 8) -> str:
    """Compute a 64-bit perceptual difference hash (dHash) for near-duplicate removal."""
    gray = image.convert("L").resize((hash_size + 1, hash_size), resample=Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = "".join("1" if b else "0" for b in diff.flatten())
    return f"{int(bits, 2):016x}"


def normalize_caption(text: str) -> str:
    """Normalize caption text for deduplication."""
    return " ".join(text.lower().strip().split())


def _extract_caption(row: dict[str, Any]) -> str:
    for key in ("caption", "text", "prompt", "description", "label", "name"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def _extract_image(row: dict[str, Any]) -> Image.Image | None:
    for key in ("image", "img", "sprite", "png"):
        val = row.get(key)
        if isinstance(val, Image.Image):
            return val
    return None


def process_sprite_record(
    image: Image.Image,
    caption: str,
    target_size: int,
    max_colors: int,
    max_chars: int,
    source_name: str,
) -> dict[str, Any] | None:
    """Quantize, encode to PX1, and verify a single sprite record."""
    if not caption or len(caption.strip()) < 3:
        return None

    quantized = quantize_sprite(image, target_size=target_size, max_colors=max_colors)
    px1 = encode_px1(quantized, max_colors=max_colors)
    if len(px1) > max_chars:
        return None

    _, metrics = verify_px1(px1, expected_width=target_size, expected_height=target_size)
    if not metrics.strict_valid or metrics.foreground_ratio < 0.04 or metrics.palette_count < 3:
        return None

    dhash = compute_dhash(quantized)
    cap_hash = hashlib.sha256(normalize_caption(caption).encode("utf-8")).hexdigest()[:16]
    return {
        "id": f"{source_name}_{target_size}_{dhash}_{cap_hash}",
        "source": source_name,
        "width": target_size,
        "height": target_size,
        "max_colors": max_colors,
        "palette_count": metrics.palette_count,
        "caption": caption.strip(),
        "dhash": dhash,
        "cap_norm": normalize_caption(caption),
        "px1": px1,
        "px1_chars": len(px1),
        "messages": build_sft_text_messages(caption, px1, target_size, target_size, max_colors),
    }


def collect_from_hf_dataset(
    repo_id: str,
    split: str,
    target_size: int,
    limit: int,
    max_colors: int,
    max_chars: int,
    seen_dhashes: set[str],
    seen_captions: set[str],
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Stream from a HuggingFace dataset and collect deduplicated PX1 records."""
    from datasets import load_dataset  # noqa: PLC0415

    ds = load_dataset(repo_id, split=split, streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=2000)

    records: list[dict[str, Any]] = []
    source_tag = repo_id.split("/")[-1]

    for row in ds:
        if len(records) >= limit:
            break
        img = _extract_image(row)
        cap = _extract_caption(row)
        if img is None or not cap:
            continue

        cap_norm = normalize_caption(cap)
        if cap_norm in seen_captions:
            continue

        rec = process_sprite_record(
            image=img,
            caption=cap,
            target_size=target_size,
            max_colors=max_colors,
            max_chars=max_chars,
            source_name=source_tag,
        )
        if rec is None:
            continue
        if rec["dhash"] in seen_dhashes:
            continue

        seen_dhashes.add(rec["dhash"])
        seen_captions.add(cap_norm)
        records.append(rec)

    return records


def collect_from_local_dir(
    local_dir: Path,
    target_size: int,
    limit: int,
    max_colors: int,
    max_chars: int,
    seen_dhashes: set[str],
    seen_captions: set[str],
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Collect deduplicated PX1 records from a local CC0/open-license PNG sprite directory."""
    pngs = sorted(local_dir.rglob("*.png"))
    rng = random.Random(seed)
    rng.shuffle(pngs)

    records: list[dict[str, Any]] = []
    for png_path in pngs:
        if len(records) >= limit:
            break
        caption = png_path.stem.replace("_", " ").replace("-", " ").strip()
        cap_norm = normalize_caption(caption)
        if not cap_norm or cap_norm in seen_captions:
            continue
        try:
            with Image.open(png_path) as img:
                rec = process_sprite_record(
                    image=img,
                    caption=caption,
                    target_size=target_size,
                    max_colors=max_colors,
                    max_chars=max_chars,
                    source_name=f"local:{local_dir.name}",
                )
        except Exception:
            continue
        if rec is None or rec["dhash"] in seen_dhashes:
            continue
        seen_dhashes.add(rec["dhash"])
        seen_captions.add(cap_norm)
        records.append(rec)

    return records


def write_jsonl(records: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build multi-resolution Pixel-Inkling SFT & eval datasets.")
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--n_32", type=int, default=4000, help="Number of 32x32 examples (MIT azygod/pixelart-172k)")
    parser.add_argument("--n_64", type=int, default=0, help="Number of 64x64 examples (local CC0 dir or gated HF)")
    parser.add_argument("--n_128", type=int, default=0, help="Number of 128x128 examples (local CC0 dir or gated HF)")
    parser.add_argument("--local_dir", type=Path, default=None, help="Optional local CC0 PNG sprite dir for 64x64/128x128")
    parser.add_argument(
        "--allow_alucard",
        action="store_true",
        help="Explicitly opt into evilsocket/alucard-sprites after verifying attribution/license requirements",
    )
    parser.add_argument("--eval_per_res", type=int, default=50, help="Held-out eval items per resolution")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--push_to_hub", type=str, default="", help="Optional HF dataset repo ID")
    parser.add_argument("--private", action="store_true", help="Keep HF dataset private while iterating")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    seen_dhashes: set[str] = set()
    seen_captions: set[str] = set()

    buckets: dict[int, list[dict[str, Any]]] = {}

    if args.n_32 > 0:
        print(f"Collecting {args.n_32 + args.eval_per_res} 32x32 sprites from azygod/pixelart-172k...")
        buckets[32] = collect_from_hf_dataset(
            repo_id="azygod/pixelart-172k",
            split="train",
            target_size=32,
            limit=args.n_32 + args.eval_per_res,
            max_colors=24,
            max_chars=3500,
            seen_dhashes=seen_dhashes,
            seen_captions=seen_captions,
            seed=args.seed,
        )

    if args.n_64 > 0:
        if args.local_dir is not None:
            print(f"Collecting {args.n_64 + args.eval_per_res} 64x64 sprites from {args.local_dir}...")
            buckets[64] = collect_from_local_dir(
                local_dir=args.local_dir,
                target_size=64,
                limit=args.n_64 + args.eval_per_res,
                max_colors=24,
                max_chars=8000,
                seen_dhashes=seen_dhashes,
                seen_captions=seen_captions,
                seed=args.seed + 1,
            )
        elif args.allow_alucard:
            print(f"Collecting {args.n_64 + args.eval_per_res} 64x64 sprites from evilsocket/alucard-sprites...")
            buckets[64] = collect_from_hf_dataset(
                repo_id="evilsocket/alucard-sprites",
                split="train",
                target_size=64,
                limit=args.n_64 + args.eval_per_res,
                max_colors=24,
                max_chars=8000,
                seen_dhashes=seen_dhashes,
                seen_captions=seen_captions,
                seed=args.seed + 1,
            )
        else:
            raise SystemExit("n_64 > 0 requires --local_dir <cc0_png_dir> or explicit --allow_alucard.")

    if args.n_128 > 0:
        if args.local_dir is not None:
            print(f"Collecting {args.n_128 + args.eval_per_res} 128x128 sprites from {args.local_dir}...")
            buckets[128] = collect_from_local_dir(
                local_dir=args.local_dir,
                target_size=128,
                limit=args.n_128 + args.eval_per_res,
                max_colors=24,
                max_chars=16000,
                seen_dhashes=seen_dhashes,
                seen_captions=seen_captions,
                seed=args.seed + 2,
            )
        elif args.allow_alucard:
            print(f"Collecting {args.n_128 + args.eval_per_res} 128x128 sprites from evilsocket/alucard-sprites...")
            buckets[128] = collect_from_hf_dataset(
                repo_id="evilsocket/alucard-sprites",
                split="train",
                target_size=128,
                limit=args.n_128 + args.eval_per_res,
                max_colors=24,
                max_chars=16000,
                seen_dhashes=seen_dhashes,
                seen_captions=seen_captions,
                seed=args.seed + 2,
            )
        else:
            raise SystemExit("n_128 > 0 requires --local_dir <cc0_png_dir> or explicit --allow_alucard.")

    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []

    for res, items in buckets.items():
        rng.shuffle(items)
        n_eval = min(args.eval_per_res, max(1, len(items) // 10))
        eval_split = items[:n_eval]
        train_split = items[n_eval:]
        print(f"Resolution {res}x{res}: {len(train_split)} train, {len(eval_split)} held-out eval")
        train_rows.extend(train_split)
        eval_rows.extend(eval_split)

    rng.shuffle(train_rows)

    # Double-check zero train/eval overlap by dhash and normalized caption.
    train_dhashes = {r["dhash"] for r in train_rows}
    eval_dhashes = {r["dhash"] for r in eval_rows}
    assert train_dhashes.isdisjoint(eval_dhashes), "Found dHash overlap between train and eval!"
    train_caps = {r["cap_norm"] for r in train_rows}
    eval_caps = {r["cap_norm"] for r in eval_rows}
    assert train_caps.isdisjoint(eval_caps), "Found caption overlap between train and eval!"

    def _to_public_row(r: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": r["id"],
            "width": r["width"],
            "height": r["height"],
            "max_colors": r["max_colors"],
            "caption": r["caption"],
            "reference_px1": r["px1"],
            "messages": r["messages"],
        }

    sft_train = [_to_public_row(r) for r in train_rows]
    sft_eval = [_to_public_row(r) for r in eval_rows]

    write_jsonl(sft_train, args.output_dir / "train_sft.jsonl")
    write_jsonl(sft_eval, args.output_dir / "eval_prompts.jsonl")

    stats = {
        "total_train": len(sft_train),
        "total_eval": len(sft_eval),
        "by_resolution": {
            str(res): {
                "count": len(items),
                "avg_px1_chars": round(sum(x["px1_chars"] for x in items) / max(1, len(items)), 1),
            }
            for res, items in buckets.items()
        },
    }
    (args.output_dir / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"Saved dataset to {args.output_dir}: {json.dumps(stats, indent=2)}")

    if args.push_to_hub:
        from datasets import Dataset, DatasetDict  # noqa: PLC0415

        dd = DatasetDict(
            {
                "train": Dataset.from_list(sft_train),
                "eval": Dataset.from_list(sft_eval),
            }
        )
        dd.push_to_hub(args.push_to_hub, private=args.private)
        print(f"Pushed dataset to https://huggingface.co/datasets/{args.push_to_hub}")


if __name__ == "__main__":
    main()
