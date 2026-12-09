"""Build deduplicated multi-resolution (32x32 + 64x64) MIT/Apache-2.0 PX1 datasets for Halo SFT & eval.

Clean open-license sources:
  - 32x32 transparent sprites: azygod/pixelart-172k (MIT)
  - 64x64 audited transparent sprites: ProbablyHumanAB/moss-pixelart-64 (Apache-2.0, #FF00FF chroma-keyed)
  - 64x64 16-bit full-frame landscapes: cosmicproc/pixel-art-landscapes-20k (Apache-2.0)

Usage:
    python -m pixel_inkling.dataset_builder \
        --output_dir /mnt/halo/data/pixel_inkling_v2 \
        --n_32 14000 --n_64_sprites 452 --n_64_landscapes 5500 \
        --eval_32 30 --eval_64_sprites 15 --eval_64_landscapes 30 \
        --push_to_hub thomasjvu/pixel-inkling-v2 --private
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
    return " ".join(text.lower().strip().split())


def chroma_key_magenta(image: Image.Image, tolerance: int = 24) -> Image.Image:
    """Convert uniform #FF00FF magenta background pixels into crisp RGBA transparency."""
    arr = np.asarray(image.convert("RGBA"), dtype=np.uint8).copy()
    is_magenta = (
        (arr[:, :, 0] >= 255 - tolerance)
        & (arr[:, :, 1] <= tolerance)
        & (arr[:, :, 2] >= 255 - tolerance)
    )
    arr[is_magenta] = (0, 0, 0, 0)
    return Image.fromarray(arr, mode="RGBA")


def _clean_moss_caption(text: str) -> str:
    """Strip moss-pixelart-64's generation-instruction boilerplate to keep the clean subject/pose prompt."""
    cut = text.find("Use a compact silhouette")
    if cut > 15:
        text = text[:cut].strip()
    text = text.replace("A single game sprite designed for a native 64x64 pixel grid, depicting ", "")
    return text.strip()


def _clean_landscape_caption(text: str) -> str:
    """Keep concise 1-2 sentence landscape prompt without redundant boilerplate."""
    text = text.replace("Pixel art landscape, 16-bit game style, crisp hard edges, limited color palette.", "").strip()
    if len(text) > 260:
        first_period = text.find(". ", 90)
        if first_period != -1:
            text = text[: first_period + 1]
    return text.strip()


def process_sprite_record(
    image: Image.Image,
    caption: str,
    target_size: int,
    max_colors: int,
    max_chars: int,
    source_name: str,
    transparent: bool = True,
) -> dict[str, Any] | None:
    """Quantize, encode to PX1, and strictly verify a single pixel-art record."""
    if not caption or len(caption.strip()) < 3:
        return None

    quantized = quantize_sprite(image, target_size=target_size, max_colors=max_colors)
    px1 = encode_px1(quantized, max_colors=max_colors)
    if len(px1) > max_chars:
        return None

    _, metrics = verify_px1(px1, expected_width=target_size, expected_height=target_size, max_colors=max_colors)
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
        "transparent": transparent,
        "palette_count": metrics.palette_count,
        "caption": caption.strip(),
        "dhash": dhash,
        "cap_norm": normalize_caption(caption),
        "px1": px1,
        "px1_chars": len(px1),
        "messages": build_sft_text_messages(
            caption=caption,
            px1=px1,
            width=target_size,
            height=target_size,
            max_colors=max_colors,
            transparent=transparent,
        ),
    }


def collect_azygod_32(
    limit: int,
    seen_dhashes: set[str],
    seen_captions: set[str],
    seed: int,
) -> list[dict[str, Any]]:
    from datasets import load_dataset  # noqa: PLC0415

    ds = load_dataset("azygod/pixelart-172k", split="train", streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=4000)
    records: list[dict[str, Any]] = []
    for row in ds:
        if len(records) >= limit:
            break
        img = row.get("image")
        cap = (row.get("caption") or row.get("text") or "").strip()
        if not isinstance(img, Image.Image) or not cap:
            continue
        cap_norm = normalize_caption(cap)
        if cap_norm in seen_captions:
            continue
        rec = process_sprite_record(
            image=img,
            caption=cap,
            target_size=32,
            max_colors=24,
            max_chars=3200,
            source_name="pixelart-172k",
            transparent=True,
        )
        if rec is None or rec["dhash"] in seen_dhashes:
            continue
        seen_dhashes.add(rec["dhash"])
        seen_captions.add(cap_norm)
        records.append(rec)
    return records


def collect_moss_64(
    split: str,
    limit: int,
    seen_dhashes: set[str],
    seen_captions: set[str],
) -> list[dict[str, Any]]:
    from datasets import load_dataset  # noqa: PLC0415

    ds = load_dataset("ProbablyHumanAB/moss-pixelart-64", split=split)
    records: list[dict[str, Any]] = []
    for row in ds:
        if len(records) >= limit:
            break
        img = row.get("image")
        raw_cap = (row.get("text") or "").strip()
        if not isinstance(img, Image.Image) or not raw_cap:
            continue
        cap = _clean_moss_caption(raw_cap)
        cap_norm = normalize_caption(cap)
        if cap_norm in seen_captions:
            continue
        keyed = chroma_key_magenta(img)
        rec = process_sprite_record(
            image=keyed,
            caption=cap,
            target_size=64,
            max_colors=24,
            max_chars=8500,
            source_name="moss-pixelart-64",
            transparent=True,
        )
        if rec is None or rec["dhash"] in seen_dhashes:
            continue
        seen_dhashes.add(rec["dhash"])
        seen_captions.add(cap_norm)
        records.append(rec)
    return records


def collect_landscapes_64(
    limit: int,
    seen_dhashes: set[str],
    seen_captions: set[str],
    seed: int,
) -> list[dict[str, Any]]:
    from datasets import load_dataset  # noqa: PLC0415

    ds = load_dataset("cosmicproc/pixel-art-landscapes-20k", split="train", streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=2000)
    records: list[dict[str, Any]] = []
    for row in ds:
        if len(records) >= limit:
            break
        img = row.get("image_processed_64")
        raw_cap = (row.get("prompt") or "").strip()
        if not isinstance(img, Image.Image) or not raw_cap:
            continue
        cap = _clean_landscape_caption(raw_cap)
        cap_norm = normalize_caption(cap)
        if cap_norm in seen_captions:
            continue
        rec = process_sprite_record(
            image=img,
            caption=cap,
            target_size=64,
            max_colors=24,
            max_chars=11000,
            source_name="landscapes-64",
            transparent=False,
        )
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
    parser = argparse.ArgumentParser(description="Build multi-res 32x32 + 64x64 Pixel-Inkling SFT & eval datasets.")
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--n_32", type=int, default=14000, help="32x32 train sprites (MIT azygod/pixelart-172k)")
    parser.add_argument("--n_64_sprites", type=int, default=452, help="64x64 train sprites (Apache-2.0 moss-pixelart-64)")
    parser.add_argument("--moss_oversample", type=int, default=2, help="Repeat factor for high-craft 64x64 moss sprites")
    parser.add_argument("--n_64_landscapes", type=int, default=5500, help="64x64 train landscapes (Apache-2.0)")
    parser.add_argument("--eval_32", type=int, default=30)
    parser.add_argument("--eval_64_sprites", type=int, default=15)
    parser.add_argument("--eval_64_landscapes", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--push_to_hub", type=str, default="")
    parser.add_argument("--private", action="store_true")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    seen_dhashes: set[str] = set()
    seen_captions: set[str] = set()

    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    source_stats: dict[str, dict[str, Any]] = {}

    if args.n_32 > 0 or args.eval_32 > 0:
        print(f"Collecting {args.n_32 + args.eval_32} 32x32 sprites from azygod/pixelart-172k...", flush=True)
        items = collect_azygod_32(args.n_32 + args.eval_32, seen_dhashes, seen_captions, seed=args.seed)
        rng.shuffle(items)
        eval_part = items[: args.eval_32]
        train_part = items[args.eval_32 :]
        train_rows.extend(train_part)
        eval_rows.extend(eval_part)
        source_stats["32x32_sprites"] = {
            "train": len(train_part),
            "eval": len(eval_part),
            "avg_px1_chars": round(sum(x["px1_chars"] for x in items) / max(1, len(items)), 1),
        }

    if args.n_64_sprites > 0 or args.eval_64_sprites > 0:
        print("Collecting 64x64 sprites from ProbablyHumanAB/moss-pixelart-64 (train & validation)...", flush=True)
        moss_val = collect_moss_64("validation", args.eval_64_sprites, seen_dhashes, seen_captions)
        moss_train = collect_moss_64("train", args.n_64_sprites, seen_dhashes, seen_captions)
        eval_rows.extend(moss_val)
        for _ in range(max(1, args.moss_oversample)):
            train_rows.extend(moss_train)
        all_moss = moss_train + moss_val
        source_stats["64x64_sprites"] = {
            "train_unique": len(moss_train),
            "train_with_oversample": len(moss_train) * max(1, args.moss_oversample),
            "eval": len(moss_val),
            "avg_px1_chars": round(sum(x["px1_chars"] for x in all_moss) / max(1, len(all_moss)), 1),
        }

    if args.n_64_landscapes > 0 or args.eval_64_landscapes > 0:
        print(
            f"Collecting {args.n_64_landscapes + args.eval_64_landscapes} 64x64 landscapes from cosmicproc/pixel-art-landscapes-20k...",
            flush=True,
        )
        items = collect_landscapes_64(
            args.n_64_landscapes + args.eval_64_landscapes, seen_dhashes, seen_captions, seed=args.seed + 1
        )
        rng.shuffle(items)
        eval_part = items[: args.eval_64_landscapes]
        train_part = items[args.eval_64_landscapes :]
        train_rows.extend(train_part)
        eval_rows.extend(eval_part)
        source_stats["64x64_landscapes"] = {
            "train": len(train_part),
            "eval": len(eval_part),
            "avg_px1_chars": round(sum(x["px1_chars"] for x in items) / max(1, len(items)), 1),
        }

    rng.shuffle(train_rows)

    # Strict disjointness check between train and eval.
    train_dhashes = {r["dhash"] for r in train_rows}
    eval_dhashes = {r["dhash"] for r in eval_rows}
    assert train_dhashes.isdisjoint(eval_dhashes), "Found dHash overlap between train and eval!"
    train_caps = {r["cap_norm"] for r in train_rows}
    eval_caps = {r["cap_norm"] for r in eval_rows}
    assert train_caps.isdisjoint(eval_caps), "Found caption overlap between train and eval!"

    def _to_public_row(r: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": r["id"],
            "source": r["source"],
            "width": r["width"],
            "height": r["height"],
            "max_colors": r["max_colors"],
            "transparent": r["transparent"],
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
        "sources": source_stats,
    }
    (args.output_dir / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"Saved multi-res dataset to {args.output_dir}:\n{json.dumps(stats, indent=2)}", flush=True)

    if args.push_to_hub:
        from datasets import Dataset, DatasetDict  # noqa: PLC0415

        dd = DatasetDict(
            {
                "train": Dataset.from_list(sft_train),
                "eval": Dataset.from_list(sft_eval),
            }
        )
        dd.push_to_hub(args.push_to_hub, private=args.private)
        print(f"Pushed dataset to https://huggingface.co/datasets/{args.push_to_hub}", flush=True)


if __name__ == "__main__":
    main()
