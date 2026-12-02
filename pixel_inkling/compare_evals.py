"""Compare two Pixel-Inkling eval runs (e.g., Base vs. SFT) on paired items & render side-by-side sheets.

Usage:
    python -m pixel_inkling.compare_evals \
        --baseline_dir /mnt/halo/evals/base \
        --candidate_dir /mnt/halo/evals/sft \
        --output_dir /tmp/pixel_inkling_compare
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from PIL import Image


def _load_records(eval_dir: Path) -> dict[tuple[int, str], dict[str, Any]]:
    records_path = eval_dir / "eval_records.jsonl"
    out: dict[tuple[int, str], dict[str, Any]] = {}
    for ln in records_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        row = json.loads(ln)
        out[(int(row["seed"]), str(row["id"]))] = row
    return out


def _make_paired_sheet(
    pairs: list[tuple[Image.Image, Image.Image]],
    out_path: Path,
    tile_size: int = 128,
    padding: int = 8,
) -> Path:
    """Create a vertical 2-column comparison sheet: left=baseline, right=candidate."""
    width = tile_size * 2 + padding * 3
    height = len(pairs) * (tile_size + padding) + padding
    sheet = Image.new("RGBA", (width, height), (28, 30, 38, 255))
    for i, (base_im, cand_im) in enumerate(pairs):
        y = padding + i * (tile_size + padding)
        b = base_im.resize((tile_size, tile_size), resample=Image.Resampling.NEAREST).convert("RGBA")
        c = cand_im.resize((tile_size, tile_size), resample=Image.Resampling.NEAREST).convert("RGBA")
        sheet.alpha_composite(b, dest=(padding, y))
        sheet.alpha_composite(c, dest=(padding * 2 + tile_size, y))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.convert("RGB").save(out_path)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare paired Base vs. Candidate Pixel-Inkling evaluations.")
    parser.add_argument("--baseline_dir", type=Path, required=True)
    parser.add_argument("--candidate_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--max_visual_pairs", type=int, default=12)
    args = parser.parse_args()

    base_map = _load_records(args.baseline_dir)
    cand_map = _load_records(args.candidate_dir)
    shared_keys = sorted(set(base_map.keys()) & set(cand_map.keys()))
    if not shared_keys:
        raise SystemExit("No overlapping (seed, id) pairs found between baseline and candidate.")

    def _mean(rows: list[dict[str, Any]], key: str) -> float:
        vals = [float(r[key]) for r in rows if r.get(key) is not None]
        return round(sum(vals) / max(1, len(vals)), 4) if vals else 0.0

    base_rows = [base_map[k] for k in shared_keys]
    cand_rows = [cand_map[k] for k in shared_keys]

    report = {
        "paired_count": len(shared_keys),
        "baseline": {
            "strict_valid_pct": round(100.0 * sum(1 for r in base_rows if r["strict_valid"]) / len(base_rows), 2),
            "parseable_pct": round(100.0 * sum(1 for r in base_rows if r["parseable"]) / len(base_rows), 2),
            "structural_score": _mean(base_rows, "structural_score"),
            "siglip_score": _mean(base_rows, "siglip_score"),
            "composite_reward": _mean(base_rows, "composite_reward"),
            "hit_token_limit_pct": round(
                100.0 * sum(1 for r in base_rows if r.get("hit_token_limit")) / len(base_rows), 2
            ),
        },
        "candidate": {
            "strict_valid_pct": round(100.0 * sum(1 for r in cand_rows if r["strict_valid"]) / len(cand_rows), 2),
            "parseable_pct": round(100.0 * sum(1 for r in cand_rows if r["parseable"]) / len(cand_rows), 2),
            "structural_score": _mean(cand_rows, "structural_score"),
            "siglip_score": _mean(cand_rows, "siglip_score"),
            "composite_reward": _mean(cand_rows, "composite_reward"),
            "hit_token_limit_pct": round(
                100.0 * sum(1 for r in cand_rows if r.get("hit_token_limit")) / len(cand_rows), 2
            ),
        },
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "comparison_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Build side-by-side visual comparison sheet for available rendered pairs.
    pairs: list[tuple[Image.Image, Image.Image]] = []
    blank = Image.new("RGBA", (64, 64), (48, 32, 32, 255))
    for k in shared_keys:
        if len(pairs) >= args.max_visual_pairs:
            break
        b_rel = base_map[k].get("render_path")
        c_rel = cand_map[k].get("render_path")
        if not b_rel and not c_rel:
            continue
        b_img = Image.open(args.baseline_dir / b_rel) if b_rel and (args.baseline_dir / b_rel).exists() else blank
        c_img = Image.open(args.candidate_dir / c_rel) if c_rel and (args.candidate_dir / c_rel).exists() else blank
        pairs.append((b_img.copy(), c_img.copy()))

    if pairs:
        _make_paired_sheet(pairs, args.output_dir / "base_vs_candidate.png")

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
