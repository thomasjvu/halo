"""Blinded Pairwise Multimodal Visual Arena (A vs. B side-by-side judge with randomized Left/Right swap).

Compares two completed eval runs (e.g., Base Inkling-2-Mini vs. Pixel-Inkling v3, or v2 vs. v3) on identical
held-out prompts by compositing their seed-42 renders side-by-side with randomized Left/Right placement
(preventing position bias and identity leakage) and querying a frontier multimodal vision judge (`gpt-6-luna`).
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import os
import random
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw


def _render_pair_card(img_left: Image.Image | None, img_right: Image.Image | None, size: int = 256) -> Image.Image:
    pad = 16
    hdr = 28
    canvas = Image.new("RGB", (size * 2 + pad * 3, size + hdr + pad * 2), (18, 22, 30))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad + size // 2 - 22, 8), "IMAGE A", fill=(180, 220, 255))
    draw.text((pad * 2 + size + size // 2 - 22, 8), "IMAGE B", fill=(255, 210, 160))

    for slot, im in enumerate((img_left, img_right)):
        x0 = pad + slot * (size + pad)
        y0 = hdr + pad
        if im is None:
            draw.rectangle((x0, y0, x0 + size - 1, y0 + size - 1), fill=(40, 22, 26), outline=(180, 60, 60))
            draw.text((x0 + 48, y0 + size // 2 - 6), "[FAILED / BLANK]", fill=(255, 130, 130))
        else:
            bg = Image.new("RGB", (size, size), (42, 46, 58))
            im_rgba = im.convert("RGBA").resize((size, size), resample=Image.Resampling.NEAREST)
            bg.paste(im_rgba, (0, 0), im_rgba)
            canvas.paste(bg, (x0, y0))
    return canvas


def _load_seed_map(eval_dir: Path) -> dict[str, dict[str, Any]]:
    rec_path = eval_dir / "eval_records.jsonl"
    rows = [json.loads(ln) for ln in rec_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    first_seed = rows[0]["seed"]
    out: dict[str, dict[str, Any]] = {}
    for r in rows:
        if r["seed"] == first_seed:
            out[r["id"]] = r
    return out


async def run_arena(
    baseline_dir: Path,
    candidate_dir: Path,
    output_json: Path,
    baseline_name: str = "base",
    candidate_name: str = "v3",
    judge_model: str = "gpt-6-luna",
    concurrency: int = 16,
    seed: int = 1234,
) -> dict[str, Any]:
    from openai import AsyncOpenAI  # noqa: PLC0415

    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is required")
    client = AsyncOpenAI(api_key=api_key, timeout=180.0)

    base_map = _load_seed_map(baseline_dir)
    cand_map = _load_seed_map(candidate_dir)
    common_ids = sorted(set(base_map.keys()) & set(cand_map.keys()))
    rng = random.Random(seed)
    sem = asyncio.Semaphore(concurrency)

    sys_prompt = (
        "You are a strict, impartial 16-bit pixel art critic. You are shown IMAGE A (left) and IMAGE B (right) "
        "generated for the same prompt. If one image is [FAILED / BLANK] and the other is valid, the valid image wins. "
        "Judge strictly on: (1) Prompt faithfulness & immediate recognizability, (2) Pixel-art silhouette & shading craft, "
        "(3) Overall 16-bit visual appeal. Reply with strict JSON only: "
        '{"winner": "A" | "B" | "TIE", "reason": "<one concise sentence>"}'
    )

    records: list[dict[str, Any]] = []

    async def judge_one(pid: str) -> dict[str, Any]:
        rb = base_map[pid]
        rc = cand_map[pid]
        prompt = rb["prompt"]
        cand_is_a = rng.random() < 0.5

        def _resolve_img(eval_dir: Path, rec: dict[str, Any]) -> Image.Image | None:
            if not rec.get("exec_ok") or not rec.get("render_path"):
                return None
            p = Path(rec["render_path"])
            if not p.is_absolute():
                p = eval_dir / p
            return Image.open(p) if p.exists() else None

        im_b = _resolve_img(baseline_dir, rb)
        im_c = _resolve_img(candidate_dir, rc)

        # Deterministic shortcut if one failed and one succeeded
        if (im_b is None) != (im_c is None):
            winner_model = candidate_name if im_c is not None else baseline_name
            return {
                "id": pid,
                "category": rb.get("category", ""),
                "prompt": prompt,
                "winner": winner_model,
                "reason": "One candidate failed to execute/render.",
                "shortcut": True,
            }
        if im_b is None and im_c is None:
            return {"id": pid, "category": rb.get("category", ""), "prompt": prompt, "winner": "TIE", "reason": "Both failed.", "shortcut": True}

        card = _render_pair_card(im_c if cand_is_a else im_b, im_b if cand_is_a else im_c)
        buf = io.BytesIO()
        card.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")

        async with sem:
            resp = await client.chat.completions.create(
                model=judge_model,
                messages=[
                    {"role": "system", "content": sys_prompt},
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}", "detail": "high"}},
                            {"type": "text", "text": f"Prompt ({rb['resolution']}): {prompt}\nWhich image is better pixel art for this prompt: A, B, or TIE?"},
                        ],
                    },
                ],
                max_completion_tokens=400,
                response_format={"type": "json_object"},
            )
        raw = resp.choices[0].message.content or "{}"
        try:
            parsed = json.loads(raw)
        except Exception:
            parsed = {"winner": "TIE", "reason": raw[:120]}
        w_letter = str(parsed.get("winner", "TIE")).strip().upper()
        if w_letter == "A":
            winner_model = candidate_name if cand_is_a else baseline_name
        elif w_letter == "B":
            winner_model = baseline_name if cand_is_a else candidate_name
        else:
            winner_model = "TIE"
        return {
            "id": pid,
            "category": rb.get("category", ""),
            "prompt": prompt,
            "cand_was_A": cand_is_a,
            "winner": winner_model,
            "reason": str(parsed.get("reason", ""))[:200],
            "shortcut": False,
        }

    records = await asyncio.gather(*(judge_one(pid) for pid in common_ids))
    n = max(1, len(records))
    cand_wins = sum(1 for r in records if r["winner"] == candidate_name)
    base_wins = sum(1 for r in records if r["winner"] == baseline_name)
    ties = sum(1 for r in records if r["winner"] == "TIE")
    non_tie = max(1, cand_wins + base_wins)

    summary = {
        "baseline": baseline_name,
        "candidate": candidate_name,
        "judge_model": judge_model,
        "n": len(records),
        "candidate_wins": cand_wins,
        "baseline_wins": base_wins,
        "ties": ties,
        "candidate_win_rate_pct": round(100.0 * cand_wins / n, 2),
        "candidate_win_rate_ex_ties_pct": round(100.0 * cand_wins / non_tie, 2),
        "records": records,
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {k: v for k, v in summary.items() if k != "records"},
            indent=2,
        ),
        flush=True,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Blinded Pairwise Multimodal Visual Arena.")
    parser.add_argument("--baseline_dir", type=Path, required=True)
    parser.add_argument("--candidate_dir", type=Path, required=True)
    parser.add_argument("--output_json", type=Path, required=True)
    parser.add_argument("--baseline_name", type=str, default="base")
    parser.add_argument("--candidate_name", type=str, default="v3")
    parser.add_argument("--judge_model", type=str, default="gpt-6-luna")
    args = parser.parse_args()
    asyncio.run(
        run_arena(
            args.baseline_dir,
            args.candidate_dir,
            args.output_json,
            baseline_name=args.baseline_name,
            candidate_name=args.candidate_name,
            judge_model=args.judge_model,
        )
    )


if __name__ == "__main__":
    main()
