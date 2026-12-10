"""Evaluate Inkling-2-Mini's Multimodal Visual Self-Refinement (Turn-1 PNG -> Vision Tower -> Turn-2 Script).

Reads seed-42 Turn-1 records from any completed `eval_canvas` directory, passes the rendered Turn-1
PNG image + Turn-1 PixelCanvas script back into Inkling-2-Mini's native vision tower via
AutoProcessor + AutoModelForImageTextToText, executes Turn-2, and logs Turn-1 vs. Turn-2 lift
on exec_ok, craft_score, CLIP ViT-L/14-336, and composite_reward + side-by-side PNG pairs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor

from pixel_inkling.canvas import extract_python_code
from pixel_inkling.canvas_verifier import verify_canvas_script
from pixel_inkling.codec import render_rgba
from pixel_inkling.eval_canvas import _extract_final_channel
from pixel_inkling.eval_pixel_inkling import CLIPScorer, load_inkling_model
from pixel_inkling.visual_refine import (
    VISUAL_REFINE_SYSTEM_PROMPT,
    build_visual_refine_user_text,
    render_inspection_png,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Multimodal Turn-1 -> Turn-2 Visual Self-Refinement.")
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--adapter", type=str, default="")
    parser.add_argument("--turn1_eval_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--max_items", type=int, default=55)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--max_new_tokens", type=int, default=1536)
    parser.add_argument("--temperature", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    records_path = args.turn1_eval_dir / "eval_records.jsonl"
    all_rows = [json.loads(ln) for ln in records_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    first_seed = all_rows[0]["seed"]
    rows = [r for r in all_rows if r["seed"] == first_seed][: args.max_items]
    print(
        f"Evaluating Multimodal Visual Self-Refinement on {len(rows)} Turn-1 items "
        f"(seed={first_seed}, batch_size={args.batch_size})...",
        flush=True,
    )

    model, tokenizer = load_inkling_model(args.model, adapter_path=args.adapter or None)
    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True)
    if hasattr(processor, "tokenizer") and processor.tokenizer is not None:
        processor.tokenizer.padding_side = "left"
        if processor.tokenizer.pad_token_id is None:
            processor.tokenizer.pad_token_id = processor.tokenizer.eos_token_id
    scorer = CLIPScorer(device="cuda" if torch.cuda.is_available() else "cpu")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pairs_dir = args.output_dir / "pairs"
    pairs_dir.mkdir(exist_ok=True)
    out_jsonl = args.output_dir / "visual_refine_records.jsonl"
    out_jsonl.write_text("", encoding="utf-8")

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    def _run_vlm_batch(batch_msgs: list[list[dict[str, Any]]]) -> list[str]:
        try:
            try:
                inputs = processor.apply_chat_template(
                    batch_msgs,
                    add_generation_prompt=True,
                    tokenize=True,
                    padding=True,
                    return_dict=True,
                    return_tensors="pt",
                    reasoning_effort="low",
                ).to(model.device)
            except TypeError:
                inputs = processor.apply_chat_template(
                    batch_msgs,
                    add_generation_prompt=True,
                    tokenize=True,
                    padding=True,
                    return_dict=True,
                    return_tensors="pt",
                ).to(model.device)
            prompt_len = inputs["input_ids"].shape[1]
            with torch.inference_mode():
                out = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=args.temperature > 0.0,
                    temperature=args.temperature if args.temperature > 0.0 else None,
                    top_p=0.95 if args.temperature > 0.0 else None,
                    pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
            texts = []
            for j in range(out.shape[0]):
                gen_ids = out[j, prompt_len:]
                raw_t2 = tokenizer.decode(gen_ids, skip_special_tokens=False)
                clean_t2 = tokenizer.decode(gen_ids, skip_special_tokens=True)
                texts.append(_extract_final_channel(raw_t2, clean_t2))
            torch.cuda.empty_cache()
            return texts
        except Exception as exc:
            print(f"[vref] batched generation fallback to 1-by-1 ({type(exc).__name__}: {exc})", flush=True)
            torch.cuda.empty_cache()
            texts = []
            for single_msg in batch_msgs:
                try:
                    inputs = processor.apply_chat_template(
                        single_msg,
                        add_generation_prompt=True,
                        tokenize=True,
                        return_dict=True,
                        return_tensors="pt",
                        reasoning_effort="low",
                    ).to(model.device)
                except TypeError:
                    inputs = processor.apply_chat_template(
                        single_msg,
                        add_generation_prompt=True,
                        tokenize=True,
                        return_dict=True,
                        return_tensors="pt",
                    ).to(model.device)
                prompt_len = inputs["input_ids"].shape[1]
                with torch.inference_mode():
                    out = model.generate(
                        **inputs,
                        max_new_tokens=args.max_new_tokens,
                        do_sample=args.temperature > 0.0,
                        temperature=args.temperature if args.temperature > 0.0 else None,
                        top_p=0.95 if args.temperature > 0.0 else None,
                        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                        eos_token_id=tokenizer.eos_token_id,
                    )
                gen_ids = out[0, prompt_len:]
                raw_t2 = tokenizer.decode(gen_ids, skip_special_tokens=False)
                clean_t2 = tokenizer.decode(gen_ids, skip_special_tokens=True)
                texts.append(_extract_final_channel(raw_t2, clean_t2))
                torch.cuda.empty_cache()
            return texts

    results: list[dict[str, Any]] = []
    bs = max(1, int(args.batch_size))
    for b_start in range(0, len(rows), bs):
        batch_rows = rows[b_start : b_start + bs]
        batch_msgs: list[list[dict[str, Any]]] = []
        batch_meta: list[tuple[int, dict[str, Any], int, int, bool, Image.Image]] = []

        for offset, r in enumerate(batch_rows):
            idx = b_start + offset
            w, h = (int(x) for x in str(r["resolution"]).split("x"))
            transparent = bool(r.get("transparent", True))
            prompt = r["prompt"]
            t1_code = extract_python_code(r.get("raw_generation", ""))
            exec1, m1 = verify_canvas_script(t1_code, width=w, height=h, transparent=transparent)
            inspect_img = render_inspection_png(exec1.image if exec1.ok else None, w, h)
            user_text = build_visual_refine_user_text(
                prompt, w, h, transparent, t1_code, error="" if exec1.ok else m1.error
            )
            batch_msgs.append(
                [
                    {"role": "system", "content": VISUAL_REFINE_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": inspect_img},
                            {"type": "text", "text": user_text},
                        ],
                    },
                ]
            )
            batch_meta.append((idx, r, w, h, transparent, inspect_img))

        t2_texts = _run_vlm_batch(batch_msgs)

        batch_results: list[dict[str, Any]] = []
        for (idx, r, w, h, transparent, inspect_img), t2_text in zip(batch_meta, t2_texts, strict=True):
            prompt = r["prompt"]
            t1_clip = r.get("clip_score")
            t1_comp = float(r.get("composite_reward", 0.0))
            t2_code = extract_python_code(t2_text)
            exec2, _ = verify_canvas_script(t2_code, width=w, height=h, transparent=transparent)
            t2_clip: float | None = None
            if exec2.ok and exec2.image is not None:
                arr2 = np.asarray(exec2.image, dtype=np.uint8)
                rgb2 = render_rgba(arr2, scale=max(1, 256 // max(w, h)), background=(128, 128, 128))
                t2_clip = scorer.score(rgb2, prompt)
                im2_insp = render_inspection_png(exec2.image, w, h)
                side = Image.new("RGB", (inspect_img.width * 2 + 8, inspect_img.height), (20, 22, 30))
                side.paste(inspect_img, (0, 0))
                side.paste(im2_insp, (inspect_img.width + 8, 0))
                side.save(pairs_dir / f"pair_{idx:03d}_{w}x{h}.png")

            _, m2 = verify_canvas_script(t2_code, width=w, height=h, transparent=transparent, clip_score=t2_clip)
            best_comp = max(t1_comp, float(m2.composite_reward))
            rec = {
                "id": r.get("id", str(idx)),
                "resolution": r["resolution"],
                "prompt": prompt,
                "t1_exec_ok": bool(r["exec_ok"]),
                "t2_exec_ok": bool(m2.exec_ok),
                "t1_craft": round(float(r["craft_score"]), 4),
                "t2_craft": round(float(m2.craft_score), 4),
                "t1_clip": t1_clip,
                "t2_clip": round(t2_clip, 4) if t2_clip is not None else None,
                "t1_composite": round(t1_comp, 4),
                "t2_composite": round(float(m2.composite_reward), 4),
                "best_composite": round(best_comp, 4),
                "improved": bool(m2.composite_reward > t1_comp + 0.005),
                "t2_text": t2_text,
            }
            results.append(rec)
            batch_results.append(rec)

        with out_jsonl.open("a", encoding="utf-8") as f:
            for rec in batch_results:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        print(
            f"[vref eval {len(results)}/{len(rows)}] t1_comp={np.mean([x['t1_composite'] for x in results]):.4f} "
            f"-> t2_comp={np.mean([x['t2_composite'] for x in results]):.4f} "
            f"(best={np.mean([x['best_composite'] for x in results]):.4f})",
            flush=True,
        )

    n = max(1, len(results))
    summary = {
        "n": len(results),
        "t1_exec_ok_pct": round(100.0 * sum(1 for x in results if x["t1_exec_ok"]) / n, 2),
        "t2_exec_ok_pct": round(100.0 * sum(1 for x in results if x["t2_exec_ok"]) / n, 2),
        "t1_mean_craft": round(sum(x["t1_craft"] for x in results) / n, 4),
        "t2_mean_craft": round(sum(x["t2_craft"] for x in results) / n, 4),
        "t1_mean_clip_all": round(sum(float(x["t1_clip"] or 0.0) for x in results) / n, 4),
        "t2_mean_clip_all": round(sum(float(x["t2_clip"] or 0.0) for x in results) / n, 4),
        "t1_mean_composite": round(sum(x["t1_composite"] for x in results) / n, 4),
        "t2_mean_composite": round(sum(x["t2_composite"] for x in results) / n, 4),
        "best_of_2_composite": round(sum(x["best_composite"] for x in results) / n, 4),
        "pct_improved": round(100.0 * sum(1 for x in results if x["improved"]) / n, 2),
    }
    (args.output_dir / "visual_refine_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
