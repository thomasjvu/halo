"""Held-out evaluation for Pixel-Inkling Studio bonus skills (4-dir anime sheets, animations, edits)
plus a deterministic 30-item General QA / Reasoning non-regression benchmark.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import torch

from pixel_inkling.anim_and_edit import (
    ANIM_SYSTEM_PROMPT,
    build_anim_user_prompt,
    execute_anim_script,
    save_gif,
)
from pixel_inkling.canvas import extract_python_code
from pixel_inkling.canvas_grpo_sampler import _generate_messages_batch
from pixel_inkling.codec import render_rgba
from pixel_inkling.eval_pixel_inkling import CLIPScorer, load_inkling_model
from pixel_inkling.lpc_rig import (
    LPC_RIG_SYSTEM_PROMPT,
    build_lpc_rig_user_prompt,
    execute_lpc_rig_script,
)
from pixel_inkling.spritesheet_4dir import (
    SHEET4DIR_SYSTEM_PROMPT,
    build_4dir_user_prompt,
    execute_4dir_sheet,
    render_4x4_sheet,
)

# 30 deterministic general-capability non-regression checks (arithmetic, logic, Python)
GENERAL_QA_BANK: list[dict[str, str]] = [
    {"q": "What is 17 * 23? Reply with only the integer.", "a": "391"},
    {"q": "What is 144 / 12 + 37? Reply with only the integer.", "a": "49"},
    {"q": "If a train travels at 60 mph for 2.5 hours, how many miles does it travel? Reply with only the integer.", "a": "150"},
    {"q": "What is 2^10? Reply with only the integer.", "a": "1024"},
    {"q": "Solve for x: 3x + 7 = 31. Reply with only the integer.", "a": "8"},
    {"q": "How many prime numbers are strictly between 10 and 30? Reply with only the integer.", "a": "6"},
    {"q": "What is the 8th Fibonacci number where F(1)=1, F(2)=1? Reply with only the integer.", "a": "21"},
    {"q": "What is the remainder when 100 is divided by 7? Reply with only the integer.", "a": "2"},
    {"q": "What is the sum of interior angles of a pentagon in degrees? Reply with only the integer.", "a": "540"},
    {"q": "What is 15% of 240? Reply with only the integer.", "a": "36"},
    {"q": "In Python, what does `len('hello'[::-1])` evaluate to? Reply with only the integer.", "a": "5"},
    {"q": "In Python, what does `sum(range(1, 11))` evaluate to? Reply with only the integer.", "a": "55"},
    {"q": "In Python, what does `[x*x for x in range(5)][3]` evaluate to? Reply with only the integer.", "a": "9"},
    {"q": "In Python, what does `13 // 4` evaluate to? Reply with only the integer.", "a": "3"},
    {"q": "In Python, what does `len({1, 2, 2, 3, 3, 3})` evaluate to? Reply with only the integer.", "a": "3"},
    {"q": "How many bits are in 4 bytes? Reply with only the integer.", "a": "32"},
    {"q": "Convert binary 101101 to decimal. Reply with only the integer.", "a": "45"},
    {"q": "Convert hexadecimal 0x2A to decimal. Reply with only the integer.", "a": "42"},
    {"q": "What is the GCD of 48 and 18? Reply with only the integer.", "a": "6"},
    {"q": "What is the LCM of 12 and 15? Reply with only the integer.", "a": "60"},
    {"q": "A square has area 81. What is its perimeter? Reply with only the integer.", "a": "36"},
    {"q": "If 5 machines make 5 widgets in 5 minutes, how many minutes for 100 machines to make 100 widgets? Reply with only the integer.", "a": "5"},
    {"q": "How many faces does a standard cube have? Reply with only the integer.", "a": "6"},
    {"q": "What is 999 + 1001? Reply with only the integer.", "a": "2000"},
    {"q": "What is the next number in the sequence: 2, 6, 12, 20, 30, ...? Reply with only the integer.", "a": "42"},
    {"q": "How many seconds are in 15 minutes? Reply with only the integer.", "a": "900"},
    {"q": "What is 7! / 6! ? Reply with only the integer.", "a": "7"},
    {"q": "In HTTP, what numeric status code means Not Found? Reply with only the integer.", "a": "404"},
    {"q": "How many pixels are in a 32x32 square image? Reply with only the integer.", "a": "1024"},
    {"q": "How many pixels are in a 64x64 square image? Reply with only the integer.", "a": "4096"},
]


def _extract_last_int(text: str) -> str:
    nums = re.findall(r"-?\d+", text.replace(",", ""))
    return nums[-1] if nums else ""


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 4-dir anime sheets, animations, and general QA non-regression.")
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--adapter", type=str, default="")
    parser.add_argument("--data_dir", type=Path, default=Path("/mnt/halo/data/pixel_canvas_v1"))
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--batch_size", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model, tokenizer = load_inkling_model(args.model, adapter_path=args.adapter or None)
    scorer = CLIPScorer(device="cuda" if torch.cuda.is_available() else "cpu")

    summary: dict[str, Any] = {"model": args.model, "adapter": args.adapter or None}

    # 1. Held-out 4-Direction Anime Character Walk Sheets
    eval_4dir_path = args.data_dir / "eval_4dir_prompts.jsonl"
    if eval_4dir_path.exists():
        items = [json.loads(ln) for ln in eval_4dir_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        msgs_list = [
            [
                {"role": "system", "content": SHEET4DIR_SYSTEM_PROMPT},
                {"role": "user", "content": build_4dir_user_prompt(it["prompt"], int(it["width"]), int(it["height"]))},
            ]
            for it in items
        ]
        gens: list[str] = []
        for i in range(0, len(msgs_list), args.batch_size):
            gens.extend(
                _generate_messages_batch(
                    model, tokenizer, msgs_list[i : i + args.batch_size],
                    seed=args.seed + i, max_new_tokens=2560, temperature=0.6, reasoning_effort="low",
                )
            )
        sheets_dir = args.output_dir / "sheets_4dir"
        sheets_dir.mkdir(exist_ok=True)
        ok_n, crafts, motions, distincts, clips = 0, [], [], [], []
        rows_out = []
        for it, gtxt in zip(items, gens, strict=True):
            w, h = int(it["width"]), int(it["height"])
            code = extract_python_code(gtxt)
            sres = execute_4dir_sheet(code, width=w, height=h)
            cval = 0.0
            if sres.ok and sres.frames_by_dir:
                ok_n += 1
                crafts.append(sres.avg_craft)
                motions.append(sres.walk_motion)
                distincts.append(sres.dir_distinctness)
                front = np.asarray(sres.frames_by_dir["down"][0], dtype=np.uint8)
                cval = scorer.score(render_rgba(front, scale=max(1, 256 // w), background=(128, 128, 128)), it["prompt"])
                clips.append(cval)
                render_4x4_sheet(sres.frames_by_dir, scale=max(2, 128 // w)).save(sheets_dir / f"{it['id']}.png")
            rows_out.append({
                "id": it["id"], "width": w, "prompt": it["prompt"], "ok": sres.ok, "error": sres.error,
                "craft": round(sres.avg_craft, 4), "walk_motion": round(sres.walk_motion, 4),
                "dir_distinctness": round(sres.dir_distinctness, 4), "clip": round(cval, 4), "code": code,
            })
        (args.output_dir / "eval_4dir.jsonl").write_text("\n".join(json.dumps(r) for r in rows_out) + "\n", encoding="utf-8")
        summary["sheet4dir"] = {
            "n": len(items),
            "exec_ok_rate": round(ok_n / max(1, len(items)), 4),
            "mean_craft": round(float(np.mean(crafts)), 4) if crafts else 0.0,
            "mean_walk_motion": round(float(np.mean(motions)), 4) if motions else 0.0,
            "mean_dir_distinctness": round(float(np.mean(distincts)), 4) if distincts else 0.0,
            "mean_clip_all": round(float(np.sum(clips) / max(1, len(items))), 4),
        }

    # 1b. Held-out Universal LPC 4-Direction RPG Character Rig + Custom PixelCanvas VFX
    eval_lpc_path = args.data_dir / "eval_lpc_rig_prompts.jsonl"
    if not eval_lpc_path.exists():
        eval_lpc_path = Path(__file__).resolve().parent / "eval_banks" / "eval_prompts_lpc.jsonl"
    if eval_lpc_path.exists():
        items = [json.loads(ln) for ln in eval_lpc_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        msgs_list = [
            [
                {"role": "system", "content": LPC_RIG_SYSTEM_PROMPT},
                {"role": "user", "content": build_lpc_rig_user_prompt(it["prompt"])},
            ]
            for it in items
        ]
        gens = []
        for i in range(0, len(msgs_list), args.batch_size):
            gens.extend(
                _generate_messages_batch(
                    model, tokenizer, msgs_list[i : i + args.batch_size],
                    seed=args.seed + 250 + i, max_new_tokens=2048, temperature=0.5, reasoning_effort="low",
                )
            )
        lpc_dir = args.output_dir / "sheets_lpc"
        lpc_dir.mkdir(exist_ok=True)
        ok_n, vfx_list, clips = 0, [], []
        rows_out = []
        for it, gtxt in zip(items, gens, strict=True):
            code = extract_python_code(gtxt)
            lres = execute_lpc_rig_script(code)
            cval = 0.0
            if lres.ok and lres.frames_by_dir:
                ok_n += 1
                vfx_list.append(lres.vfx_ops)
                front = np.asarray(lres.frames_by_dir["down"][0], dtype=np.uint8)
                cval = scorer.score(
                    render_rgba(front, scale=4, background=(128, 128, 128)),
                    f"16-bit pixel art RPG character sprite: {it['prompt']}",
                )
                clips.append(cval)
                render_4x4_sheet(lres.frames_by_dir, scale=2).save(lpc_dir / f"{it['id']}.png")
            rows_out.append({
                "id": it["id"], "prompt": it["prompt"], "ok": lres.ok, "error": lres.error,
                "vfx_ops": lres.vfx_ops, "clip": round(cval, 4), "code": code,
            })
        (args.output_dir / "eval_lpc_rig.jsonl").write_text("\n".join(json.dumps(r) for r in rows_out) + "\n", encoding="utf-8")
        summary["lpc_rig"] = {
            "n": len(items),
            "exec_ok_rate": round(ok_n / max(1, len(items)), 4),
            "mean_vfx_ops": round(float(np.mean(vfx_list)), 2) if vfx_list else 0.0,
            "mean_clip_all": round(float(np.sum(clips) / max(1, len(items))), 4),
        }

    # 2. Held-out 4-Frame Looping Animations
    eval_anim_path = args.data_dir / "eval_anim_prompts.jsonl"
    if eval_anim_path.exists():
        items = [json.loads(ln) for ln in eval_anim_path.read_text(encoding="utf-8").splitlines() if ln.strip()][:20]
        msgs_list = [
            [
                {"role": "system", "content": ANIM_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": build_anim_user_prompt(
                        it["prompt"], int(it["width"]), int(it["height"]), bool(it.get("transparent", True))
                    ),
                },
            ]
            for it in items
        ]
        gens = []
        for i in range(0, len(msgs_list), args.batch_size):
            gens.extend(
                _generate_messages_batch(
                    model, tokenizer, msgs_list[i : i + args.batch_size],
                    seed=args.seed + 500 + i, max_new_tokens=2048, temperature=0.6, reasoning_effort="low",
                )
            )
        gifs_dir = args.output_dir / "gifs_anim"
        gifs_dir.mkdir(exist_ok=True)
        ok_n, crafts, motions, clips = 0, [], [], []
        for it, gtxt in zip(items, gens, strict=True):
            w, h = int(it["width"]), int(it["height"])
            tr = bool(it.get("transparent", True))
            ares = execute_anim_script(extract_python_code(gtxt), width=w, height=h, transparent=tr)
            if ares.ok and ares.frames:
                ok_n += 1
                crafts.append(ares.avg_craft)
                motions.append(ares.avg_motion)
                arr = np.asarray(ares.frames[0], dtype=np.uint8)
                clips.append(scorer.score(render_rgba(arr, scale=max(1, 256 // w), background=(128, 128, 128)), it["prompt"]))
                save_gif(ares.frames, gifs_dir / f"{it['id']}.gif", scale=max(2, 192 // w))
        summary["animate"] = {
            "n": len(items),
            "exec_ok_rate": round(ok_n / max(1, len(items)), 4),
            "mean_craft": round(float(np.mean(crafts)), 4) if crafts else 0.0,
            "mean_motion": round(float(np.mean(motions)), 4) if motions else 0.0,
            "mean_clip_all": round(float(np.sum(clips) / max(1, len(items))), 4),
        }

    # 3. 30-Item General Capability Non-Regression Check
    qa_msgs = [[{"role": "user", "content": item["q"]}] for item in GENERAL_QA_BANK]
    qa_outs = []
    for i in range(0, len(qa_msgs), args.batch_size):
        qa_outs.extend(
            _generate_messages_batch(
                model, tokenizer, qa_msgs[i : i + args.batch_size],
                seed=args.seed, max_new_tokens=128, temperature=0.0, reasoning_effort="low",
            )
        )
    qa_correct = 0
    qa_details = []
    for item, out in zip(GENERAL_QA_BANK, qa_outs, strict=True):
        pred = _extract_last_int(out)
        ok = pred == item["a"]
        if ok:
            qa_correct += 1
        qa_details.append({"q": item["q"], "expected": item["a"], "pred": pred, "raw": out, "ok": ok})
    (args.output_dir / "general_qa.json").write_text(json.dumps(qa_details, indent=2), encoding="utf-8")
    summary["general_qa"] = {
        "n": len(GENERAL_QA_BANK),
        "correct": qa_correct,
        "accuracy": round(qa_correct / len(GENERAL_QA_BANK), 4),
    }

    (args.output_dir / "studio_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
