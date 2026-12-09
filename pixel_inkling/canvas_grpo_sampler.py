"""Sample K candidates per prompt from Stage-1 PixelCanvas SFT and score for Halo Offline GRPO.

Supports all 4 Pixel-Inkling Studio skills from a unified dataset:
  - static (32x32 / 64x64 sprites & landscapes)
  - animate (4-frame looping pixel-art GIFs)
  - edit (before -> after interactive sprite edits)
  - sheet4dir (4-direction x 4-frame anime/RPG character walk sprite sheets)

Scores every candidate with:
  1. Deterministic PixelCanvas execution + task-specific craft verifier
  2. CLIP ViT-L/14-336 visual-text alignment
  3. Optional White Circle Policy API via Halo's native WhiteCircleScorer (POST /api/events)

Drops degenerate zero-variance groups and writes Halo Offline GRPO JSONL + detailed stats JSON.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from pixel_inkling.anim_and_edit import execute_anim_script, verify_edit_pair
from pixel_inkling.canvas import extract_python_code
from pixel_inkling.canvas_prompts import CANVAS_SYSTEM_PROMPT, build_canvas_user_prompt
from pixel_inkling.canvas_verifier import verify_canvas_script
from pixel_inkling.codec import render_rgba
from pixel_inkling.eval_canvas import _extract_final_channel
from pixel_inkling.eval_pixel_inkling import CLIPScorer, load_inkling_model
from pixel_inkling.lpc_rig import execute_lpc_rig_script
from pixel_inkling.spritesheet_4dir import execute_4dir_sheet, render_4x4_sheet


def _generate_messages_batch(
    model: Any,
    tokenizer: Any,
    prompt_msgs_list: list[list[dict[str, str]]],
    *,
    seed: int,
    max_new_tokens: int,
    temperature: float,
    reasoning_effort: str = "low",
) -> list[str]:
    """Batched left-padded generation for arbitrary system+user message lists."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    rendered = []
    for msgs in prompt_msgs_list:
        try:
            txt = tokenizer.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=True,
                reasoning_effort=reasoning_effort,
            )
        except TypeError:
            txt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        rendered.append(txt)

    old_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    inputs = tokenizer(rendered, return_tensors="pt", padding=True).to(model.device)
    tokenizer.padding_side = old_side
    prompt_len = inputs["input_ids"].shape[1]

    with torch.inference_mode():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0.0,
            temperature=temperature if temperature > 0.0 else None,
            top_p=0.95 if temperature > 0.0 else None,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    texts: list[str] = []
    for i in range(out.shape[0]):
        gen_ids = out[i, prompt_len:]
        raw_text = tokenizer.decode(gen_ids, skip_special_tokens=False)
        clean_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
        texts.append(_extract_final_channel(raw_text, clean_text))
    return texts


def _extract_prompt_msgs(row: dict[str, Any]) -> list[dict[str, str]]:
    if row.get("messages"):
        msgs = [m for m in row["messages"] if m.get("role") != "assistant"]
        if len(msgs) >= 2:
            return msgs
    w, h = int(row["width"]), int(row["height"])
    transparent = bool(row.get("transparent", True))
    return [
        {"role": "system", "content": CANVAS_SYSTEM_PROMPT},
        {"role": "user", "content": build_canvas_user_prompt(row["prompt"], w, h, transparent)},
    ]


def _extract_base_code_from_edit_prompt(user_text: str) -> str:
    return extract_python_code(user_text)


def _score_deterministic_and_clip(
    row: dict[str, Any],
    gen_text: str,
    scorer: CLIPScorer,
) -> tuple[bool, float, float | None]:
    """Return `(exec_ok, base_reward_0_1, clip_score)` for any of the 4 studio tasks."""
    task = row.get("task", "static")
    w, h = int(row["width"]), int(row["height"])
    transparent = bool(row.get("transparent", True))
    prompt = row.get("prompt", "")

    if task == "animate":
        ares = execute_anim_script(gen_text, width=w, height=h, transparent=transparent)
        if not ares.ok or not ares.frames:
            return False, 0.0, None
        arr = np.asarray(ares.frames[0], dtype=np.uint8)
        rgb = render_rgba(arr, scale=max(1, 256 // max(w, h)), background=(128, 128, 128))
        clip_val = scorer.score(rgb, prompt)
        motion_bonus = 1.0 if 0.01 <= ares.avg_motion <= 0.35 else 0.65
        reward = 0.25 + 0.25 * ares.avg_craft + 0.15 * motion_bonus + 0.35 * clip_val
        return True, float(reward), clip_val

    if task == "lpc_rig":
        lres = execute_lpc_rig_script(gen_text)
        if not lres.ok or not lres.frames_by_dir:
            return False, 0.0, None
        front = np.asarray(lres.frames_by_dir["down"][0], dtype=np.uint8)
        rgb = render_rgba(front, scale=4, background=(128, 128, 128))
        clip_val = scorer.score(rgb, f"16-bit pixel art RPG character sprite: {prompt}")
        vfx_bonus = min(1.0, lres.vfx_ops / 6.0)
        reward = 0.30 + 0.25 * vfx_bonus + 0.45 * clip_val
        return True, float(reward), clip_val

    if task == "sheet4dir":
        sres = execute_4dir_sheet(gen_text, width=w, height=h)
        if not sres.ok or not sres.frames_by_dir:
            return False, 0.0, None
        # Score front-idle frame AND overall sheet craft/motion/direction distinctness
        front = np.asarray(sres.frames_by_dir["down"][0], dtype=np.uint8)
        rgb = render_rgba(front, scale=max(1, 256 // max(w, h)), background=(128, 128, 128))
        clip_val = scorer.score(rgb, f"pixel art anime RPG character sprite: {prompt}")
        # Also verify 4x4 sheet renders cleanly
        _ = render_4x4_sheet(sres.frames_by_dir, scale=2)
        dir_bonus = min(1.0, sres.dir_distinctness / 0.06)
        motion_bonus = 1.0 if 0.01 <= sres.walk_motion <= 0.35 else 0.70
        reward = 0.25 + 0.25 * sres.avg_craft + 0.10 * dir_bonus + 0.10 * motion_bonus + 0.30 * clip_val
        return True, float(reward), clip_val

    if task == "edit":
        prompt_msgs = _extract_prompt_msgs(row)
        base_code = _extract_base_code_from_edit_prompt(prompt_msgs[-1]["content"])
        ok, craft, diff_ratio, _ = verify_edit_pair(base_code, gen_text, width=w, height=h, transparent=transparent)
        if not ok:
            return False, 0.0, None
        exec_res, _ = verify_canvas_script(gen_text, width=w, height=h, transparent=transparent)
        clip_val = None
        if exec_res.ok and exec_res.image is not None:
            arr = np.asarray(exec_res.image, dtype=np.uint8)
            rgb = render_rgba(arr, scale=max(1, 256 // max(w, h)), background=(128, 128, 128))
            clip_val = scorer.score(rgb, prompt)
        diff_bonus = 1.0 if 0.02 <= diff_ratio <= 0.55 else 0.65
        reward = 0.25 + 0.30 * craft + 0.15 * diff_bonus + 0.30 * (clip_val if clip_val is not None else 0.5)
        return True, float(reward), clip_val

    # Default: static 32x32 / 64x64 sprite or landscape
    exec_res, _ = verify_canvas_script(gen_text, width=w, height=h, transparent=transparent)
    clip_val = None
    if exec_res.ok and exec_res.image is not None:
        arr = np.asarray(exec_res.image, dtype=np.uint8)
        rgb = render_rgba(arr, scale=max(1, 256 // max(w, h)), background=(128, 128, 128))
        clip_val = scorer.score(rgb, prompt)
    _, metrics = verify_canvas_script(gen_text, width=w, height=h, transparent=transparent, clip_score=clip_val)
    return bool(exec_res.ok), float(metrics.composite_reward), clip_val


def _stratified_sample(rows: list[dict[str, Any]], num_prompts: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_task[r.get("task", "static")].append(r)
    for vals in by_task.values():
        rng.shuffle(vals)

    if len(by_task) == 1:
        selected = rows[:num_prompts]
    else:
        # Target balanced studio mix: 50% static, 15% animate, 15% edit, 20% sheet4dir (scaled to availability)
        quotas = {
            "static": int(num_prompts * 0.50),
            "animate": int(num_prompts * 0.15),
            "edit": int(num_prompts * 0.15),
            "lpc_rig": int(num_prompts * 0.20),
        }
        selected = []
        used_ids: set[str] = set()
        for task, q in quotas.items():
            for r in by_task.get(task, [])[:q]:
                selected.append(r)
                used_ids.add(r.get("id", str(len(selected))))
        # Fill remainder from static or any remaining rows
        leftovers = [r for r in rows if r.get("id") not in used_ids]
        rng.shuffle(leftovers)
        selected.extend(leftovers[: max(0, num_prompts - len(selected))])

    selected.sort(key=lambda r: (r.get("task", "static"), int(r["width"]), int(r["height"])))
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description="Sample scored Offline GRPO rollouts for PixelCanvas + White Circle.")
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--adapter", type=str, default="")
    parser.add_argument("--train_jsonl", type=Path, required=True)
    parser.add_argument("--output_jsonl", type=Path, required=True)
    parser.add_argument("--num_prompts", type=int, default=96)
    parser.add_argument("--group_size", type=int, default=6)
    parser.add_argument("--prompts_per_batch", type=int, default=2)
    parser.add_argument("--temperature", type=float, default=0.85)
    parser.add_argument("--max_new_tokens", type=int, default=2048)
    parser.add_argument("--reasoning_effort", type=str, default="low")
    parser.add_argument("--whitecircle_config", type=Path, default=None)
    parser.add_argument("--whitecircle_weight", type=float, default=0.25)
    parser.add_argument("--whitecircle_concurrency", type=int, default=3)
    parser.add_argument("--seed", type=int, default=200)
    args = parser.parse_args()

    rows = [json.loads(ln) for ln in args.train_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    selected = _stratified_sample(rows, args.num_prompts, args.seed)
    task_counts = defaultdict(int)
    for r in selected:
        task_counts[r.get("task", "static")] += 1
    print(f"Selected {len(selected)} prompts across tasks: {dict(task_counts)}", flush=True)

    model, tokenizer = load_inkling_model(args.model, adapter_path=args.adapter or None)
    scorer = CLIPScorer(device="cuda" if torch.cuda.is_available() else "cpu")

    # Phase 1: Generate all rollouts & compute deterministic sandbox + craft + CLIP rewards on GPU
    raw_groups: list[dict[str, Any]] = []
    ppb = max(1, int(args.prompts_per_batch))
    exec_ok_total = 0
    total_rollouts = 0
    clip_vals: list[float] = []

    for batch_start in range(0, len(selected), ppb):
        batch_rows = selected[batch_start : batch_start + ppb]
        prompt_msgs_batch: list[list[dict[str, str]]] = []
        expanded_msgs: list[list[dict[str, str]]] = []

        for row in batch_rows:
            pmsgs = _extract_prompt_msgs(row)
            prompt_msgs_batch.append(pmsgs)
            for _ in range(args.group_size):
                expanded_msgs.append(pmsgs)

        batch_max_tokens = (
            max(args.max_new_tokens, 2800) if any(int(r.get("width", 64)) >= 128 for r in batch_rows) else args.max_new_tokens
        )
        try:
            gen_texts = _generate_messages_batch(
                model=model,
                tokenizer=tokenizer,
                prompt_msgs_list=expanded_msgs,
                seed=args.seed + batch_start * 100,
                max_new_tokens=batch_max_tokens,
                temperature=args.temperature,
                reasoning_effort=args.reasoning_effort,
            )
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            gen_texts = []
            for p_idx, pmsgs in enumerate(prompt_msgs_batch):
                row_tokens = max(args.max_new_tokens, 2800) if int(batch_rows[p_idx].get("width", 64)) >= 128 else args.max_new_tokens
                sub = _generate_messages_batch(
                    model=model,
                    tokenizer=tokenizer,
                    prompt_msgs_list=[pmsgs] * args.group_size,
                    seed=args.seed + (batch_start + p_idx) * 100,
                    max_new_tokens=row_tokens,
                    temperature=args.temperature,
                    reasoning_effort=args.reasoning_effort,
                )
                gen_texts.extend(sub)
                torch.cuda.empty_cache()
        torch.cuda.empty_cache()

        for p_idx, row in enumerate(batch_rows):
            group_texts = gen_texts[p_idx * args.group_size : (p_idx + 1) * args.group_size]
            pmsgs = prompt_msgs_batch[p_idx]
            items = []
            for gtext in group_texts:
                ok, base_r, cval = _score_deterministic_and_clip(row, gtext, scorer)
                total_rollouts += 1
                if ok:
                    exec_ok_total += 1
                if cval is not None:
                    clip_vals.append(cval)
                items.append({"text": gtext, "exec_ok": ok, "base_reward": base_r, "clip": cval})
            raw_groups.append({"row": row, "prompt": pmsgs, "items": items})

        done = min(batch_start + ppb, len(selected))
        if done % 12 == 0 or done == len(selected):
            print(
                f"[gen {done}/{len(selected)}] exec_ok={exec_ok_total}/{total_rollouts} "
                f"mean_clip={np.mean(clip_vals) if clip_vals else 0.0:.4f}",
                flush=True,
            )

    # Free GPU memory before optional async White Circle API scoring
    del model
    torch.cuda.empty_cache()

    # Phase 2: Optional White Circle Policy API scoring via Halo's native WhiteCircleScorer
    wc_summary: dict[str, Any] | None = None
    wc_weight = float(args.whitecircle_weight) if args.whitecircle_config and args.whitecircle_config.exists() else 0.0
    if wc_weight > 0.0 and args.whitecircle_config is not None:
        from pixel_inkling.whitecircle_scorer import score_conversations_sync  # noqa: PLC0415

        flat_convs: list[tuple[list[dict[str, str]], str]] = []
        for grp in raw_groups:
            for it in grp["items"]:
                flat_convs.append((grp["prompt"], it["text"]))
        print(
            f"Scoring {len(flat_convs)} rollouts via White Circle API ({args.whitecircle_config})...",
            flush=True,
        )
        wc_results, wc_summary = score_conversations_sync(
            flat_convs,
            args.whitecircle_config,
            max_concurrency=args.whitecircle_concurrency,
        )
        print(f"White Circle scoring summary: {json.dumps(wc_summary, indent=2)}", flush=True)
        idx = 0
        for grp in raw_groups:
            for it in grp["items"]:
                wres = wc_results[idx]
                idx += 1
                it["wc_score"] = wres.combined_score
                it["wc_flagged"] = wres.flagged_terms
                if it["exec_ok"]:
                    it["final_reward"] = round((1.0 - wc_weight) * it["base_reward"] + wc_weight * wres.combined_score, 4)
                else:
                    # Non-executing code gets capped small partial credit only from White Circle safety/structure
                    it["final_reward"] = round(0.10 * wres.combined_score, 4)
    else:
        for grp in raw_groups:
            for it in grp["items"]:
                it["final_reward"] = round(float(it["base_reward"]), 4)

    # Phase 3: Write Halo Offline GRPO JSONL (filtering zero-variance groups)
    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    kept = 0
    dropped = 0
    kept_by_task: dict[str, int] = defaultdict(int)
    all_final_rewards: list[float] = []

    with args.output_jsonl.open("w", encoding="utf-8") as f:
        for grp in raw_groups:
            rewards = [float(it["final_reward"]) for it in grp["items"]]
            all_final_rewards.extend(rewards)
            if max(rewards) - min(rewards) < 0.025:
                dropped += 1
                continue
            completions = [[{"role": "assistant", "content": it["text"]}] for it in grp["items"]]
            f.write(
                json.dumps(
                    {"prompt": grp["prompt"], "completions": completions, "rewards": rewards},
                    ensure_ascii=False,
                )
                + "\n"
            )
            kept += 1
            kept_by_task[grp["row"].get("task", "static")] += 1

    stats = {
        "num_prompts": len(selected),
        "group_size": args.group_size,
        "total_rollouts": total_rollouts,
        "exec_ok_rate": round(exec_ok_total / max(1, total_rollouts), 4),
        "mean_clip": round(float(np.mean(clip_vals)), 4) if clip_vals else 0.0,
        "mean_final_reward": round(float(np.mean(all_final_rewards)), 4) if all_final_rewards else 0.0,
        "kept_groups": kept,
        "dropped_groups": dropped,
        "kept_by_task": dict(kept_by_task),
        "whitecircle_weight": wc_weight,
        "whitecircle_summary": wc_summary,
    }
    stats_path = args.output_jsonl.with_suffix(".stats.json")
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"Done! Wrote {kept} Offline GRPO groups to {args.output_jsonl} (dropped {dropped}).", flush=True)
    print(f"Saved stats to {stats_path}", flush=True)


if __name__ == "__main__":
    main()
