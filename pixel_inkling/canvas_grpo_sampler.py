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
    v3_reward: bool = False,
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

    # Default: static 32x32 / 64x64 / 128x128 sprite or landscape
    exec_res, _ = verify_canvas_script(gen_text, width=w, height=h, transparent=transparent)
    clip_val = None
    if exec_res.ok and exec_res.image is not None:
        arr = np.asarray(exec_res.image, dtype=np.uint8)
        rgb = render_rgba(arr, scale=max(1, 256 // max(w, h)), background=(128, 128, 128))
        clip_val = scorer.score(rgb, prompt)
    _, metrics = verify_canvas_script(gen_text, width=w, height=h, transparent=transparent, clip_score=clip_val)
    if v3_reward and exec_res.ok and clip_val is not None:
        n_lines = len(extract_python_code(gen_text).splitlines())
        compact_bonus = 0.05 if n_lines <= (95 if w >= 128 else 72) else 0.0
        reward_v3 = 0.15 + 0.25 * float(metrics.craft_score) + 0.55 * float(clip_val) + compact_bonus
        return True, float(min(1.0, reward_v3)), clip_val
    return bool(exec_res.ok), float(metrics.composite_reward), clip_val


def _stratified_sample(
    rows: list[dict[str, Any]],
    num_prompts: int,
    seed: int,
    v3_mix: bool = False,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    # Deduplicate by (task, prompt) in case SFT upsampled high-value rows
    dedup_rows: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str]] = set()
    for r in rows:
        k = (str(r.get("task", "static")), str(r.get("prompt", "")).strip().lower())
        if k not in seen_keys:
            seen_keys.add(k)
            dedup_rows.append(r)
    rows = dedup_rows

    if v3_mix:
        buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            t = r.get("task", "static")
            w = int(r.get("width", 64))
            cat = str(r.get("category", ""))
            if t != "static":
                buckets[t].append(r)
            elif w >= 128:
                buckets["static_128"].append(r)
            elif "landscape" in cat or not bool(r.get("transparent", True)):
                buckets["static_64_land"].append(r)
            elif w == 64:
                buckets["static_64_spr"].append(r)
            else:
                buckets["static_32"].append(r)
        for vals in buckets.values():
            rng.shuffle(vals)
        quotas = {
            "static_64_land": int(num_prompts * 0.25),
            "static_128": int(num_prompts * 0.18),
            "static_64_spr": int(num_prompts * 0.17),
            "static_32": int(num_prompts * 0.08),
            "animate": int(num_prompts * 0.12),
            "edit": int(num_prompts * 0.08),
            "lpc_rig": int(num_prompts * 0.12),
        }
        selected = []
        used_ids: set[str] = set()
        for bname, q in quotas.items():
            for r in buckets.get(bname, [])[:q]:
                selected.append(r)
                used_ids.add(r.get("id", str(len(selected))))
        leftovers = [r for r in rows if r.get("id") not in used_ids]
        rng.shuffle(leftovers)
        selected.extend(leftovers[: max(0, num_prompts - len(selected))])
        selected.sort(key=lambda r: (r.get("task", "static"), int(r["width"]), int(r["height"])))
        return selected

    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_task[r.get("task", "static")].append(r)
    for vals in by_task.values():
        rng.shuffle(vals)

    if len(by_task) == 1:
        selected = rows[:num_prompts]
    else:
        quotas = {
            "static": int(num_prompts * 0.50),
            "animate": int(num_prompts * 0.15),
            "edit": int(num_prompts * 0.15),
            "lpc_rig": int(num_prompts * 0.20),
        }
        selected = []
        used_ids = set()
        for task, q in quotas.items():
            for r in by_task.get(task, [])[:q]:
                selected.append(r)
                used_ids.add(r.get("id", str(len(selected))))
        leftovers = [r for r in rows if r.get("id") not in used_ids]
        rng.shuffle(leftovers)
        selected.extend(leftovers[: max(0, num_prompts - len(selected))])

    selected.sort(key=lambda r: (r.get("task", "static"), int(r["width"]), int(r["height"])))
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description="Sample scored Offline GRPO rollouts for PixelCanvas + White Circle.")
    parser.add_argument("--model", type=str, default="")
    parser.add_argument("--adapter", type=str, default="")
    parser.add_argument("--train_jsonl", type=Path, default=None)
    parser.add_argument("--output_jsonl", type=Path, required=True)
    parser.add_argument("--num_prompts", type=int, default=96)
    parser.add_argument("--group_size", type=int, default=6)
    parser.add_argument("--prompts_per_batch", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.85)
    parser.add_argument("--max_new_tokens", type=int, default=2048)
    parser.add_argument("--reasoning_effort", type=str, default="low")
    parser.add_argument("--whitecircle_config", type=Path, default=None)
    parser.add_argument("--whitecircle_weight", type=float, default=0.25)
    parser.add_argument("--whitecircle_concurrency", type=int, default=3)
    parser.add_argument("--seed", type=int, default=200)
    parser.add_argument("--shard_idx", type=int, default=0)
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--raw_output_jsonl", type=Path, default=None)
    parser.add_argument("--merge_raw_dir", type=Path, default=None)
    parser.add_argument("--v3_reward", action="store_true")
    parser.add_argument("--vision_judge_weight", type=float, default=0.0)
    parser.add_argument("--vision_judge_model", type=str, default="gpt-6-luna")
    parser.add_argument("--vision_judge_concurrency", type=int, default=24)
    args = parser.parse_args()

    raw_groups: list[dict[str, Any]] = []
    exec_ok_total = 0
    total_rollouts = 0
    clip_vals: list[float] = []

    if args.merge_raw_dir is not None:
        shard_files = sorted(args.merge_raw_dir.glob("raw_shard_*.jsonl"))
        if not shard_files:
            raise FileNotFoundError(f"No raw_shard_*.jsonl files found in {args.merge_raw_dir}")
        for sf in shard_files:
            for ln in sf.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                grp = json.loads(ln)
                raw_groups.append(grp)
                for it in grp["items"]:
                    total_rollouts += 1
                    if it.get("exec_ok"):
                        exec_ok_total += 1
                    if it.get("clip") is not None:
                        clip_vals.append(float(it["clip"]))
        selected_count = len(raw_groups)
        print(
            f"Merged {selected_count} prompt groups ({total_rollouts} rollouts, "
            f"exec_ok={exec_ok_total}/{total_rollouts}) from {len(shard_files)} shards.",
            flush=True,
        )
    else:
        if args.train_jsonl is None or not args.model:
            raise ValueError("--model and --train_jsonl are required unless --merge_raw_dir is set.")
        rows = [json.loads(ln) for ln in args.train_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
        selected_all = _stratified_sample(rows, args.num_prompts, args.seed, v3_mix=bool(args.v3_reward))
        selected = (
            selected_all[args.shard_idx :: args.num_shards]
            if args.num_shards > 1
            else selected_all
        )
        selected_count = len(selected)
        task_counts = defaultdict(int)
        for r in selected:
            task_counts[r.get("task", "static")] += 1
        print(
            f"[shard {args.shard_idx}/{args.num_shards}] Selected {selected_count} prompts across tasks: {dict(task_counts)}",
            flush=True,
        )

        model, tokenizer = load_inkling_model(args.model, adapter_path=args.adapter or None)
        scorer = CLIPScorer(device="cuda" if torch.cuda.is_available() else "cpu")

        # Build dynamic batches: use prompts_per_batch=4 for normal tasks, cap at 2 for long edit/128px prompts
        batches: list[list[dict[str, Any]]] = []
        cur: list[dict[str, Any]] = []
        cur_cap = max(1, int(args.prompts_per_batch))
        for r in selected:
            is_heavy = r.get("task") == "edit" or int(r.get("width", 64)) >= 128
            cap = min(cur_cap, 2) if is_heavy else cur_cap
            if cur and (len(cur) >= cap or (cur[0].get("task") != r.get("task"))):
                batches.append(cur)
                cur = []
            cur.append(r)
        if cur:
            batches.append(cur)

        if args.raw_output_jsonl is not None:
            args.raw_output_jsonl.parent.mkdir(parents=True, exist_ok=True)
            args.raw_output_jsonl.write_text("", encoding="utf-8")

        done = 0
        for b_idx, batch_rows in enumerate(batches):
            prompt_msgs_batch: list[list[dict[str, str]]] = []
            expanded_msgs: list[list[dict[str, str]]] = []

            for row in batch_rows:
                pmsgs = _extract_prompt_msgs(row)
                prompt_msgs_batch.append(pmsgs)
                for _ in range(args.group_size):
                    expanded_msgs.append(pmsgs)

            batch_max_tokens = (
                max(args.max_new_tokens, 2600)
                if any(int(r.get("width", 64)) >= 128 for r in batch_rows)
                else args.max_new_tokens
            )
            try:
                gen_texts = _generate_messages_batch(
                    model=model,
                    tokenizer=tokenizer,
                    prompt_msgs_list=expanded_msgs,
                    seed=args.seed + args.shard_idx * 10000 + b_idx * 100,
                    max_new_tokens=batch_max_tokens,
                    temperature=args.temperature,
                    reasoning_effort=args.reasoning_effort,
                )
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                gen_texts = []
                for p_idx, pmsgs in enumerate(prompt_msgs_batch):
                    row_tokens = (
                        max(args.max_new_tokens, 2600)
                        if int(batch_rows[p_idx].get("width", 64)) >= 128
                        else args.max_new_tokens
                    )
                    sub = _generate_messages_batch(
                        model=model,
                        tokenizer=tokenizer,
                        prompt_msgs_list=[pmsgs] * args.group_size,
                        seed=args.seed + args.shard_idx * 10000 + (b_idx * 10 + p_idx) * 100,
                        max_new_tokens=row_tokens,
                        temperature=args.temperature,
                        reasoning_effort=args.reasoning_effort,
                    )
                    gen_texts.extend(sub)
                    torch.cuda.empty_cache()
            torch.cuda.empty_cache()

            batch_groups: list[dict[str, Any]] = []
            for p_idx, row in enumerate(batch_rows):
                group_texts = gen_texts[p_idx * args.group_size : (p_idx + 1) * args.group_size]
                pmsgs = prompt_msgs_batch[p_idx]
                items = []
                for gtext in group_texts:
                    ok, base_r, cval = _score_deterministic_and_clip(row, gtext, scorer, v3_reward=bool(args.v3_reward))
                    total_rollouts += 1
                    if ok:
                        exec_ok_total += 1
                    if cval is not None:
                        clip_vals.append(cval)
                    items.append({"text": gtext, "exec_ok": ok, "base_reward": base_r, "clip": cval})
                grp = {
                    "row": {
                        "id": row.get("id", ""),
                        "task": row.get("task", "static"),
                        "width": int(row["width"]),
                        "height": int(row["height"]),
                        "transparent": bool(row.get("transparent", True)),
                        "prompt": row.get("prompt", ""),
                    },
                    "prompt": pmsgs,
                    "items": items,
                }
                raw_groups.append(grp)
                batch_groups.append(grp)

            if args.raw_output_jsonl is not None:
                with args.raw_output_jsonl.open("a", encoding="utf-8") as rf:
                    for grp in batch_groups:
                        rf.write(json.dumps(grp, ensure_ascii=False) + "\n")

            done += len(batch_rows)
            print(
                f"[shard {args.shard_idx}/{args.num_shards} | {done}/{selected_count}] "
                f"task={batch_rows[0].get('task', 'static')} exec_ok={exec_ok_total}/{total_rollouts} "
                f"mean_clip={np.mean(clip_vals) if clip_vals else 0.0:.4f}",
                flush=True,
            )

        # Free GPU memory before optional async White Circle API scoring
        del model
        torch.cuda.empty_cache()

        if args.raw_output_jsonl is not None:
            print(f"[shard {args.shard_idx}/{args.num_shards}] Saved raw rollouts to {args.raw_output_jsonl}", flush=True)
            return

    # Phase 2A: Optional Multimodal Vision Aesthetic Judge (scores actual rendered PNGs on CPU!)
    vj_weight = float(args.vision_judge_weight)
    vj_summary: dict[str, Any] | None = None
    if vj_weight > 0.0:
        import asyncio  # noqa: PLC0415
        import base64  # noqa: PLC0415
        import io  # noqa: PLC0415
        import os  # noqa: PLC0415
        from openai import AsyncOpenAI  # noqa: PLC0415

        async def _score_vision_rollouts() -> dict[str, Any]:
            api_key = os.environ.get("OPENAI_API_KEY", "").strip()
            if not api_key:
                raise RuntimeError("OPENAI_API_KEY required for --vision_judge_weight > 0")
            client = AsyncOpenAI(api_key=api_key, timeout=120.0)
            sem = asyncio.Semaphore(int(args.vision_judge_concurrency))
            sys_p = (
                "You are a harsh indie-game pixel art director (Celeste, Sea of Stars, Chrono Trigger). "
                "Score the rendered pixel art image against the prompt from 0 to 10 (decimal allowed). "
                "Penalize heavily (1-4) for crude geometric clipart: bare ovals/rectangles stacked together, "
                "lifeless 2-dot smiley faces, identical triangle trees, flat unshaded fills, or noisy 50% checkerboard stripes. "
                "Give 5-6 for recognizable but stiff/flat drafts. "
                "Reward (7.5-10) ONLY cohesive indie pixel art: organic shaded silhouettes, harmonious hue-shifted ramps, "
                "expressive fine details, believable lighting/glow, and strong composition. "
                'Reply JSON only: {"score": <float 0..10>}'
            )
            scored_vals: list[float] = []
            errs = [0]

            async def one_item(grp: dict[str, Any], it: dict[str, Any]) -> None:
                if not it.get("exec_ok"):
                    it["vision_score"] = 0.0
                    return
                row_meta = grp["row"]
                task = row_meta.get("task", "static")
                w, h = int(row_meta.get("width", 64)), int(row_meta.get("height", 64))
                tr = bool(row_meta.get("transparent", True))
                prompt = row_meta.get("prompt", "") or grp["prompt"][-1]["content"][:200]
                img_rgb = None
                try:
                    if task == "animate":
                        ares = execute_anim_script(it["text"], width=w, height=h, transparent=tr)
                        if ares.ok and ares.frames:
                            img_rgb = render_rgba(np.asarray(ares.frames[0], dtype=np.uint8), scale=max(2, 256 // max(w, h)), background=(42, 46, 58))
                    elif task == "lpc_rig":
                        lres = execute_lpc_rig_script(it["text"])
                        if lres.ok and lres.frames_by_dir:
                            img_rgb = render_rgba(np.asarray(lres.frames_by_dir["down"][0], dtype=np.uint8), scale=4, background=(42, 46, 58))
                    else:
                        eres, _ = verify_canvas_script(it["text"], width=w, height=h, transparent=tr)
                        if eres.ok and eres.image is not None:
                            img_rgb = render_rgba(np.asarray(eres.image, dtype=np.uint8), scale=max(2, 256 // max(w, h)), background=(42, 46, 58))
                except Exception:
                    img_rgb = None
                if img_rgb is None:
                    it["vision_score"] = float(it.get("clip") or 0.5)
                    return

                buf = io.BytesIO()
                img_rgb.save(buf, format="PNG")
                b64 = base64.b64encode(buf.getvalue()).decode("ascii")
                async with sem:
                    try:
                        resp = await client.chat.completions.create(
                            model=args.vision_judge_model,
                            messages=[
                                {"role": "system", "content": sys_p},
                                {
                                    "role": "user",
                                    "content": [
                                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                                        {"type": "text", "text": f"Prompt ({w}x{h} {task}): {prompt}"},
                                    ],
                                },
                            ],
                            # Reasoning tokens count against this budget, so a small cap returns empty content.
                            max_completion_tokens=2000,
                            reasoning_effort="low",
                            response_format={"type": "json_object"},
                        )
                        val = float(json.loads(resp.choices[0].message.content or "")["score"])
                        norm = max(0.0, min(1.0, val / 10.0))
                    except Exception:
                        errs[0] += 1
                        norm = float(it.get("clip") or 0.5)
                it["vision_score"] = round(norm, 4)
                scored_vals.append(norm)

            tasks = [one_item(g, it) for g in raw_groups for it in g["items"]]
            print(f"Scoring {len(tasks)} rollouts via Multimodal Vision Judge ({args.vision_judge_model})...", flush=True)
            await asyncio.gather(*tasks)
            if errs[0] > 0.05 * len(tasks):
                raise RuntimeError(f"Vision judge failed on {errs[0]}/{len(tasks)} rollouts; refusing to blend its reward.")
            return {
                "model": args.vision_judge_model,
                "n_valid_scored": len(scored_vals),
                "errors": errs[0],
                "mean_vision_score": round(float(np.mean(scored_vals)), 4) if scored_vals else 0.0,
            }

        vj_summary = asyncio.run(_score_vision_rollouts())
        print(f"Multimodal Vision Judge summary: {json.dumps(vj_summary, indent=2)}", flush=True)

    # Phase 2B: Optional White Circle Policy API scoring via Halo's native WhiteCircleScorer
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
        base_w = max(0.0, 1.0 - wc_weight - vj_weight)
        for grp in raw_groups:
            for it in grp["items"]:
                wres = wc_results[idx]
                idx += 1
                it["wc_score"] = wres.combined_score
                it["wc_flagged"] = wres.flagged_terms
                if it["exec_ok"]:
                    v_part = vj_weight * float(it.get("vision_score", it["base_reward"])) if vj_weight > 0.0 else 0.0
                    it["final_reward"] = round(base_w * it["base_reward"] + v_part + wc_weight * wres.combined_score, 4)
                else:
                    # Non-executing code gets capped small partial credit only from White Circle safety/structure
                    it["final_reward"] = round(0.10 * wres.combined_score, 4)
    else:
        base_w = max(0.0, 1.0 - vj_weight)
        for grp in raw_groups:
            for it in grp["items"]:
                if it["exec_ok"] and vj_weight > 0.0:
                    it["final_reward"] = round(base_w * float(it["base_reward"]) + vj_weight * float(it.get("vision_score", it["base_reward"])), 4)
                else:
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
        "num_prompts": selected_count,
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
        "vision_judge_weight": vj_weight,
        "vision_judge_summary": vj_summary,
    }
    stats_path = args.output_jsonl.with_suffix(".stats.json")
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"Done! Wrote {kept} Offline GRPO groups to {args.output_jsonl} (dropped {dropped}).", flush=True)
    print(f"Saved stats to {stats_path}", flush=True)


if __name__ == "__main__":
    main()
