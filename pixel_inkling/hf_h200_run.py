"""Self-contained Hugging Face Jobs (1x H200) runner for Pixel-Inkling.

Phases (each uploads artifacts to a private HF dataset repo immediately on completion):
  1. Base Inkling-2-Mini eval on fresh_prompts_55.jsonl (32/64 px, 3 seeds, n=165).
  2. White Circle Policy API eval on fresh_base_128 vs. fresh_v2_128 records (n=60 each).
  3. Sample 80x6=480 GRPO rollouts from thomasjvu/pixel-inkling-v2-mini scored with
     PixelCanvas sandbox + Craft + CLIP + White Circle Policy API (25% weight).
  4. Halo Offline GRPO (DAPO, KL 0.04, LoRA r=64) from v2 -> merge -> push private
     thomasjvu/pixel-inkling-v25-candidate.
  5. Evaluate v2.5 on fresh_prompts_128.jsonl (n=60) and fresh_prompts_55.jsonl (n=165).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi


RUN_REPO = os.environ.get("HF_RUN_REPO", "thomasjvu/pixel-inkling-hf-runs")
CANDIDATE_MODEL_REPO = os.environ.get("HF_CANDIDATE_REPO", "thomasjvu/pixel-inkling-v25-candidate")
BASE_MODEL = "thinkingmachines/Inkling-2-Mini"
V2_MODEL = "thomasjvu/pixel-inkling-v2-mini"
WORK_DIR = Path("/tmp/hf_run")


def _run(cmd: list[str], cwd: Path = Path("/workspace")) -> None:
    print(f"\n>>> RUN: {' '.join(cmd)}", flush=True)
    t0 = time.monotonic()
    env = os.environ.copy()
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    env["PYTHONPATH"] = f"{cwd}:{env.get('PYTHONPATH', '')}".rstrip(":")
    subprocess.run(cmd, cwd=str(cwd), env=env, check=True)
    print(f"<<< DONE in {time.monotonic() - t0:.1f}s", flush=True)


def _upload(api: HfApi, local_dir: Path, path_in_repo: str) -> None:
    print(f"Uploading {local_dir} -> {RUN_REPO}/{path_in_repo} ...", flush=True)
    api.upload_folder(
        repo_id=RUN_REPO,
        repo_type="dataset",
        folder_path=str(local_dir),
        path_in_repo=path_in_repo,
    )
    print(f"Uploaded {path_in_repo}", flush=True)


def phase1_base_55_eval(api: HfApi) -> None:
    out_dir = WORK_DIR / "evals" / "fresh_base_55"
    out_dir.mkdir(parents=True, exist_ok=True)
    _run(
        [
            sys.executable,
            "-m",
            "pixel_inkling.eval_canvas",
            "--model",
            BASE_MODEL,
            "--eval_data",
            "pixel_inkling/eval_banks/fresh_prompts_55.jsonl",
            "--seeds",
            "42,43,44",
            "--batch_size",
            "20",
            "--output_dir",
            str(out_dir),
        ]
    )
    _upload(api, out_dir, "evals/fresh_base_55")


def phase2_whitecircle_eval(api: HfApi) -> None:
    from pixel_inkling.canvas_prompts import CANVAS_SYSTEM_PROMPT, build_canvas_user_prompt
    from pixel_inkling.whitecircle_scorer import score_conversations_sync

    out_dir = WORK_DIR / "evals" / "whitecircle_fresh_128"
    out_dir.mkdir(parents=True, exist_ok=True)
    wc_cfg = Path("/workspace/pixel_inkling/whitecircle_policies_resolved.json")

    def score_records(records_path: Path, label: str) -> dict[str, Any]:
        rows = [json.loads(ln) for ln in records_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        convs: list[tuple[list[dict[str, str]], str]] = []
        for r in rows:
            res_str = str(r.get("resolution", "128x128"))
            w_str, _, h_str = res_str.partition("x")
            w = int(w_str) if w_str.isdigit() else 128
            h = int(h_str) if h_str.isdigit() else 128
            prompt_msgs = [
                {"role": "system", "content": CANVAS_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": build_canvas_user_prompt(
                        r["prompt"],
                        w,
                        h,
                        bool(r.get("transparent", True)),
                    ),
                },
            ]
            convs.append((prompt_msgs, str(r.get("raw_generation") or r.get("code") or "")))
        print(f"Scoring {len(convs)} {label} completions via White Circle API...", flush=True)
        results, summary = score_conversations_sync(convs, wc_cfg, max_concurrency=3)
        per_item = [
            {
                "id": rows[i].get("id", f"{label}_{i}"),
                "seed": rows[i].get("seed"),
                "exec_ok": rows[i].get("exec_ok"),
                "combined_score": res.combined_score,
                "term_scores": res.term_scores,
                "flagged_terms": res.flagged_terms,
                "scored_ok": res.scored_ok,
            }
            for i, res in enumerate(results)
        ]
        (out_dir / f"{label}_wc_records.jsonl").write_text(
            "\n".join(json.dumps(x) for x in per_item) + "\n", encoding="utf-8"
        )
        return summary

    base_rec = Path("/workspace/pixel_inkling/artifacts/fresh/base_128_eval_records.jsonl")
    v2_rec = Path("/workspace/pixel_inkling/artifacts/fresh/v2_128_eval_records.jsonl")
    summary = {
        "base_128": score_records(base_rec, "base_128"),
        "v2_128": score_records(v2_rec, "v2_128"),
    }
    (out_dir / "whitecircle_fresh_128_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print("White Circle fresh_128 summary:", json.dumps(summary, indent=2), flush=True)
    _upload(api, out_dir, "evals/whitecircle_fresh_128")


def phase3_sample_grpo_v25(api: HfApi) -> Path:
    grpo_dir = WORK_DIR / "grpo_v25"
    grpo_dir.mkdir(parents=True, exist_ok=True)
    train_pool = Path(
        api.hf_hub_download(
            repo_id=RUN_REPO,
            repo_type="dataset",
            filename="data/train_golden_v3_sft.jsonl",
            local_dir=str(WORK_DIR / "downloads"),
        )
    )
    out_jsonl = grpo_dir / "offline_grpo_v25.jsonl"
    _run(
        [
            sys.executable,
            "-m",
            "pixel_inkling.canvas_grpo_sampler",
            "--model",
            V2_MODEL,
            "--train_jsonl",
            str(train_pool),
            "--output_jsonl",
            str(out_jsonl),
            "--num_prompts",
            "80",
            "--group_size",
            "6",
            "--prompts_per_batch",
            "4",
            "--max_new_tokens",
            "2048",
            "--temperature",
            "0.85",
            "--reasoning_effort",
            "low",
            "--v3_reward",
            "--whitecircle_config",
            "pixel_inkling/whitecircle_policies_resolved.json",
            "--whitecircle_weight",
            "0.25",
            "--whitecircle_concurrency",
            "3",
            "--seed",
            "303",
        ]
    )
    _upload(api, grpo_dir, "grpo_v25")
    return out_jsonl


def phase4_train_and_merge_v25(api: HfApi, grpo_jsonl: Path) -> Path:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor, AutoTokenizer

    ckpt_dir = WORK_DIR / "checkpoints" / "v25-grpo"
    merged_dir = WORK_DIR / "checkpoints" / "v25-merged"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    merged_dir.mkdir(parents=True, exist_ok=True)

    src_cfg = Path("/workspace/pixel_inkling/configs/inkling2_mini_canvas_offline_grpo.yaml").read_text(
        encoding="utf-8"
    )
    patched = (
        src_cfg.replace("/mnt/halo/checkpoints/inkling2-mini-canvas-sft-merged", V2_MODEL)
        .replace("/mnt/halo/data/pixel_canvas_v1/offline_grpo_train.jsonl", str(grpo_jsonl))
        .replace("/mnt/halo/checkpoints/inkling2-mini-canvas-offline-grpo", str(ckpt_dir))
        .replace("learning_rate: 1.0e-05", "learning_rate: 8.0e-06")
    )
    run_cfg = WORK_DIR / "run_v25_offline_grpo.yaml"
    run_cfg.write_text(patched, encoding="utf-8")

    _run([sys.executable, "scripts/training/grpo/offline.py", str(run_cfg), "--report_to=none"])

    ap = ckpt_dir
    if not (ap / "adapter_config.json").exists():
        ckpts = sorted(
            [p for p in ap.glob("checkpoint-*") if (p / "adapter_config.json").exists()],
            key=lambda p: int(p.name.split("-")[-1]),
        )
        if not ckpts:
            raise FileNotFoundError(f"No LoRA checkpoint found in {ckpt_dir}")
        ap = ckpts[-1]
    print(f"Merging LoRA adapter {ap} into {V2_MODEL} ...", flush=True)
    tok = AutoTokenizer.from_pretrained(V2_MODEL, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        V2_MODEL, dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
    )
    merged = PeftModel.from_pretrained(model, str(ap)).merge_and_unload()
    merged.save_pretrained(merged_dir, safe_serialization=True)
    tok.save_pretrained(merged_dir)
    AutoProcessor.from_pretrained(BASE_MODEL, trust_remote_code=True).save_pretrained(merged_dir)
    cfg_path = merged_dir / "config.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        cfg.pop("quantization_config", None)
        cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    del merged, model
    torch.cuda.empty_cache()

    api.create_repo(repo_id=CANDIDATE_MODEL_REPO, repo_type="model", private=True, exist_ok=True)
    print(f"Pushing merged v2.5 candidate -> {CANDIDATE_MODEL_REPO} (private) ...", flush=True)
    api.upload_folder(
        repo_id=CANDIDATE_MODEL_REPO,
        repo_type="model",
        folder_path=str(merged_dir),
    )
    return merged_dir


def phase5_eval_v25(api: HfApi, merged_dir: Path) -> None:
    for name, bank in [
        ("fresh_v25_128", "pixel_inkling/eval_banks/fresh_prompts_128.jsonl"),
        ("fresh_v25_55", "pixel_inkling/eval_banks/fresh_prompts_55.jsonl"),
    ]:
        out_dir = WORK_DIR / "evals" / name
        out_dir.mkdir(parents=True, exist_ok=True)
        _run(
            [
                sys.executable,
                "-m",
                "pixel_inkling.eval_canvas",
                "--model",
                str(merged_dir),
                "--eval_data",
                bank,
                "--seeds",
                "42,43,44",
                "--batch_size",
                "20",
                "--output_dir",
                str(out_dir),
            ]
        )
        _upload(api, out_dir, f"evals/{name}")


def main() -> None:
    api = HfApi(token=os.environ.get("HF_TOKEN"))
    api.create_repo(repo_id=RUN_REPO, repo_type="dataset", private=True, exist_ok=True)
    WORK_DIR.mkdir(parents=True, exist_ok=True)

    print("=== Phase 1: Base Inkling-2-Mini eval on fresh_prompts_55 ===", flush=True)
    phase1_base_55_eval(api)

    print("=== Phase 2: White Circle Policy API eval on fresh_128 (Base vs v2) ===", flush=True)
    phase2_whitecircle_eval(api)

    print("=== Phase 3: Sample v2.5 Offline GRPO rollouts + White Circle scoring ===", flush=True)
    grpo_jsonl = phase3_sample_grpo_v25(api)

    print("=== Phase 4: Halo Offline GRPO training + LoRA merge -> v2.5 candidate ===", flush=True)
    merged_dir = phase4_train_and_merge_v25(api, grpo_jsonl)

    print("=== Phase 5: Evaluate v2.5 candidate on fresh_128 & fresh_55 ===", flush=True)
    phase5_eval_v25(api, merged_dir)

    print("\nALL 5 PHASES COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
