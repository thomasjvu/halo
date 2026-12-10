"""Pixel-Inkling v4 full Hugging Face Jobs (1x H200) training + evaluation pipeline.

Upgrades Pixel-Inkling v2 to PixelCanvas v2 artist primitives (Bayer gradients, cel-shaded
ellipses/polys/rects, organic clusters, Bezier curves, glow halos, ASCII pixel-art stamps,
and selective colored outlines) via:
  Stage 1: Cohesive Artist Text SFT (Visual-Loop v4 dataset + studio replay)
  Stage 2: Native Multimodal Vision Self-Refinement SFT (Halo SFT-VLM)
  Stage 3: Aesthetic-VLM (35%) + White Circle (25%) + CLIP (25%) + Craft (15%) Offline GRPO
  Stage 4: Fresh non-overlapping eval (128px, 32/64px)
Only the LoRA adapters are uploaded. `HF_GRPO_SAMPLES` names saved rollouts in the run repo to train Stage 3 on.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, hf_hub_download


RUN_REPO = os.environ.get("HF_RUN_REPO", "thomasjvu/pixel-inkling-hf-runs")
BASE_MODEL = "thinkingmachines/Inkling-2-Mini"
START_MODEL = "thomasjvu/pixel-inkling-v2-mini"
WORK_DIR = Path("/tmp/hf_v4")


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


def _find_adapter(adapter_dir: Path) -> Path:
    if (adapter_dir / "adapter_config.json").exists():
        return adapter_dir
    ckpts = sorted(
        [p for p in adapter_dir.glob("checkpoint-*") if (p / "adapter_config.json").exists()],
        key=lambda p: int(p.name.split("-")[-1]),
    )
    if not ckpts:
        raise FileNotFoundError(f"No LoRA checkpoint found in {adapter_dir}")
    return ckpts[-1]


def _save_adapter(api: HfApi, stage: str) -> None:
    """Upload one stage's LoRA; the three of them rebuild the final model from `START_MODEL`."""
    api.upload_folder(
        repo_id=RUN_REPO,
        repo_type="dataset",
        folder_path=str(_find_adapter(WORK_DIR / "checkpoints" / stage)),
        path_in_repo=f"v4/adapters/{stage}",
        allow_patterns=["adapter_config.json", "adapter_model.safetensors"],
    )
    print(f"Uploaded {stage} adapter", flush=True)


def _merge_lora(base_model_path: str, adapter_dir: Path, merged_dir: Path) -> Path:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor, AutoTokenizer

    ap = _find_adapter(adapter_dir)
    print(f"Merging LoRA {ap} into {base_model_path} -> {merged_dir}", flush=True)
    tok = AutoTokenizer.from_pretrained(base_model_path, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        base_model_path, dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
    )
    merged = PeftModel.from_pretrained(model, str(ap)).merge_and_unload()
    merged_dir.mkdir(parents=True, exist_ok=True)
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
    return merged_dir


def download_v4_data() -> Path:
    data_dir = WORK_DIR / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    tar_path = hf_hub_download(
        repo_id=RUN_REPO,
        filename="v4_data/v4_dataset_bundle.tar.gz",
        repo_type="dataset",
        token=os.environ.get("HF_TOKEN"),
    )
    with tarfile.open(tar_path, "r:gz") as tf:
        tf.extractall(data_dir)
    print(f"Extracted v4 dataset bundle to {data_dir}", flush=True)
    return data_dir


def stage1_artist_sft(data_dir: Path) -> Path:
    import yaml

    sft_jsonl = data_dir / "train_v4_combined_sft.jsonl"
    ckpt_dir = WORK_DIR / "checkpoints" / "v4-sft"
    merged_dir = WORK_DIR / "checkpoints" / "v4-sft-merged"

    cfg = yaml.safe_load(Path("/workspace/pixel_inkling/configs/inkling2_mini_canvas_sft.yaml").read_text(encoding="utf-8"))
    cfg["model_name_or_path"] = START_MODEL
    cfg["dataset"] = [str(sft_jsonl)]
    cfg["output_dir"] = str(ckpt_dir)
    cfg["learning_rate"] = 6.0e-5
    cfg["num_train_epochs"] = 3.0
    cfg["warmup_steps"] = 5
    cfg["save_steps"] = 25
    cfg["eval_steps"] = 25
    cfg["gradient_accumulation_steps"] = 4
    run_cfg = WORK_DIR / "run_v4_sft.yaml"
    run_cfg.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    _run([sys.executable, "scripts/training/sft.py", str(run_cfg), "--report_to=none"])
    return _merge_lora(START_MODEL, ckpt_dir, merged_dir)


def stage2_vlm_refine_sft(data_dir: Path, sft_merged_dir: Path) -> Path:
    raw_vlm = data_dir / "train_v4_vlm_refine.jsonl"
    if not raw_vlm.exists():
        print("No VLM refine JSONL found; skipping Stage 2.", flush=True)
        return sft_merged_dir

    # Rewrite relative image paths to absolute paths for Halo SFT-VLM
    img_dir = data_dir / "imgs"
    resolved_rows: list[str] = []
    for ln in raw_vlm.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        row = json.loads(ln)
        img_path = img_dir / row["image_rel"]
        if not img_path.exists():
            continue
        for msg in row.get("messages", []):
            content = msg.get("content")
            if isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "image":
                        part["path"] = str(img_path)
        resolved_rows.append(json.dumps({"messages": row["messages"]}, ensure_ascii=False))

    if len(resolved_rows) < 20:
        print(f"Only {len(resolved_rows)} VLM refine pairs (<20); skipping Stage 2.", flush=True)
        return sft_merged_dir

    vlm_jsonl = WORK_DIR / "train_v4_vlm_resolved.jsonl"
    vlm_jsonl.write_text("\n".join(resolved_rows) + "\n", encoding="utf-8")
    print(f"Prepared {len(resolved_rows)} Halo SFT-VLM refinement pairs.", flush=True)

    ckpt_dir = WORK_DIR / "checkpoints" / "v4-vlm"
    merged_dir = WORK_DIR / "checkpoints" / "v4-vlm-merged"
    src_cfg = Path("/workspace/pixel_inkling/configs/inkling2_mini_vlm_refine_sft.yaml").read_text(encoding="utf-8")
    patched = (
        src_cfg.replace("/mnt/halo/checkpoints/inkling2-mini-canvas-sft-merged", str(sft_merged_dir))
        .replace("/mnt/halo/data/pixel_canvas_v1/train_vlm_refine.jsonl", str(vlm_jsonl))
        .replace("/mnt/halo/checkpoints/inkling2-mini-vlm-refine-sft", str(ckpt_dir))
        .replace("learning_rate: 8.0e-05", "learning_rate: 5.0e-05")
    )
    run_cfg = WORK_DIR / "run_v4_vlm_sft.yaml"
    run_cfg.write_text(patched, encoding="utf-8")
    _run([sys.executable, "scripts/training/sft.py", str(run_cfg), "--report_to=none"])
    return _merge_lora(str(sft_merged_dir), ckpt_dir, merged_dir)


def stage3_aesthetic_grpo(api: HfApi, data_dir: Path, start_dir: Path) -> Path:
    grpo_dir = WORK_DIR / "grpo_v4"
    grpo_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = grpo_dir / "offline_grpo_v4.jsonl"
    sft_jsonl = data_dir / "train_v4_canvas_sft.jsonl"

    saved = os.environ.get("HF_GRPO_SAMPLES")
    if saved:
        out_jsonl = Path(
            hf_hub_download(repo_id=RUN_REPO, repo_type="dataset", filename=saved, token=api.token)
        )
        print(f"Reusing scored rollouts from {RUN_REPO}/{saved}", flush=True)
    else:
        _run(
            [
                sys.executable,
                "-m",
                "pixel_inkling.canvas_grpo_sampler",
                "--model",
                str(start_dir),
                "--train_jsonl",
                str(sft_jsonl),
                "--output_jsonl",
                str(out_jsonl),
                "--num_prompts",
                "64",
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
                "--vision_judge_weight",
                "0.35",
                "--vision_judge_model",
                "gpt-5.4-mini",
                "--vision_judge_concurrency",
                "16",
                "--whitecircle_config",
                "pixel_inkling/whitecircle_policies_resolved.json",
                "--whitecircle_weight",
                "0.25",
                "--whitecircle_concurrency",
                "3",
                "--seed",
                "404",
            ]
        )
        _upload(api, grpo_dir, "v4/grpo_v4")

    ckpt_dir = WORK_DIR / "checkpoints" / "v4-grpo"
    merged_dir = WORK_DIR / "checkpoints" / "v4-final-merged"
    src_cfg = Path("/workspace/pixel_inkling/configs/inkling2_mini_canvas_offline_grpo.yaml").read_text(
        encoding="utf-8"
    )
    patched = (
        src_cfg.replace("/mnt/halo/checkpoints/inkling2-mini-canvas-sft-merged", str(start_dir))
        .replace("/mnt/halo/data/pixel_canvas_v1/offline_grpo_train.jsonl", str(out_jsonl))
        .replace("/mnt/halo/checkpoints/inkling2-mini-canvas-offline-grpo", str(ckpt_dir))
        .replace("learning_rate: 1.0e-05", "learning_rate: 8.0e-06")
    )
    run_cfg = WORK_DIR / "run_v4_grpo.yaml"
    run_cfg.write_text(patched, encoding="utf-8")
    _run([sys.executable, "scripts/training/grpo/offline.py", str(run_cfg), "--report_to=none"])
    return _merge_lora(str(start_dir), ckpt_dir, merged_dir)


def stage4_eval_v4(api: HfApi, final_dir: Path) -> None:
    for name, bank in [
        ("fresh_v4_128", "pixel_inkling/eval_banks/fresh_prompts_128.jsonl"),
        ("fresh_v4_55", "pixel_inkling/eval_banks/fresh_prompts_55.jsonl"),
    ]:
        out_dir = WORK_DIR / "evals" / name
        out_dir.mkdir(parents=True, exist_ok=True)
        _run(
            [
                sys.executable,
                "-m",
                "pixel_inkling.eval_canvas",
                "--model",
                str(final_dir),
                "--eval_data",
                bank,
                "--seeds",
                "42,43,44",
                "--batch_size",
                "20",
                "--prompt_version",
                "v2",
                "--output_dir",
                str(out_dir),
            ]
        )
        _upload(api, out_dir, f"v4/evals/{name}")


def main() -> None:
    api = HfApi(token=os.environ.get("HF_TOKEN"))
    api.create_repo(repo_id=RUN_REPO, repo_type="dataset", private=True, exist_ok=True)
    WORK_DIR.mkdir(parents=True, exist_ok=True)

    data_dir = download_v4_data()

    print("=== Stage 1: PixelCanvas v2 Artist SFT ===", flush=True)
    sft_merged = stage1_artist_sft(data_dir)
    _save_adapter(api, "v4-sft")

    print("=== Stage 2: Native Vision Self-Refinement SFT ===", flush=True)
    vlm_merged = stage2_vlm_refine_sft(data_dir, sft_merged)
    if vlm_merged != sft_merged:
        _save_adapter(api, "v4-vlm")

    print("=== Stage 3: Aesthetic-VLM + White Circle Offline GRPO ===", flush=True)
    final_merged = stage3_aesthetic_grpo(api, data_dir, vlm_merged)

    try:
        _save_adapter(api, "v4-grpo")
    finally:  # a refused upload must not cost the evaluation
        print("=== Stage 4: Fresh Non-Overlapping Evals (v4) ===", flush=True)
        stage4_eval_v4(api, final_merged)

    print("\nPIXEL-INKLING V4 PIPELINE COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
