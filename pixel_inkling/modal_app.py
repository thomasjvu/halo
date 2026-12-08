"""Modal orchestration app for Pixel-Inkling on Halo (Blackwell B200 + Volumes v2).

Runs the entire post-training lifecycle on Modal:
  1. build_dataset         -> Build deduplicated 32x32 / 64x64 / 128x128 PX1 dataset
  2. caption_with_baseten  -> Enrich sprite prompts via Baseten Model APIs
  3. train_sft             -> Halo Stage-1 LoRA SFT on Inkling-2-Mini (1x B200)
  4. sample_offline_grpo   -> Sample K=6 candidates + SigLIP/structural rewards (1x B200)
  5. train_offline_grpo    -> Halo Stage-2 Offline GRPO (DAPO) on Inkling-2-Mini (1x B200)
  6. evaluate              -> Reproducible 3-seed Base vs. SFT vs. SFT+RL eval (1x B200)

Examples:
    modal run pixel_inkling/modal_app.py::build_dataset --n-32 4000 --n-64 3000 --n-128 1500
    modal run pixel_inkling/modal_app.py::caption_with_baseten --max-items 2000
    modal run pixel_inkling/modal_app.py::train_sft
    modal run pixel_inkling/modal_app.py::evaluate --adapter /mnt/halo/checkpoints/inkling2-mini-pixel-sft
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import modal

APP_NAME = "pixel-inkling-halo"
VOLUME_NAME = "pixel-inkling-runs"
HALO_IMAGE_TAG = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)

# Lightweight CPU image for dataset building and Baseten vision captioning.
cpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("datasets", "pillow", "numpy", "openai", "huggingface_hub")
    .env(
        {
            "PYTHONPATH": "/workspace",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
        }
    )
    .add_local_dir("pixel_inkling", remote_path="/workspace/pixel_inkling")
)

# Official White Circle Halo Blackwell 1.3.0 image for GPU training & eval.
gpu_image = (
    modal.Image.from_registry(HALO_IMAGE_TAG)
    .entrypoint([])
    .env(
        {
            "PYTHONPATH": "/workspace",
            "HALO_IN_CONTAINER": "1",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
        }
    )
    .add_local_dir("pixel_inkling", remote_path="/workspace/pixel_inkling")
)


def _ensure_dirs() -> None:
    for sub in ("hf", "hf/datasets", "tmp", "data/pixel_inkling_v1", "checkpoints", "evals"):
        (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)


def _run(cmd: list[str], cwd: str = "/workspace") -> None:
    print(f"+ {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd=cwd, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed with exit code {proc.returncode}: {' '.join(cmd)}")


@app.function(
    image=cpu_image,
    cpu=8,
    memory=16384,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=2 * 3600,
)
def build_dataset(
    n_32: int = 4000,
    n_64: int = 0,
    n_128: int = 0,
    eval_per_res: int = 50,
    push_to_hub: str = "",
    private: bool = True,
) -> None:
    _ensure_dirs()
    cmd = [
        "python",
        "-m",
        "pixel_inkling.dataset_builder",
        "--output_dir",
        "/mnt/halo/data/pixel_inkling_v1",
        "--n_32",
        str(n_32),
        "--n_64",
        str(n_64),
        "--n_128",
        str(n_128),
        "--eval_per_res",
        str(eval_per_res),
    ]
    if push_to_hub:
        cmd.extend(["--push_to_hub", push_to_hub])
        if private:
            cmd.append("--private")
    _run(cmd)
    volume.commit()


@app.function(
    image=cpu_image,
    cpu=4,
    memory=8192,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("baseten-secret")],
    timeout=3 * 3600,
)
def caption_with_baseten(
    model: str = "Qwen/Qwen2.5-VL-72B-Instruct",
    concurrency: int = 8,
    max_items: int = 0,
) -> None:
    _ensure_dirs()
    cmd = [
        "python",
        "-m",
        "pixel_inkling.baseten_captioner",
        "--input_jsonl",
        "/mnt/halo/data/pixel_inkling_v1/train_sft.jsonl",
        "--output_jsonl",
        "/mnt/halo/data/pixel_inkling_v1/train_sft_captioned.jsonl",
        "--model",
        model,
        "--concurrency",
        str(concurrency),
    ]
    if max_items > 0:
        cmd.extend(["--max_items", str(max_items)])
    _run(cmd)
    volume.commit()


@app.function(
    image=gpu_image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=6 * 3600,
)
def train_sft(
    dataset_path: str = "/mnt/halo/data/pixel_inkling_v1/train_sft.jsonl",
    output_dir: str = "/mnt/halo/checkpoints/inkling2-mini-pixel-sft",
    num_train_epochs: float = 3.0,
    learning_rate: float = 1.5e-4,
    hub_model_id: str = "",
) -> None:
    _ensure_dirs()
    # Patch dataset path in a temporary runtime YAML so Halo's strict CLI config checks pass cleanly.
    src_cfg = Path("/workspace/pixel_inkling/configs/inkling2_mini_pixel_sft.yaml").read_text(encoding="utf-8")
    run_cfg = Path("/mnt/halo/tmp/run_sft.yaml")
    run_cfg.write_text(
        src_cfg.replace("/mnt/halo/data/pixel_inkling_v1/train_sft.jsonl", dataset_path),
        encoding="utf-8",
    )

    cmd = [
        "python",
        "scripts/training/sft.py",
        str(run_cfg),
        f"--output_dir={output_dir}",
        f"--num_train_epochs={num_train_epochs}",
        f"--learning_rate={learning_rate}",
        "--report_to=none",
    ]
    if hub_model_id:
        cmd.extend(["--push_to_hub=true", f"--hub_model_id={hub_model_id}"])
    _run(cmd)
    volume.commit()


@app.function(
    image=gpu_image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=4 * 3600,
)
def sample_offline_grpo(
    adapter_path: str = "/mnt/halo/checkpoints/inkling2-mini-pixel-sft",
    train_jsonl: str = "/mnt/halo/data/pixel_inkling_v1/train_sft.jsonl",
    output_jsonl: str = "/mnt/halo/data/pixel_inkling_v1/offline_grpo_train.jsonl",
    num_prompts: int = 400,
    group_size: int = 6,
) -> None:
    _ensure_dirs()
    cmd = [
        "python",
        "-m",
        "pixel_inkling.offline_grpo_sampler",
        "--model",
        "thinkingmachines/Inkling-2-Mini",
        "--adapter",
        adapter_path,
        "--train_jsonl",
        train_jsonl,
        "--output_jsonl",
        output_jsonl,
        "--num_prompts",
        str(num_prompts),
        "--group_size",
        str(group_size),
    ]
    _run(cmd)
    volume.commit()


@app.function(
    image=gpu_image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=6 * 3600,
)
def train_offline_grpo(
    model_path: str = "/mnt/halo/checkpoints/inkling2-mini-pixel-sft-merged",
    dataset_path: str = "/mnt/halo/data/pixel_inkling_v1/offline_grpo_train.jsonl",
    output_dir: str = "/mnt/halo/checkpoints/inkling2-mini-pixel-offline-grpo",
    learning_rate: float = 1.0e-5,
) -> None:
    _ensure_dirs()
    src_cfg = Path("/workspace/pixel_inkling/configs/inkling2_mini_pixel_offline_grpo.yaml").read_text(encoding="utf-8")
    run_cfg = Path("/mnt/halo/tmp/run_offline_grpo.yaml")
    run_cfg.write_text(
        src_cfg.replace("/mnt/halo/data/pixel_inkling_v1/offline_grpo_train.jsonl", dataset_path),
        encoding="utf-8",
    )

    cmd = [
        "python",
        "scripts/training/grpo/offline.py",
        str(run_cfg),
        f"--model_name_or_path={model_path}",
        f"--output_dir={output_dir}",
        f"--learning_rate={learning_rate}",
        "--report_to=none",
    ]
    _run(cmd)
    volume.commit()


@app.function(
    image=gpu_image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=4 * 3600,
)
def evaluate(
    model: str = "thinkingmachines/Inkling-2-Mini",
    adapter: str = "",
    eval_data: str = "/mnt/halo/data/pixel_inkling_v1/eval_prompts.jsonl",
    run_name: str = "base",
    seeds: str = "42,43,44",
    max_items: int = 0,
    batch_size: int = 25,
    max_new_tokens: int = 1536,
) -> None:
    _ensure_dirs()
    out_dir = f"/mnt/halo/evals/{run_name}"
    cmd = [
        "python",
        "-m",
        "pixel_inkling.eval_pixel_inkling",
        "--model",
        model,
        "--eval_data",
        eval_data,
        "--output_dir",
        out_dir,
        "--seeds",
        seeds,
        "--batch_size",
        str(batch_size),
        "--max_new_tokens",
        str(max_new_tokens),
    ]
    if adapter:
        cmd.extend(["--adapter", adapter])
    if max_items > 0:
        cmd.extend(["--max_items", str(max_items)])
    _run(cmd)
    volume.commit()
