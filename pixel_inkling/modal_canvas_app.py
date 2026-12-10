"""Modal orchestration app for the PixelCanvas championship pipeline (32x32 + 64x64).

Pipeline stages:
  1. synthesize_dataset  -> OpenRouter frontier teacher + live sandbox craft filter
  2. eval_canvas         -> Reproducible 3-seed Base vs. SFT vs. SFT+RL eval (CLIP + Craft)
  3. train_sft           -> Stage-1 Halo SFT (LoRA r=64) on Inkling-2-Mini (1x B200)
  4. merge_lora          -> Merge Stage-1 LoRA -> BF16 for Stage-2 Offline GRPO / Hub export
  5. sample_offline_grpo -> Batched K=6 rollouts + deterministic Craft + CLIP rewards
  6. train_offline_grpo  -> Stage-2 Halo Offline GRPO (DAPO) on Inkling-2-Mini (1x B200)
  7. push_to_hub         -> Upload adapter or merged model cleanly to Hugging Face Hub
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import modal

APP_NAME = "pixel-inkling-canvas"
VOLUME_NAME = "pixel-inkling-runs"
HALO_IMAGE_TAG = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)

cpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("datasets", "pillow", "numpy", "openai", "huggingface_hub")
    .env({"PYTHONPATH": "/workspace", "HF_HOME": "/mnt/halo/hf"})
    .add_local_dir("pixel_inkling", remote_path="/workspace/pixel_inkling")
)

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
    for sub in ("hf", "hf/datasets", "tmp", "data/pixel_canvas_v1", "checkpoints", "evals"):
        (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)


def _run(cmd: list[str], cwd: str = "/workspace") -> None:
    print(f"+ {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd=cwd, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}")


@app.function(
    image=cpu_image,
    cpu=4,
    memory=8192,
    volumes={"/mnt/halo": volume},
    secrets=[
        modal.Secret.from_name("huggingface-secret"),
        modal.Secret.from_name("openrouter-secret"),
    ],
    timeout=3 * 3600,
)
def synthesize_dataset(
    models: str = "google/gemini-3.8-flash,google/gemini-3.7-flash,google/gemini-3.6-flash,openai/gpt-5.6-luna-pro",
    base_url: str = "https://openrouter.ai/api/v1",
    api_key_env: str = "OPENROUTER_API_KEY",
    n_32: int = 750,
    n_64_sprites: int = 275,
    n_64_landscapes: int = 225,
    rpm_per_model: float = 16.0,
    min_craft: float = 0.78,
    push_to_hub: str = "thomasjvu/pixel-inkling-canvas-v1",
    private: bool = True,
) -> None:
    _ensure_dirs()
    cmd = [
        "python",
        "-m",
        "pixel_inkling.canvas_synthesizer",
        "--output_dir",
        "/mnt/halo/data/pixel_canvas_v1",
        "--models",
        models,
        "--base_url",
        base_url,
        "--api_key_env",
        api_key_env,
        "--n_32",
        str(n_32),
        "--n_64_sprites",
        str(n_64_sprites),
        "--n_64_landscapes",
        str(n_64_landscapes),
        "--rpm_per_model",
        str(rpm_per_model),
        "--min_craft",
        str(min_craft),
    ]
    if push_to_hub:
        cmd.extend(["--push_to_hub", push_to_hub])
        if private:
            cmd.append("--private")
    try:
        _run(cmd)
    finally:
        volume.commit()


@app.function(
    image=cpu_image,
    cpu=4,
    memory=8192,
    volumes={"/mnt/halo": volume},
    secrets=[
        modal.Secret.from_name("huggingface-secret"),
        modal.Secret.from_name("openai-secret"),
    ],
    timeout=2 * 3600,
)
def synthesize_animations(
    model: str = "gpt-5.4-mini",
    n_32: int = 300,
    n_64: int = 180,
    concurrency: int = 24,
) -> None:
    _ensure_dirs()
    cmd = [
        "python",
        "-m",
        "pixel_inkling.anim_and_edit",
        "animate",
        "--output_dir",
        "/mnt/halo/data/pixel_canvas_v1",
        "--model",
        model,
        "--n_32",
        str(n_32),
        "--n_64",
        str(n_64),
        "--concurrency",
        str(concurrency),
    ]
    try:
        _run(cmd)
    finally:
        volume.commit()


@app.function(
    image=cpu_image,
    cpu=4,
    memory=8192,
    volumes={"/mnt/halo": volume},
    secrets=[
        modal.Secret.from_name("huggingface-secret"),
        modal.Secret.from_name("openai-secret"),
    ],
    timeout=2 * 3600,
)
def synthesize_edits(
    model: str = "gpt-5.4-mini",
    source_jsonl: str = "/mnt/halo/data/pixel_canvas_v1/train_sft.jsonl",
    n_edits: int = 450,
    concurrency: int = 24,
) -> None:
    _ensure_dirs()
    cmd = [
        "python",
        "-m",
        "pixel_inkling.anim_and_edit",
        "edit",
        "--output_dir",
        "/mnt/halo/data/pixel_canvas_v1",
        "--source_jsonl",
        source_jsonl,
        "--model",
        model,
        "--n_edits",
        str(n_edits),
        "--concurrency",
        str(concurrency),
    ]
    try:
        _run(cmd)
    finally:
        volume.commit()


@app.function(
    image=cpu_image,
    cpu=4,
    memory=8192,
    volumes={"/mnt/halo": volume},
    secrets=[
        modal.Secret.from_name("huggingface-secret"),
        modal.Secret.from_name("openai-secret"),
    ],
    timeout=2 * 3600,
)
def synthesize_4dir(
    model: str = "gpt-5.4-mini",
    n_32: int = 180,
    n_64: int = 120,
    concurrency: int = 24,
) -> None:
    _ensure_dirs()
    cmd = [
        "python",
        "-m",
        "pixel_inkling.spritesheet_4dir",
        "--output_dir",
        "/mnt/halo/data/pixel_canvas_v1",
        "--model",
        model,
        "--n_32",
        str(n_32),
        "--n_64",
        str(n_64),
        "--concurrency",
        str(concurrency),
    ]
    try:
        _run(cmd)
    finally:
        volume.commit()


@app.function(
    image=cpu_image,
    cpu=4,
    memory=8192,
    volumes={"/mnt/halo": volume},
    secrets=[
        modal.Secret.from_name("huggingface-secret"),
        modal.Secret.from_name("openai-secret"),
    ],
    timeout=2 * 3600,
)
def synthesize_128(
    model: str = "gpt-6-luna",
    n_sprites: int = 90,
    n_scenes: int = 90,
    n_eval: int = 20,
    concurrency: int = 20,
) -> None:
    _ensure_dirs()
    cmd = [
        "python",
        "-m",
        "pixel_inkling.synth_128",
        "--output_dir",
        "/mnt/halo/data/pixel_canvas_v1",
        "--model",
        model,
        "--n_sprites",
        str(n_sprites),
        "--n_scenes",
        str(n_scenes),
        "--n_eval",
        str(n_eval),
        "--concurrency",
        str(concurrency),
    ]
    try:
        _run(cmd)
    finally:
        volume.commit()


@app.function(
    image=cpu_image,
    cpu=4,
    memory=8192,
    volumes={"/mnt/halo": volume},
    secrets=[
        modal.Secret.from_name("huggingface-secret"),
        modal.Secret.from_name("openai-secret"),
    ],
    timeout=2 * 3600,
)
def synthesize_luna_polish(
    model: str = "gpt-6-luna",
    n_64_sprites: int = 140,
    n_64_landscapes: int = 120,
    n_anim_32: int = 80,
    n_anim_64: int = 60,
    concurrency: int = 20,
) -> None:
    _ensure_dirs()
    cmd = [
        "python",
        "-m",
        "pixel_inkling.luna_polish_synth",
        "--output_dir",
        "/mnt/halo/data/pixel_canvas_v1",
        "--model",
        model,
        "--n_64_sprites",
        str(n_64_sprites),
        "--n_64_landscapes",
        str(n_64_landscapes),
        "--n_anim_32",
        str(n_anim_32),
        "--n_anim_64",
        str(n_anim_64),
        "--concurrency",
        str(concurrency),
    ]
    try:
        _run(cmd)
    finally:
        volume.commit()


@app.function(
    image=cpu_image,
    cpu=4,
    memory=8192,
    volumes={"/mnt/halo": volume},
    secrets=[
        modal.Secret.from_name("huggingface-secret"),
        modal.Secret.from_name("openai-secret"),
    ],
    timeout=2 * 3600,
)
def synthesize_lpc_rig(
    model: str = "gpt-6-luna",
    n_train: int = 220,
    n_eval: int = 20,
    concurrency: int = 16,
    fresh: bool = True,
) -> None:
    _ensure_dirs()
    cmd = [
        "python",
        "-m",
        "pixel_inkling.lpc_rig",
        "--output_dir",
        "/mnt/halo/data/pixel_canvas_v1",
        "--model",
        model,
        "--n_train",
        str(n_train),
        "--n_eval",
        str(n_eval),
        "--concurrency",
        str(concurrency),
    ]
    if fresh:
        cmd.append("--fresh")
    try:
        _run(cmd)
    finally:
        volume.commit()


@app.function(
    image=cpu_image,
    cpu=4,
    memory=8192,
    volumes={"/mnt/halo": volume},
    secrets=[
        modal.Secret.from_name("huggingface-secret"),
        modal.Secret.from_name("openai-secret"),
    ],
    timeout=2 * 3600,
)
def synthesize_visual_refine(
    source_jsonl: str = "/mnt/halo/data/pixel_canvas_v1/train_sft.jsonl",
    model: str = "gpt-5.4-mini",
    n_items: int = 260,
    concurrency: int = 20,
) -> None:
    _ensure_dirs()
    cmd = [
        "python",
        "-m",
        "pixel_inkling.visual_refine",
        "--source_jsonl",
        source_jsonl,
        "--output_dir",
        "/mnt/halo/data/pixel_canvas_v1",
        "--model",
        model,
        "--n_items",
        str(n_items),
        "--concurrency",
        str(concurrency),
    ]
    try:
        _run(cmd)
    finally:
        volume.commit()


@app.function(
    image=modal.Image.debian_slim(python_version="3.12").apt_install("git").pip_install("pillow"),
    cpu=4,
    memory=8192,
    volumes={"/mnt/halo": volume},
    timeout=1800,
)
def setup_lpc_assets() -> dict:
    """Shallow-clone Universal LPC open-license spritesheet library onto /mnt/halo/assets/lpc and index walk layers."""
    from pathlib import Path
    import subprocess

    lpc_root = Path("/mnt/halo/assets/lpc")
    lpc_root.parent.mkdir(parents=True, exist_ok=True)
    if not (lpc_root / "spritesheets").exists():
        subprocess.run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "https://github.com/LiberatedPixelCup/Universal-LPC-Spritesheet-Character-Generator.git",
                str(lpc_root),
            ],
            check=True,
        )

    # Index every sheet_definition JSON that provides a walk animation
    defs_dir = lpc_root / "sheet_definitions"
    catalog: dict[str, list[dict]] = {}
    for jf in sorted(defs_dir.rglob("*.json")):
        try:
            d = json.loads(jf.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(d, dict) or "layer_1" not in d:
            continue
        anims = d.get("animations", [])
        if "walk" not in anims:
            continue
        type_name = str(d.get("type_name") or jf.parent.name)
        variants = d.get("variants", [])
        if not variants:
            continue
        # Verify at least one body type path exists on disk
        layer1 = d.get("layer_1", {})
        sample_rel = None
        for btype in ("female", "male", "teen", "muscular"):
            if btype in layer1:
                sample_rel = layer1[btype]
                break
        if not sample_rel:
            continue
        catalog.setdefault(type_name, []).append(
            {
                "id": jf.stem,
                "name": d.get("name", jf.stem),
                "type_name": type_name,
                "def_path": str(jf.relative_to(lpc_root)),
                "variants": variants[:16],
                "zpos": int(layer1.get("zPos", 50)),
                "credits": d.get("credits", [])[:3],
            }
        )

    out_path = lpc_root / "lpc_catalog_summary.json"
    out_path.write_text(json.dumps(catalog, indent=2), encoding="utf-8")
    volume.commit()
    summary = {k: len(v) for k, v in sorted(catalog.items())}
    print("Indexed Universal LPC walk categories:", json.dumps(summary, indent=2), flush=True)
    return summary


@app.function(
    image=cpu_image,
    cpu=2,
    memory=4096,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=1800,
)
def merge_unified_dataset(push_to_hub: str = "thomasjvu/pixel-inkling-canvas-v1", private: bool = True) -> dict:
    """Combine static + 4-frame animation + sprite-edit + LPC character rig JSONLs into one unified Halo SFT corpus."""
    import random
    from datasets import Dataset, DatasetDict

    base = Path("/mnt/halo/data/pixel_canvas_v1")
    files = [
        ("static", base / "train_sft.jsonl"),
        ("animate", base / "train_anim.jsonl"),
        ("edit", base / "train_edit.jsonl"),
        ("lpc_rig", base / "train_lpc_rig.jsonl"),
        ("luna_polish", base / "train_luna_polish.jsonl"),
        ("res_128", base / "train_128.jsonl"),
    ]
    unified: list[dict] = []
    counts: dict[str, int] = {}
    for label, path in files:
        if not path.exists():
            counts[label] = 0
            continue
        rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        counts[label] = len(rows)
        for r in rows:
            unified.append(
                {
                    "id": r["id"],
                    "task": r.get("task", label),
                    "width": int(r["width"]),
                    "height": int(r["height"]),
                    "transparent": bool(r.get("transparent", True)),
                    "category": r.get("category", label),
                    "prompt": r.get("prompt", ""),
                    "code": r.get("code", ""),
                    "craft_score": float(r.get("craft_score", 0.0)),
                    "teacher_model": r.get("teacher_model", ""),
                    "messages": r["messages"],
                }
            )
    random.Random(42).shuffle(unified)
    out_path = base / "train_unified_sft.jsonl"
    out_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in unified) + "\n", encoding="utf-8")

    # Also build Stage-1B Luna+LPC Polish mix (all Luna polish + all LPC rig + replay of static/edit)
    luna_rows = [r for r in unified if "luna" in str(r.get("teacher_model", "")) or r.get("task") == "lpc_rig"]
    replay_pool = [r for r in unified if r.get("task") in ("static", "edit") and "luna" not in str(r.get("teacher_model", ""))]
    random.Random(77).shuffle(replay_pool)
    polish_mix = luna_rows + replay_pool[:180]
    random.Random(77).shuffle(polish_mix)
    (base / "train_luna_lpc_polish.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in polish_mix) + "\n", encoding="utf-8"
    )
    volume.commit()
    print(f"Unified SFT dataset: {len(unified)} rows -> {counts} | Stage-1B polish mix: {len(polish_mix)} rows", flush=True)

    if push_to_hub and unified:
        train_ds = Dataset.from_list(unified)
        eval_rows = []
        ep = base / "eval_prompts.jsonl"
        if ep.exists():
            from pixel_inkling.canvas_prompts import CANVAS_SYSTEM_PROMPT, build_canvas_user_prompt

            for ln in ep.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    e = json.loads(ln)
                    w, h, tr = int(e["width"]), int(e["height"]), bool(e.get("transparent", True))
                    eval_rows.append(
                        {
                            "id": e["id"],
                            "task": "static",
                            "width": w,
                            "height": h,
                            "transparent": tr,
                            "category": e.get("category", "eval"),
                            "prompt": e["prompt"],
                            "code": "",
                            "craft_score": 0.0,
                            "teacher_model": "",
                            "messages": [
                                {"role": "system", "content": CANVAS_SYSTEM_PROMPT},
                                {"role": "user", "content": build_canvas_user_prompt(e["prompt"], w, h, tr)},
                            ],
                        }
                    )
        if eval_rows:
            eval_ds = Dataset.from_list(eval_rows, features=train_ds.features)
            DatasetDict({"train": train_ds, "eval": eval_ds}).push_to_hub(push_to_hub, private=private)
        else:
            DatasetDict({"train": train_ds}).push_to_hub(push_to_hub, private=private)
        print(f"Pushed unified dataset to https://huggingface.co/datasets/{push_to_hub}", flush=True)
    return {"total": len(unified), "counts": counts}


@app.function(
    image=gpu_image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=4 * 3600,
)
def eval_canvas(
    run_name: str = "canvas_base",
    adapter: str = "",
    model: str = "thinkingmachines/Inkling-2-Mini",
    eval_data: str = "/mnt/halo/data/pixel_canvas_v1/eval_prompts.jsonl",
    seeds: str = "42,43,44",
    batch_size: int = 20,
    max_new_tokens: int = 2048,
    reasoning_effort: str = "low",
    max_items: int = 0,
) -> None:
    from pixel_inkling.canvas_prompts import generate_prompt_bank

    volume.reload()
    _ensure_dirs()
    eval_path = Path(eval_data)
    if not eval_path.exists():
        # Write the exact deterministic held-out eval bank (seed=42) if synthesis hasn't run yet.
        _, eval_items = generate_prompt_bank(seed=42)
        eval_path.parent.mkdir(parents=True, exist_ok=True)
        with eval_path.open("w", encoding="utf-8") as f:
            for item in eval_items:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        volume.commit()

    out_dir = f"/mnt/halo/evals/{run_name}"
    cmd = [
        "python",
        "-m",
        "pixel_inkling.eval_canvas",
        "--model",
        model,
        "--eval_data",
        str(eval_path),
        "--output_dir",
        out_dir,
        "--seeds",
        seeds,
        "--batch_size",
        str(batch_size),
        "--max_new_tokens",
        str(max_new_tokens),
        "--reasoning_effort",
        reasoning_effort,
    ]
    if adapter:
        cmd.extend(["--adapter", adapter])
    if max_items > 0:
        cmd.extend(["--max_items", str(max_items)])
    _run(cmd)
    volume.commit()


@app.function(
    image=gpu_image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=2 * 3600,
)
def eval_studio_modes(
    run_name: str = "canvas_base",
    adapter: str = "",
    model: str = "thinkingmachines/Inkling-2-Mini",
    batch_size: int = 20,
    seed: int = 42,
    data_dir: str = "/mnt/halo/data/pixel_canvas_v1",
) -> None:
    volume.reload()
    _ensure_dirs()
    out_dir = f"/mnt/halo/evals/{run_name}_studio"
    cmd = [
        "python",
        "-m",
        "pixel_inkling.eval_studio_modes",
        "--model",
        model,
        "--data_dir",
        data_dir,
        "--output_dir",
        out_dir,
        "--batch_size",
        str(batch_size),
        "--seed",
        str(seed),
    ]
    if adapter:
        cmd.extend(["--adapter", adapter])
    _run(cmd)
    volume.commit()


@app.function(
    image=gpu_image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=4 * 3600,
)
def train_sft(
    dataset_path: str = "/mnt/halo/data/pixel_canvas_v1/train_sft.jsonl",
    output_dir: str = "/mnt/halo/checkpoints/inkling2-mini-canvas-sft",
    model_path: str = "thinkingmachines/Inkling-2-Mini",
    num_train_epochs: float = 3.0,
    learning_rate: float = 1.5e-4,
) -> None:
    _ensure_dirs()
    src_cfg = Path("/workspace/pixel_inkling/configs/inkling2_mini_canvas_sft.yaml").read_text(encoding="utf-8")
    run_cfg = Path("/mnt/halo/tmp/run_canvas_sft.yaml")
    run_cfg.write_text(
        src_cfg.replace("/mnt/halo/data/pixel_canvas_v1/train_sft.jsonl", dataset_path),
        encoding="utf-8",
    )
    cmd = [
        "python",
        "scripts/training/sft.py",
        str(run_cfg),
        f"--model_name_or_path={model_path}",
        f"--output_dir={output_dir}",
        f"--num_train_epochs={num_train_epochs}",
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
    timeout=2 * 3600,
)
def train_vlm_refine_sft(
    model_path: str = "/mnt/halo/checkpoints/inkling2-mini-canvas-sft-merged",
    dataset_path: str = "/mnt/halo/data/pixel_canvas_v1/train_vlm_refine.jsonl",
    output_dir: str = "/mnt/halo/checkpoints/inkling2-mini-vlm-refine-sft",
    num_train_epochs: float = 2.0,
    learning_rate: float = 8.0e-5,
    max_length: int = 6144,
) -> None:
    from transformers import AutoProcessor

    volume.reload()
    _ensure_dirs()
    mp = Path(model_path)
    if mp.exists() and not (mp / "preprocessor_config.json").exists():
        print(f"Saving Inkling-2-Mini AutoProcessor (preprocessor_config.json) into {mp}...", flush=True)
        AutoProcessor.from_pretrained("thinkingmachines/Inkling-2-Mini", trust_remote_code=True).save_pretrained(mp)
        volume.commit()
    src_cfg = Path("/workspace/pixel_inkling/configs/inkling2_mini_vlm_refine_sft.yaml").read_text(encoding="utf-8")
    run_cfg = Path("/mnt/halo/tmp/run_vlm_refine_sft.yaml")
    run_cfg.write_text(
        src_cfg.replace("/mnt/halo/data/pixel_canvas_v1/train_vlm_refine.jsonl", dataset_path),
        encoding="utf-8",
    )
    cmd = [
        "python",
        "scripts/training/sft.py",
        str(run_cfg),
        f"--model_name_or_path={model_path}",
        f"--output_dir={output_dir}",
        f"--num_train_epochs={num_train_epochs}",
        f"--learning_rate={learning_rate}",
        f"--max_length={max_length}",
        "--report_to=none",
    ]
    _run(cmd)
    volume.commit()


@app.function(
    image=gpu_image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=2 * 3600,
)
def eval_visual_refine(
    run_name: str = "canvas_sft_vref",
    turn1_run_name: str = "canvas_sft",
    model: str = "thinkingmachines/Inkling-2-Mini",
    adapter: str = "",
    max_items: int = 55,
    batch_size: int = 8,
    max_new_tokens: int = 1536,
) -> None:
    _ensure_dirs()
    cmd = [
        "python",
        "-m",
        "pixel_inkling.eval_visual_refine",
        "--model",
        model,
        "--turn1_eval_dir",
        f"/mnt/halo/evals/{turn1_run_name}",
        "--output_dir",
        f"/mnt/halo/evals/{run_name}",
        "--max_items",
        str(max_items),
        "--batch_size",
        str(batch_size),
        "--max_new_tokens",
        str(max_new_tokens),
    ]
    if adapter:
        cmd.extend(["--adapter", adapter])
    _run(cmd)
    volume.commit()


@app.function(
    image=gpu_image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=2 * 3600,
)
def merge_lora(
    adapter_path: str = "/mnt/halo/checkpoints/inkling2-mini-canvas-sft",
    output_dir: str = "/mnt/halo/checkpoints/inkling2-mini-canvas-sft-merged",
    base_model: str = "thinkingmachines/Inkling-2-Mini",
) -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor, AutoTokenizer

    volume.reload()
    _ensure_dirs()
    ap = Path(adapter_path)
    if not (ap / "adapter_config.json").exists():
        ckpts = sorted(
            [p for p in ap.glob("checkpoint-*") if (p / "adapter_config.json").exists()],
            key=lambda p: int(p.name.split("-")[-1]),
        )
        if ckpts:
            ap = ckpts[-1]
            print(f"Resolved latest LoRA checkpoint: {ap}", flush=True)
    tok = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        base_model, dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
    )
    merged = PeftModel.from_pretrained(model, str(ap)).merge_and_unload()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(out, safe_serialization=True)
    tok.save_pretrained(out)
    AutoProcessor.from_pretrained("thinkingmachines/Inkling-2-Mini", trust_remote_code=True).save_pretrained(out)
    cfg_path = out / "config.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        cfg.pop("quantization_config", None)
        cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    volume.commit()


@app.function(
    image=gpu_image,
    cpu=2,
    memory=4096,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("whitecircle-secret")],
    timeout=600,
)
def setup_whitecircle_policies(
    policies_path: str = "/workspace/pixel_inkling/whitecircle_policies.json",
    output_json: str = "/mnt/halo/data/pixel_canvas_v1/whitecircle_policies_resolved.json",
    region: str = "us",
) -> dict:
    """Create/sync Pixel-Inkling White Circle policies via Halo's native tool and save resolved IDs."""
    import os
    import yaml

    _ensure_dirs()
    env_id = os.environ["WHITECIRCLE_ENVIRONMENT_ID"]
    cmd = [
        "python",
        "scripts/before_training/create_whitecircle_policies.py",
        "--environment-id",
        env_id,
        "--policies",
        policies_path,
        "--region",
        region,
    ]
    print(f"+ {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd="/workspace", capture_output=True, text=True, check=False)
    print(proc.stdout, flush=True)
    if proc.returncode != 0:
        print(proc.stderr, flush=True)
        raise RuntimeError(f"create_whitecircle_policies failed ({proc.returncode})")

    # Parse the YAML `rewards:` block printed by Halo's create-whitecircle-policies tool
    yaml_start = proc.stdout.find("rewards:")
    if yaml_start < 0:
        raise RuntimeError(f"Could not find 'rewards:' YAML block in output:\n{proc.stdout}")
    parsed = yaml.safe_load(proc.stdout[yaml_start:])
    terms: dict[str, dict] = {}
    for entry in parsed.get("rewards", []):
        name = entry["name"]
        terms[name] = {
            "policies": list(entry.get("policies", [])),
            "checklist": list(entry.get("checklist", [])),
        }

    resolved = {
        "environment_id": env_id,
        "region": region,
        "weights": {"code_safety": 0.25, "pixel_craft": 0.50, "studio_modes": 0.25},
        "terms": terms,
        "halo_rewards_yaml": proc.stdout[yaml_start:].strip(),
    }
    out_p = Path(output_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(resolved, indent=2), encoding="utf-8")
    volume.commit()
    print(f"Saved resolved White Circle policy config to {output_json}", flush=True)
    return resolved


@app.function(
    image=gpu_image,
    cpu=4,
    memory=8192,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("whitecircle-secret")],
    timeout=1800,
)
def score_eval_whitecircle(
    run_name: str = "canvas_base",
    whitecircle_config: str = "/mnt/halo/data/pixel_canvas_v1/whitecircle_policies_resolved.json",
    max_concurrency: int = 3,
) -> dict:
    """Score a completed eval run's generations.jsonl via Halo's native WhiteCircleScorer."""
    from pixel_inkling.canvas_prompts import CANVAS_SYSTEM_PROMPT, build_canvas_user_prompt
    from pixel_inkling.whitecircle_scorer import score_conversations_sync

    volume.reload()
    eval_dir = Path(f"/mnt/halo/evals/{run_name}")
    gen_path = eval_dir / "eval_records.jsonl"
    if not gen_path.exists():
        raise FileNotFoundError(f"Missing {gen_path}")

    rows = [json.loads(ln) for ln in gen_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    convs = []
    for r in rows:
        if "width" in r and "height" in r:
            w, h = int(r["width"]), int(r["height"])
        else:
            w, h = (int(x) for x in str(r.get("resolution", "32x32")).split("x"))
        pmsgs = [
            {"role": "system", "content": CANVAS_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": build_canvas_user_prompt(r["prompt"], w, h, bool(r.get("transparent", True))),
            },
        ]
        convs.append((pmsgs, r.get("raw_generation", r.get("generated_text", ""))))

    results, summary = score_conversations_sync(
        convs,
        Path(whitecircle_config),
        max_concurrency=max_concurrency,
    )
    out_details = eval_dir / "whitecircle_details.jsonl"
    with out_details.open("w", encoding="utf-8") as f:
        for r, wres in zip(rows, results, strict=True):
            f.write(
                json.dumps(
                    {
                        "id": r.get("id"),
                        "seed": r.get("seed"),
                        "category": r.get("category"),
                        "combined_score": wres.combined_score,
                        "term_scores": wres.term_scores,
                        "flagged_terms": wres.flagged_terms,
                        "details": wres.details,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    summary_path = eval_dir / "whitecircle_summary.json"
    summary_path.write_text(json.dumps({"run_name": run_name, **summary}, indent=2), encoding="utf-8")
    volume.commit()
    print(f"White Circle eval summary ({run_name}): {json.dumps(summary, indent=2)}", flush=True)
    return summary


@app.function(
    image=gpu_image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[
        modal.Secret.from_name("huggingface-secret"),
        modal.Secret.from_name("whitecircle-secret"),
    ],
    timeout=4 * 3600,
)
def sample_offline_grpo(
    model_path: str = "thinkingmachines/Inkling-2-Mini",
    adapter_path: str = "",
    train_jsonl: str = "/mnt/halo/data/pixel_canvas_v1/train_unified_sft.jsonl",
    output_jsonl: str = "/mnt/halo/data/pixel_canvas_v1/offline_grpo_train.jsonl",
    num_prompts: int = 96,
    group_size: int = 6,
    prompts_per_batch: int = 2,
    whitecircle_config: str = "/mnt/halo/data/pixel_canvas_v1/whitecircle_policies_resolved.json",
    whitecircle_weight: float = 0.25,
) -> None:
    _ensure_dirs()
    cmd = [
        "python",
        "-m",
        "pixel_inkling.canvas_grpo_sampler",
        "--model",
        model_path,
        "--train_jsonl",
        train_jsonl,
        "--output_jsonl",
        output_jsonl,
        "--num_prompts",
        str(num_prompts),
        "--group_size",
        str(group_size),
        "--prompts_per_batch",
        str(prompts_per_batch),
        "--whitecircle_weight",
        str(whitecircle_weight),
    ]
    if adapter_path:
        cmd.extend(["--adapter", adapter_path])
    if whitecircle_config:
        cmd.extend(["--whitecircle_config", whitecircle_config])
    _run(cmd)
    volume.commit()


@app.function(
    image=gpu_image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=2 * 3600,
)
def sample_offline_grpo_shard(
    shard_idx: int,
    num_shards: int,
    model_path: str,
    train_jsonl: str,
    shards_dir: str,
    num_prompts: int = 96,
    group_size: int = 6,
    prompts_per_batch: int = 4,
    v3_reward: bool = False,
) -> str:
    volume.reload()
    _ensure_dirs()
    raw_out = f"{shards_dir}/raw_shard_{shard_idx:02d}.jsonl"
    cmd = [
        "python",
        "-m",
        "pixel_inkling.canvas_grpo_sampler",
        "--model",
        model_path,
        "--train_jsonl",
        train_jsonl,
        "--output_jsonl",
        raw_out,
        "--raw_output_jsonl",
        raw_out,
        "--num_prompts",
        str(num_prompts),
        "--group_size",
        str(group_size),
        "--prompts_per_batch",
        str(prompts_per_batch),
        "--shard_idx",
        str(shard_idx),
        "--num_shards",
        str(num_shards),
    ]
    if v3_reward:
        cmd.append("--v3_reward")
    _run(cmd)
    volume.commit()
    return raw_out


@app.function(
    image=gpu_image,
    cpu=4,
    memory=16384,
    volumes={"/mnt/halo": volume},
    secrets=[
        modal.Secret.from_name("whitecircle-secret"),
        modal.Secret.from_name("openai-secret"),
    ],
    timeout=3600,
)
def merge_and_score_offline_grpo(
    shards_dir: str = "/mnt/halo/data/pixel_canvas_v1/grpo_shards",
    output_jsonl: str = "/mnt/halo/data/pixel_canvas_v1/offline_grpo_train.jsonl",
    group_size: int = 6,
    whitecircle_config: str = "/mnt/halo/data/pixel_canvas_v1/whitecircle_policies_resolved.json",
    whitecircle_weight: float = 0.25,
    vision_judge_weight: float = 0.0,
    vision_judge_model: str = "gpt-6-luna",
) -> None:
    volume.reload()
    cmd = [
        "python",
        "-m",
        "pixel_inkling.canvas_grpo_sampler",
        "--merge_raw_dir",
        shards_dir,
        "--output_jsonl",
        output_jsonl,
        "--group_size",
        str(group_size),
        "--whitecircle_weight",
        str(whitecircle_weight),
        "--vision_judge_weight",
        str(vision_judge_weight),
        "--vision_judge_model",
        vision_judge_model,
    ]
    if whitecircle_config:
        cmd.extend(["--whitecircle_config", whitecircle_config])
    _run(cmd)
    volume.commit()


@app.function(
    image=gpu_image,
    cpu=2,
    memory=4096,
    timeout=3 * 3600,
)
def sample_offline_grpo_parallel(
    model_path: str = "/mnt/halo/checkpoints/inkling2-mini-studio-vlm-merged",
    train_jsonl: str = "/mnt/halo/data/pixel_canvas_v1/train_unified_sft.jsonl",
    output_jsonl: str = "/mnt/halo/data/pixel_canvas_v1/offline_grpo_train.jsonl",
    shards_dir: str = "/mnt/halo/data/pixel_canvas_v1/grpo_shards",
    num_prompts: int = 96,
    group_size: int = 6,
    prompts_per_batch: int = 4,
    num_shards: int = 4,
    whitecircle_config: str = "/mnt/halo/data/pixel_canvas_v1/whitecircle_policies_resolved.json",
    whitecircle_weight: float = 0.25,
    v3_reward: bool = False,
    vision_judge_weight: float = 0.0,
    vision_judge_model: str = "gpt-6-luna",
) -> None:
    args_list = [
        (i, num_shards, model_path, train_jsonl, shards_dir, num_prompts, group_size, prompts_per_batch, v3_reward)
        for i in range(num_shards)
    ]
    outputs = list(sample_offline_grpo_shard.starmap(args_list))
    print(f"All {num_shards} parallel B200 shards finished: {outputs}", flush=True)
    merge_and_score_offline_grpo.remote(
        shards_dir=shards_dir,
        output_jsonl=output_jsonl,
        group_size=group_size,
        whitecircle_config=whitecircle_config,
        whitecircle_weight=whitecircle_weight,
        vision_judge_weight=vision_judge_weight,
        vision_judge_model=vision_judge_model,
    )


@app.function(
    image=gpu_image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=4 * 3600,
)
def train_offline_grpo(
    model_path: str = "/mnt/halo/checkpoints/inkling2-mini-canvas-sft-merged",
    dataset_path: str = "/mnt/halo/data/pixel_canvas_v1/offline_grpo_train.jsonl",
    output_dir: str = "/mnt/halo/checkpoints/inkling2-mini-canvas-offline-grpo",
    learning_rate: float = 1.0e-5,
) -> None:
    volume.reload()
    _ensure_dirs()
    src_cfg = Path("/workspace/pixel_inkling/configs/inkling2_mini_canvas_offline_grpo.yaml").read_text(encoding="utf-8")
    run_cfg = Path("/mnt/halo/tmp/run_canvas_grpo.yaml")
    run_cfg.write_text(
        src_cfg.replace("/mnt/halo/data/pixel_canvas_v1/offline_grpo_train.jsonl", dataset_path),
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
    cpu=4,
    memory=8192,
    timeout=15 * 60,
)
def run_cpu_tests() -> None:
    _run(["pytest", "-q", "pixel_inkling/tests"])
    _run(["ruff", "check", "pixel_inkling"])


@app.function(
    image=gpu_image,
    cpu=8,
    memory=32768,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3600,
)
def upload_hf_model(
    local_dir: str = "/mnt/halo/checkpoints/pixel-inkling-v2-final",
    repo_id: str = "thomasjvu/pixel-inkling-v2-mini",
    readme_path: str = "/workspace/pixel_inkling/MODEL_CARD.md",
    private: bool = True,
) -> None:
    import shutil
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    src = Path(local_dir)
    if Path(readme_path).exists():
        shutil.copy2(readme_path, src / "README.md")
    api.upload_folder(
        folder_path=str(src),
        repo_id=repo_id,
        repo_type="model",
        commit_message="Upload Pixel-Inkling-2-Mini post-trained checkpoint (Halo SFT + VLM + Offline GRPO)",
    )
    print(f"Uploaded {local_dir} -> https://huggingface.co/{repo_id} (private={private})", flush=True)


@app.function(
    image=gpu_image,
    gpu="L4",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3600,
)
def clip_audit_sft_v3(
    input_jsonl: str = "/mnt/halo/data/pixel_canvas_v1/train_unified_sft.jsonl",
    output_scored: str = "/mnt/halo/data/pixel_canvas_v1/train_unified_sft_clip_scored.jsonl",
    output_purified: str = "/mnt/halo/data/pixel_canvas_v1/train_unified_sft_purified.jsonl",
) -> None:
    _ensure_dirs()
    _run([
        "python", "-m", "pixel_inkling.v3_pipeline", "clip_audit",
        "--input_jsonl", input_jsonl,
        "--output_scored", output_scored,
        "--output_purified", output_purified,
    ])
    volume.commit()


@app.function(
    image=cpu_image,
    cpu=4,
    memory=8192,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("openai-secret")],
    timeout=2 * 3600,
)
def synthesize_v3_masterpieces(
    output_jsonl: str = "/mnt/halo/data/pixel_canvas_v1/train_v3_masterpieces.jsonl",
    model: str = "gpt-6-luna",
    n_land64: int = 160,
    n_128: int = 160,
    n_sprites: int = 100,
    n_lpc: int = 80,
    concurrency: int = 24,
) -> None:
    _ensure_dirs()
    _run([
        "python", "-m", "pixel_inkling.v3_pipeline", "synth_v3",
        "--output_jsonl", output_jsonl,
        "--model", model,
        "--n_land64", str(n_land64),
        "--n_128", str(n_128),
        "--n_sprites", str(n_sprites),
        "--n_lpc", str(n_lpc),
        "--concurrency", str(concurrency),
    ])
    volume.commit()


@app.function(
    image=gpu_image,
    gpu="L4",
    volumes={"/mnt/halo": volume},
    secrets=[
        modal.Secret.from_name("huggingface-secret"),
        modal.Secret.from_name("openai-secret"),
    ],
    timeout=2 * 3600,
)
def build_v3_golden_and_vlm(
    purified_old: str = "/mnt/halo/data/pixel_canvas_v1/train_unified_sft_clip_scored.jsonl",
    new_v3: str = "/mnt/halo/data/pixel_canvas_v1/train_v3_masterpieces.jsonl",
    existing_vlm: str = "/mnt/halo/data/pixel_canvas_v1/train_vlm_refine.jsonl",
    output_sft_v3: str = "/mnt/halo/data/pixel_canvas_v1/train_golden_v3_sft.jsonl",
    output_vlm_v3: str = "/mnt/halo/data/pixel_canvas_v1/train_vlm_refine_v3.jsonl",
    vlm_img_dir: str = "/mnt/halo/data/pixel_canvas_v1/refine_imgs_v3",
    model: str = "gpt-6-luna",
    n_vision_upgrades: int = 360,
) -> None:
    volume.reload()
    _ensure_dirs()
    _run([
        "python", "-m", "pixel_inkling.v3_pipeline", "build_golden_vlm",
        "--purified_old", purified_old,
        "--new_v3", new_v3,
        "--existing_vlm", existing_vlm,
        "--output_sft_v3", output_sft_v3,
        "--output_vlm_v3", output_vlm_v3,
        "--vlm_img_dir", vlm_img_dir,
        "--model", model,
        "--n_vision_upgrades", str(n_vision_upgrades),
    ])
    volume.commit()


@app.function(
    image=cpu_image,
    cpu=4,
    memory=8192,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("openai-secret")],
    timeout=3600,
)
def run_blinded_arena(
    baseline_run: str = "canvas_base",
    candidate_run: str = "canvas_v3",
    output_name: str = "arena_base_vs_v3.json",
    baseline_name: str = "base",
    candidate_name: str = "pixel_inkling_v3",
    judge_model: str = "gpt-6-luna",
) -> None:
    volume.reload()
    _run([
        "python", "-m", "pixel_inkling.blinded_arena",
        "--baseline_dir", f"/mnt/halo/evals/{baseline_run}",
        "--candidate_dir", f"/mnt/halo/evals/{candidate_run}",
        "--output_json", f"/mnt/halo/evals/{output_name}",
        "--baseline_name", baseline_name,
        "--candidate_name", candidate_name,
        "--judge_model", judge_model,
    ])
    volume.commit()


@app.function(
    image=cpu_image,
    cpu=1,
    memory=2048,
    volumes={"/mnt/halo": volume},
    timeout=24 * 3600,
)
def run_v3_chain(num_prompts: int = 192, num_shards: int = 8, vision_judge_weight: float = 0.30) -> None:
    """Run v3 from the Stage-1 adapter to the merged Offline GRPO model.

    A stage whose marker exists is skipped, so a rerun continues after the last finished stage. The
    result is not written to `pixel-inkling-v3-final`, the path serving auto-loads: promote it there
    only after it beats v2 on the eval.
    """
    ckpt = "/mnt/halo/checkpoints"
    data = "/mnt/halo/data/pixel_canvas_v1"
    sft_adapter = f"{ckpt}/inkling2-mini-v3-sft"
    sft_merged = f"{ckpt}/inkling2-mini-v3-sft-merged"
    vlm_adapter = f"{ckpt}/inkling2-mini-v3-vlm"
    vlm_merged = f"{ckpt}/inkling2-mini-v3-vlm-merged"
    grpo_data = f"{data}/offline_grpo_train_v3.jsonl"
    grpo_adapter = f"{ckpt}/inkling2-mini-v3-grpo"
    grpo_merged = f"{ckpt}/inkling2-mini-v3-grpo-merged"
    stages = [
        ("merge_sft", merge_lora, {"adapter_path": sft_adapter, "output_dir": sft_merged}),
        (
            "train_vlm",
            train_vlm_refine_sft,
            {
                "model_path": sft_merged,
                "dataset_path": f"{data}/train_vlm_refine_v3.jsonl",
                "output_dir": vlm_adapter,
                # 128px rows run past the recipe's 6144 once the image expands
                "max_length": 10240,
            },
        ),
        ("merge_vlm", merge_lora, {"adapter_path": vlm_adapter, "output_dir": vlm_merged, "base_model": sft_merged}),
        (
            "sample_grpo",
            sample_offline_grpo_parallel,
            {
                "model_path": vlm_merged,
                "train_jsonl": f"{data}/train_golden_v3_sft.jsonl",
                "output_jsonl": grpo_data,
                "shards_dir": f"{data}/grpo_shards_v3",
                "num_prompts": num_prompts,
                "num_shards": num_shards,
                "v3_reward": True,
                "vision_judge_weight": vision_judge_weight,
            },
        ),
        (
            "train_grpo",
            train_offline_grpo,
            {"model_path": vlm_merged, "dataset_path": grpo_data, "output_dir": grpo_adapter},
        ),
        ("merge_grpo", merge_lora, {"adapter_path": grpo_adapter, "output_dir": grpo_merged, "base_model": vlm_merged}),
    ]
    markers = Path(f"{ckpt}/.v3_chain")
    for name, stage, kwargs in stages:
        volume.reload()
        marker = markers / name
        if marker.exists():
            print(f"[v3 chain] skip {name} (done)", flush=True)
            continue
        print(f"[v3 chain] start {name}", flush=True)
        stage.remote(**kwargs)
        markers.mkdir(parents=True, exist_ok=True)
        marker.write_text("done\n", encoding="utf-8")
        volume.commit()
        print(f"[v3 chain] done {name}", flush=True)


@app.function(image=cpu_image, cpu=1, memory=2048, timeout=6 * 3600)
def run_fresh_eval(label: str, model: str, seeds: str = "42,43,44") -> None:
    """Score one model on the training-disjoint banks: 32/64, 128, studio modes, then White Circle."""
    fresh = "/mnt/halo/data/pixel_canvas_v1/fresh_eval"
    runs = {f"fresh_{label}": "eval_prompts.jsonl", f"fresh_{label}_128": "eval_128_prompts.jsonl"}
    calls = [
        eval_canvas.spawn(run_name=run, model=model, eval_data=f"{fresh}/{bank}", seeds=seeds, batch_size=20)
        for run, bank in runs.items()
    ]
    calls.append(eval_studio_modes.spawn(run_name=f"fresh_{label}", model=model, data_dir=fresh))
    for call in calls:
        call.get()
    for run in runs:
        score_eval_whitecircle.remote(run_name=run)


@app.local_entrypoint()
def fresh_eval_suite(models: str) -> None:
    """`models` is `label=path,label=path`; each model is evaluated in parallel."""
    pairs = [entry.split("=", 1) for entry in models.split(",")]
    list(run_fresh_eval.starmap(pairs))
