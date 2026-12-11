"""HF Jobs run: rebuild v4 from its three LoRA adapters, score it beside the base and v2, then publish it.

`--publish_only` rebuilds and publishes without scoring.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

from pixel_inkling.hf_h200_v4 import BASE_MODEL, RUN_REPO, START_MODEL, _merge_lora, _run, _upload

WORK_DIR = Path("/tmp/hf_ship")
MODEL_REPO = "thomasjvu/pixel-inkling-v4-mini"
BANKS = Path("pixel_inkling/eval_banks")


def _score(api: HfApi, model: str, bank: str, prompt_version: str, name: str) -> None:
    out_dir = WORK_DIR / "evals" / name
    _run(
        [sys.executable, "-m", "pixel_inkling.eval_canvas", "--model", model]
        + ["--eval_data", str(BANKS / f"{bank}.jsonl"), "--seeds", "42,43,44", "--batch_size", "20"]
        + ["--prompt_version", prompt_version, "--output_dir", str(out_dir)]
    )
    _upload(api, out_dir, f"ship/{name}")


def _build_v4(api: HfApi) -> Path:
    adapters = Path(
        snapshot_download(RUN_REPO, repo_type="dataset", allow_patterns="v4/adapters/*", token=api.token)
    )
    model = START_MODEL
    for stage in ("v4-sft", "v4-vlm", "v4-grpo"):
        merged = _merge_lora(model, adapters / "v4" / "adapters" / stage, WORK_DIR / "merged" / stage)
        if model != START_MODEL:
            shutil.rmtree(model)
        model = str(merged)
    return Path(model)


def _score_studio(api: HfApi, model: Path) -> None:
    """Animation and general-QA checks; the empty rig bank skips the test that needs the sprite library."""
    data_dir = WORK_DIR / "studio_data"
    data_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(BANKS / "fresh_prompts_anim.jsonl", data_dir / "eval_anim_prompts.jsonl")
    (data_dir / "eval_lpc_rig_prompts.jsonl").write_text("", encoding="utf-8")
    out_dir = WORK_DIR / "evals" / "v4_studio"
    _run(
        [sys.executable, "-m", "pixel_inkling.eval_studio_modes", "--model", str(model)]
        + ["--data_dir", str(data_dir), "--output_dir", str(out_dir)]
    )
    _upload(api, out_dir, "ship/v4_studio")


def _score_all(api: HfApi, v4: Path) -> None:

    _score(api, str(v4), "fresh_focus", "v2", "v4_focus")
    _score(api, START_MODEL, "fresh_focus", "v1", "v2_focus")
    _score(api, BASE_MODEL, "fresh_focus", "v2", "base_focus")
    _score_studio(api, v4)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--publish_only", action="store_true")
    args = parser.parse_args()
    api = HfApi(token=os.environ.get("HF_TOKEN"))
    v4 = _build_v4(api)
    if not args.publish_only:
        _score_all(api, v4)
    api.create_repo(repo_id=MODEL_REPO, exist_ok=True)
    api.upload_folder(repo_id=MODEL_REPO, folder_path=str(v4))
    print(f"SHIP RUN COMPLETE: {MODEL_REPO}", flush=True)


if __name__ == "__main__":
    main()
