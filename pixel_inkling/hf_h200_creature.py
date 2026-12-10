"""HF Jobs run: creature SFT on top of v2 from traced-art programs, then the creature test set."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import yaml
from huggingface_hub import HfApi, hf_hub_download

from pixel_inkling.hf_h200_v4 import RUN_REPO, START_MODEL, _merge_lora, _run, _upload

WORK_DIR = Path("/tmp/hf_creature")
CANDIDATE_REPO = "thomasjvu/pixel-inkling-creature-candidate"


def main() -> None:
    api = HfApi(token=os.environ.get("HF_TOKEN"))
    data = hf_hub_download(
        repo_id=RUN_REPO, repo_type="dataset", filename="creature_data/train_creatures.jsonl", token=api.token
    )
    ckpt_dir = WORK_DIR / "checkpoints" / "creature-sft"
    cfg = yaml.safe_load(Path("pixel_inkling/configs/inkling2_mini_canvas_sft.yaml").read_text(encoding="utf-8"))
    cfg.update(
        model_name_or_path=START_MODEL,
        dataset=[data],
        output_dir=str(ckpt_dir),
        learning_rate=1.0e-4,
        num_train_epochs=3.0,
        warmup_steps=10,
        gradient_accumulation_steps=4,
        save_steps=100,
        eval_steps=100,
    )
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    run_cfg = WORK_DIR / "sft.yaml"
    run_cfg.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    _run([sys.executable, "scripts/training/sft.py", str(run_cfg), "--report_to=none"])
    merged = _merge_lora(START_MODEL, ckpt_dir, WORK_DIR / "checkpoints" / "creature-merged")

    out_dir = WORK_DIR / "evals" / "creatures"
    _run(
        [sys.executable, "-m", "pixel_inkling.eval_canvas", "--model", str(merged)]
        + ["--eval_data", "pixel_inkling/eval_banks/fresh_creatures.jsonl"]
        + ["--seeds", "42", "--batch_size", "13", "--max_new_tokens", "6144", "--output_dir", str(out_dir)]
    )
    _upload(api, out_dir, "creature/evals")
    api.create_repo(repo_id=CANDIDATE_REPO, private=True, exist_ok=True)
    api.upload_folder(repo_id=CANDIDATE_REPO, folder_path=str(merged))
    print("CREATURE RUN COMPLETE", flush=True)


if __name__ == "__main__":
    main()
