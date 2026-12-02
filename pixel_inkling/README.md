# Pixel-Inkling (`ft-inkling` + `modal` + `baseten` + `lovable`)

Multi-resolution (`32×32`, `64×64`, `128×128`) pixel art post-training for `thinkingmachines/Inkling-2-Mini` using White Circle **Halo**.

## Quickstart Pipeline (Pilot-First)

1. **Configure secrets (kept outside git in `/Users/area/white-circle-hackathon/.env`):**
   ```bash
   cp /Users/area/white-circle-hackathon/.env.example /Users/area/white-circle-hackathon/.env
   # Fill in HF_TOKEN and BASETEN_API_KEY, then authenticate Modal:
   uv tool install modal && modal setup
   bash pixel_inkling/scripts/setup_secrets.sh
   ```

2. **Phase 1 — Build `32×32` MIT Pilot Dataset on Modal:**
   ```bash
   modal run pixel_inkling/modal_app.py::build_dataset --n-32 4000 --eval-per-res 50 --push-to-hub thomasjvu/pixel-inkling-v1
   ```
   *(For `64×64` / `128×128` later, pass `--local_dir <cc0_png_folder>` or explicit `--allow_alucard` after license review.)*

3. **Run Base vs. Stage-1 Halo SFT Pilot on Modal `1× B200`:**
   ```bash
   modal run pixel_inkling/modal_app.py::evaluate --run-name base
   modal run pixel_inkling/modal_app.py::train_sft --hub-model-id thomasjvu/pixel-inkling-2-mini-sft
   modal run pixel_inkling/modal_app.py::evaluate --adapter /mnt/halo/checkpoints/inkling2-mini-pixel-sft --run-name sft
   ```
   Compare paired metrics and generate a side-by-side Base vs. SFT comparison sheet:
   ```bash
   python -m pixel_inkling.compare_evals \
     --baseline_dir /mnt/halo/evals/base \
     --candidate_dir /mnt/halo/evals/sft \
     --output_dir /tmp/pixel_inkling_compare
   ```

4. **Phase 2 — Baseten Vision Captioning + Stage-2 Halo Offline GRPO (DAPO):**
   ```bash
   modal run pixel_inkling/modal_app.py::caption_with_baseten --max-items 2000
   modal run pixel_inkling/modal_app.py::sample_offline_grpo --num-prompts 400 --group-size 6
   modal run pixel_inkling/modal_app.py::train_offline_grpo
   modal run pixel_inkling/modal_app.py::evaluate --adapter /mnt/halo/checkpoints/inkling2-mini-pixel-offline-grpo --run-name sft-rl
   ```

5. **Phase 3 — Stage Package & Deploy on Baseten Truss (for Lovable Studio):**
   ```bash
   python pixel_inkling/baseten_truss/prepare.py
   uv tool install truss && truss login
   truss push pixel_inkling/baseten_truss --publish
   ```
