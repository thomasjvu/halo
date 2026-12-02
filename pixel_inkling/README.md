# Pixel-Inkling (`ft-inkling` + `modal` + `baseten` + `lovable`)

Multi-resolution (`32×32`, `64×64`, `128×128`) pixel art post-training for `thinkingmachines/Inkling-2-Mini` using White Circle **Halo**.

## Quickstart Pipeline

1. **Configure secrets (kept outside git in `/Users/area/white-circle-hackathon/.env`):**
   ```bash
   cp /Users/area/white-circle-hackathon/.env.example /Users/area/white-circle-hackathon/.env
   # Fill in HF_TOKEN and BASETEN_API_KEY, then authenticate Modal:
   uv tool install modal && modal setup
   bash pixel_inkling/scripts/setup_secrets.sh
   ```

2. **Build deduplicated multi-res (`32×32`, `64×64`, `128×128`) PX1 dataset on Modal:**
   ```bash
   modal run pixel_inkling/modal_app.py::build_dataset --n-32 4000 --n-64 3000 --n-128 1500 --push-to-hub thomasjvu/pixel-inkling-v1
   ```

3. **Enrich captions using Baseten Model APIs (vision):**
   ```bash
   modal run pixel_inkling/modal_app.py::caption_with_baseten --max-items 2000
   ```

4. **Run Stage-1 Halo SFT on Modal `1× B200`:**
   ```bash
   modal run pixel_inkling/modal_app.py::train_sft --hub-model-id thomasjvu/pixel-inkling-2-mini-sft
   ```

5. **Run 3-seed Baseline vs. SFT evaluation on Modal `1× B200`:**
   ```bash
   modal run pixel_inkling/modal_app.py::evaluate --run-name base
   modal run pixel_inkling/modal_app.py::evaluate --adapter /mnt/halo/checkpoints/inkling2-mini-pixel-sft --run-name sft
   ```

6. **Run Stage-2 Halo Offline GRPO (DAPO) on Modal `1× B200`:**
   ```bash
   modal run pixel_inkling/modal_app.py::sample_offline_grpo --num-prompts 400 --group-size 6
   modal run pixel_inkling/modal_app.py::train_offline_grpo
   modal run pixel_inkling/modal_app.py::evaluate --adapter /mnt/halo/checkpoints/inkling2-mini-pixel-offline-grpo --run-name sft-rl
   ```

7. **Deploy final model on Baseten Truss for the Lovable Studio:**
   ```bash
   uv tool install truss && truss login
   truss push pixel_inkling/baseten_truss --publish
   ```
