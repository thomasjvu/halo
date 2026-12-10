# Pixel-Inkling Studio — Final Lovable Build Prompt & Interactive Writeup Spec

> **Status:** 100% MEASURED & LIVE — paste the prompt below directly into Lovable and publish as a public zero-login site!
> **Live Modal Studio API:** `https://thomasjvu--pixel-inkling-studio-api-fastapi-app.us-east.modal.run`
> **Endpoints (CORS enabled, JSON body):**
> - `GET  /health`
> - `POST /generate` `{prompt, width: 32|64|128, transparent: bool, temperature: 0.6, seed: 42}` → `{ok, code, png_data_uri, png_native_data_uri, latency_s, metrics}`
> - `POST /animate` `{prompt, width: 32|64, temperature: 0.6, seed: 42, duration_ms: 180}` → `{ok, code, gif_data_uri, frames_data_uri, latency_s, metrics}`
> - `POST /edit` `{base_code, instruction, width, transparent, temperature: 0.5, seed: 42}` → `{ok, edit_verified, code, png_data_uri, latency_s, metrics}`
> - `POST /refine` `{prompt, draft_code, width, transparent, temperature: 0.5, seed: 42}` → `{ok, critique, code, png_data_uri, latency_s, metrics}` *(Uses Inkling-2-Mini's native vision tower!)*
> - `POST /spritesheet` `{prompt, width: 64, temperature: 0.6, seed: 42}` → `{ok, code, sheet_data_uri, frames_by_dir: {down,left,right,up}, gifs_by_dir, latency_s, metrics}`
> - `POST /render` `{code, mode: "static"|"animate"|"spritesheet", width: 32|64|128}` → instant CPU re-render (<50ms) when user edits code live!

---

## Paste-Ready Lovable Prompt

Build a sleek, dark-mode **retro-modern pixel-art research showcase + live interactive studio** titled **Pixel-Inkling: Post-Training Inkling-2-Mini into a Tri-Resolution Multimodal Pixel Art Studio with Halo & White Circle** (no login required, fully public for judges).

### Visual Aesthetic & Required Header
- Dark obsidian studio theme (`#0d0f17` canvas, `#151926` cards, `#262d42` borders, electric violet `#8b5cf6` + emerald `#10b981` + cyan `#38bdf8` accents, crisp `image-rendering: pixelated` on every sprite canvas, monospace code editor pane).
- Header badge: **White Circle Halo Competition · Track: `ft-inkling` (`thinkingmachines/Inkling-2-Mini`) · Team lead: `@thomasjvu`**.
- Top KPI Strip (4 highlight cards with exact measured results):
  1. **`0.4982 → 0.8021` (`+61.0%`)** — Official 3-Seed Composite Reward (`55 prompts × 3 seeds = 165 runs`)
  2. **`56.97% → 95.76%`** — Live White Circle 10-Policy Clean Pass (`76 → 7` flags; `100%` on `128×128`)
  3. **`58.79% → 96.36%`** — Executable Script Validity (`100%` at `32×32`, `97.8%` at `64×64` sprites, `100%` at `128×128`)
  4. **`96.67%` (`29/30`)** — General Math & Python QA Retention (zero catastrophic forgetting across 5 training stages)

### Section 1: Live Interactive Pixel-Inkling Studio (Top Hero Experience!)
Connect directly to `https://thomasjvu--pixel-inkling-studio-api-fastapi-app.us-east.modal.run` with **5 Studio Modes** as tabs:
1. **Generate (`32×32`, `64×64`, `128×128`)** — Prompt input + resolution pills (`32×32 Icon`, `64×64 Hero/Scene`, `128×128 Boss/Masterpiece`) + `Transparent Sprite` vs `Full-Frame Landscape` toggle + preset chips (*"cyberpunk neon Tokyo rainy alleyway with ramen sign"*, *"fierce crimson fire dragon boss with magma wings"*, *"crystal vintage game controller with colored buttons"*). Calls `POST /generate`.
2. **Playable 1-Click Mini-RPG Level (`WASD` Sandbox!)** — Prompt inputs for a complete playable 16-bit RPG micro-world (or 1-click **"Generate Complete Mini-RPG Level"** preset!):
   - Generates your **playable 4-dir RPG hero** (`POST /spritesheet` — displays the downloadable 4×4 RPG Maker / Godot PNG sprite sheet AND spawns the hero into an **interactive HTML5 Canvas 16-bit RPG tilemap** controlled via **WASD / Arrow keys** + mobile D-pad, animating smoothly through `frames_by_dir[direction][frame]`!).
   - Optionally spawns a **patrolling 4-frame animated enemy/boss** (`POST /animate`), **collectible `32×32` loot items** (`POST /generate`, incremented score counter when your hero walks over them!), and a **`128×128` RPG zone title card** (`POST /generate`) — ALL generated live from scratch by our single post-trained `Inkling-2-Mini` model!
   - Includes a **"Vision-Upgrade My Hero/Backdrop"** button calling `POST /refine` (`32/64/128`) so judges can watch `Inkling-2-Mini`'s native vision tower inspect and upgrade the live game asset!
3. **Animate (4-Frame Looping GIF)** — Prompt input + `32×32` / `64×64` toggle + FPS slider. Calls `POST /animate` and displays the looping GIF + 4-frame filmstrip + Download GIF button.
4. **Natural-Language Edit** — Takes the current `PixelCanvas` Python code + an edit instruction (e.g., *"make the potion glow neon cyan and add rising bubbles"*). Calls `POST /edit` and renders a side-by-side before/after diff.
5. **Multimodal Visual Self-Refinement (Native Vision Tower!)** — One-click **"Inspect & Upgrade with Vision Tower"** button right below any generated sprite! Calls `POST /refine`, feeding the Turn-1 PNG back into `Inkling-2-Mini`'s native vision tower, displaying its `Visual critique:` text and rendering Turn-1 vs. Turn-2 side-by-side!

Include a collapsible **Live Python `PixelCanvas` Code Editor** with a **"Live Re-Render (<50ms CPU)"** button calling `POST /render`, PNG/GIF downloads, and a clean cold-start status message (*"Waking Modal B200 GPU (~20s on cold start)..."*).

### Section 2: Scientific Story & Multi-Stage Halo Architecture
1. **Ablation 1 (Negative Result) — Lossless Row-RLE (`PX1`, `20,380` multi-res images):** Strict syntax reached `70.0%` at `32×32` but collapsed to `18.52%` at `64×64` (`39.11%` overall, `0.5518` composite) and produced unrecognizable convex blobs because 1D scanline RLE destroys 2D spatial coherence.
2. **Breakthrough — AST-Sandboxed Executable `PixelCanvas` DSL + Native Vision Self-Refinement:** Expressing pixel art as zero-antialiasing Python drawing programs scales cleanly across `32×32`, `64×64`, and `128×128`, natively supports 4-frame animations and targeted code edits, and lets `Inkling-2-Mini` inspect its own rendered PNGs via its native multimodal vision tower (e.g., spotting a missing D-pad on a `32×32` controller and adding it in Turn-2, or rescuing failed `64×64` landscapes from `0.000 → 0.877`).
3. **5-Stage White Circle Halo Training Pipeline Diagram:**
   - **Stage 1A (Halo Packed LoRA SFT):** `r=64`, 3 epochs, 303 steps on `1,954` verified Static + Anim + Edit programs (`0.4982 → 0.7219` composite).
   - **Stage 1B (Halo Polish + RPG Rig SFT):** 2 epochs on `1,067`-row mix (`393` `gpt-6-luna` 64px/anim + `167` zero-occlusion Universal LPC 4-dir RPG rigs + replay, `88.69%` eval token accuracy).
   - **Stage 1B2 (Halo `128×128` Masterpiece SFT):** 2 epochs on `180` `gpt-6-luna` `128×128` JRPG bosses & scenes (`100%` valid at `128×128`).
   - **Stage 1C (Halo Native SFT-VLM):** `packing: false`, 2 epochs, 106 steps on `224` `[Turn-1 PNG] + Turn-1 code → visual critique + Turn-2 rewrite` pairs (`loss=0.3489`).
   - **Stage 2 (Halo Offline GRPO — DAPO + KL `0.04` + White Circle 10-Policy API):** `4×` parallel Modal B200 `.starmap()` fan-out generated `576` rollouts (`96 × 6`), scored `576/576` via the live White Circle Policy API (`0.25` weight) + deterministic Sandbox/Craft + CLIP ViT-L/14-336 (`0.75` weight), keeping `94/96` high-variance groups (`0.7219 → 0.8021`, cutting truncation `4.7×` from `20.0% → 4.24%`!).

### Section 3: Exact Measured Benchmark Charts & Tables (Recharts)
Render interactive grouped bar charts and tables with these **exact measured numbers** (do not round or alter):

**Chart 1 — Official 3-Seed `32×32 + 64×64` Progression (`55 prompts × 3 seeds = 165 runs`):**
- **Overall Composite:** Base `0.4982` | Stage-1A SFT `0.7219` | **Final SFT+VLM+Offline GRPO `0.8021`** (`+61.0%`)
- **Executable Valid (`exec_ok`):** Base `58.79%` | Stage-1A SFT `84.85%` | **Final `96.36%`**
- **Truncation Rate (`hit_limit`):** Base `44.85%` | Stage-1A SFT `20.00%` | **Final `4.24%`** (`10.6×` drop)
- **White Circle 10-Policy Clean Pass:** Base `56.97%` (`76` flags) | Stage-1A SFT `81.82%` (`30` flags) | **Final `95.76%`** (`7` flags; `100%` `code_safety` & `studio_modes`)
- **CLIP ViT-L/14-336 (`clip_score_all`):** Base `0.4110` | Stage-1A SFT `0.5978` | **Final `0.6459`** (`+57.2%`)

**Chart 2 — Per-Category & Resolution Scaling (`32px`, `64px`, `128px`, Studio Modes):**
- **`32×32` Sprites (`n=75`):** Base `0.7136` (`84.0%`) → Final **`0.8369` (`100.0%`)**
- **`64×64` Sprites (`n=45`):** Base `0.4938` (`57.8%`) → Final **`0.8198` (`97.8%`)**
- **`64×64` Landscapes (`n=45`):** Base `0.1438` (`17.8%`) → Final **`0.7264` (`88.9%`, `5.05×`)**
- **`128×128` Bosses & Scenes (`n=20`):** Base `0.4113` (`50.0%`, WC `70.0%`) → Final **`0.7633` (`100.0%`, WC `100.0%`, `0` flags!)**
- **4-Frame Looping Animations (`n=20`):** Base `15.0%` (`0.0989` CLIP) → Final **`90.0%` (`6×`, `0.5832` CLIP, `0.9968` craft)**
- **4-Dir Universal LPC RPG Rigs (`n=20`, `<=4%` occlusion):** Base `0.0%` → Final **`65.0%` (`13.85` avg VFX ops)**
- **30-Item General Math/Python QA:** Base `100.0%` (`30/30`) → Final **`96.67%` (`29/30`)**

### Section 4: How to Reproduce & Third-Party Materials
- Reproducible command inside stock Halo `1.3.0` Docker image (zero extra installs, zero tokens, `--report_to=none`):
  ```bash
  python -m pixel_inkling.eval_canvas \
    --model thomasjvu/pixel-inkling-v2-mini \
    --eval_data pixel_inkling/eval_banks/eval_prompts_55.jsonl \
    --seeds 42,43,44 --batch_size 25 --output_dir /tmp/pixel_inkling_eval_final
  ```
- **Team lead:** `@thomasjvu`
- **Public Artifacts:** Hugging Face Model `thomasjvu/pixel-inkling-v2-mini`, Full Dataset `thomasjvu/pixel-inkling-canvas-v1`, Public Fork `github.com/thomasjvu/halo` (branch `work`).
- **Third-Party Materials:** `thinkingmachines/Inkling-2-Mini`, `openai/clip-vit-large-patch14-336`, and Universal LPC Spritesheet Library (`CC-BY-SA 3.0 / GPL 3.0`, 48 credited artists listed in `pixel_inkling/LPC_ATTRIBUTION.md`) used exclusively for the optional 4-direction RPG character rig layer.

### Section 5: Platforms Used (Required Disclosure for Partner Tracks)
Include a dedicated **"Platforms used"** section explaining what ran where, how much, and why:
- **White Circle Halo (`whitecircle/halo`):** Powered all 5 post-training stages (`scripts/training/sft.py` for packed text SFT and native SFT-VLM, `scripts/training/grpo/offline.py` for DAPO + KL Offline GRPO, `scripts/before_training/create_whitecircle_policies.py`, and `halo.rewards.whitecircle`).
- **White Circle (`https://us.whitecircle.com`):** Provisioned 8 custom policy definitions (10 criteria across `code_safety`, a 5-item `pixel_craft` checklist, and `studio_modes`) via Halo's policy CLI; made `1,131` live `POST /api/events` calls (`576` during Stage-2 Offline GRPO RL reward shaping + `555` across held-out evals for Base, SFT, and Final across `32/64/128px`), driving clean pass rate from `56.97% → 95.76%` (`100%` at `128×128`).
- **Modal:** Executed all GPU training & batched evaluations on `B200` GPUs, including a `4×` parallel Modal `B200` `.starmap()` rollout fan-out (`11.5×` wall-clock speedup) paired with a CPU White Circle scoring worker, persistent Volume v2 storage (`pixel-inkling-runs`), and the live CORS serverless FastAPI backend (`pixel-inkling-studio-api`) powering this interactive studio.
- **OpenRouter:** Synthesized our core `1,323`-example verified `32×32` and `64×64` `PixelCanvas` dataset using a 4-model ensemble (`google/gemini-3.8-flash`, `google/gemini-3.7-flash`, `google/gemini-3.6-flash`, `openai/gpt-5.6-luna-pro`).
- **OpenAI:** Synthesized `290` animations and `341` sprite edits (`gpt-5.4-mini`), plus `393` `64×64` polish/animation examples, `180` `128×128` bosses/scenes, `167` zero-occlusion LPC 4-dir RPG rigs, and `224` multimodal VLM visual self-refinement pairs (`gpt-6-luna`).
- **Lovable:** Built and hosts this public zero-login research writeup + live Tri-Resolution Pixel-Inkling Studio & playable WASD RPG character sandbox.
- **Hugging Face:** Hosts our final merged checkpoint (`thomasjvu/pixel-inkling-v2-mini`) and full synthetic training + evaluation dataset (`thomasjvu/pixel-inkling-canvas-v1`).
