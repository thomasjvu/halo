# Pixel-Inkling Studio — Lovable Build Prompt & Interactive Writeup Spec

> **Status:** Ready to build on Lovable once final Stage-2 Halo Offline GRPO numbers fill the marked placeholders below.
> **Live Modal Backend:** `https://thomasjvu--pixel-inkling-studio-api-fastapi-app.us-east.modal.run`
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

### Visual Aesthetic
- Dark obsidian studio theme (`#0d0f17` canvas, `#151926` cards, `#262d42` borders, electric violet `#8b5cf6` + emerald `#10b981` accents, crisp `image-rendering: pixelated` on every sprite canvas, monospace code pane).
- Header badge: **Halo Competition Submission · Track: `ft-inkling` (`thinkingmachines/Inkling-2-Mini`) · Team lead: `@thomasjvu`**.

### Section 1: Live Interactive Pixel-Inkling Studio (Top Hero Experience!)
Connect directly to `https://thomasjvu--pixel-inkling-studio-api-fastapi-app.us-east.modal.run` with **5 Studio Modes** as tabs:
1. **Generate (`32×32`, `64×64`, `128×128`)** — Prompt input + resolution pills (`32×32 Icon`, `64×64 Hero/Scene`, `128×128 Boss/Masterpiece`) + `Transparent Sprite` vs `Full-Frame Landscape` toggle + quick preset chips (e.g., *"cyberpunk neon Tokyo rainy alleyway with ramen sign"*, *"fierce crimson fire dragon on mossy stone"*, *"glowing emerald crystal potion"*). Calls `POST /generate`.
2. **Playable 4-Dir RPG Hero (`WASD` Sandbox!)** — Prompt input for an RPG/anime hero (e.g., *"sakura-pink twin-tail anime star witch with lavender celestial hat, glowing crystal staff, and orbiting starlight sparkles"*). Calls `POST /spritesheet`.
   - Displays the generated **4×4 RPG Maker / Godot PNG sprite sheet** (with Download PNG button) AND an **interactive HTML5 Canvas RPG grass/cobblestone tilemap** where the user immediately **walks their AI-generated character around using WASD / Arrow keys** (animating smoothly through `frames_by_dir[direction][frame]`!), with on-screen mobile D-pad buttons too!
3. **Animate (4-Frame Looping GIF)** — Prompt input + `32×32` / `64×64` toggle + FPS slider. Calls `POST /animate` and shows the looping GIF + 4-frame filmstrip + Download GIF button.
4. **Natural-Language Edit** — Takes the current `PixelCanvas` Python code + an edit instruction (e.g., *"make the potion glow neon cyan and add rising bubbles"*). Calls `POST /edit` and displays a before/after side-by-side comparison.
5. **Multimodal Visual Self-Refinement (Vision Tower!)** — One-click **"Inspect & Upgrade with Vision Tower"** button right below any generated sprite! Calls `POST /refine`, sending the Turn-1 PNG back into `Inkling-2-Mini`'s native multimodal vision tower, displaying its `Visual critique:` text and rendering the upgraded Turn-2 sprite side-by-side with Turn-1!

Include a collapsible **Live Python `PixelCanvas` Code Editor** alongside the canvas with a **"Live Re-Render (CPU <50ms)"** button calling `POST /render`, plus PNG/GIF download buttons and a subtle cold-start spinner message (*"Waking Modal B200 GPU (~20s on cold start)..."*).

### Section 2: The Scientific Story — Why Row-RLE Fails & Why Executable `PixelCanvas` + Vision Self-Refinement Wins
1. **Ablation 1 (Negative Result): Lossless Row-RLE (`PX1`, 20,380 multi-res training images)** — Show why variable-length Row-RLE reaches `70.0%` strict syntax validity at `32×32` yet renders unrecognizable convex blobs (`1D` RLE breaks vertical `2D` relative-position attention in transformers).
2. **Breakthrough: Executable `PixelCanvas` DSL + Multi-Stage Halo Post-Training** — Show how framing pixel art as deterministic zero-antialiasing Python drawing code makes generation resolution-independent (`32×32`, `64×64`, and `128×128`), naturally unlocks 4-frame animations and natural-language code edits, and lets `Inkling-2-Mini` inspect its own rendered PNGs through its native vision tower.
3. **Architecture Pipeline Diagram:**
   - Stage 1A: Halo Packed LoRA SFT (`r=64`, 3 epochs, `1,954` Static + Anim + Edit examples)
   - Stage 1B: Halo Polish SFT (`gpt-6-luna` 64×64 sprites/landscapes/animations + Universal LPC 4-dir RPG rig + non-occluding VFX)
   - Stage 1B2: Halo Tri-Resolution `128×128` Masterpiece SFT (`180` `gpt-6-luna` bosses & scenes)
   - Stage 1C: Halo Native SFT-VLM (`224` multimodal `[Turn-1 PNG] → visual critique + Turn-2 rewrite` pairs)
   - Stage 2: Halo Offline GRPO (`DAPO`) optimizing **Sandbox Execution + Pixel-Art Craft + CLIP ViT-L/14-336 + White Circle 10-Policy API (`POST /api/events`)**

### Section 3: Reproducible Benchmark Results (Charts + Tables)
Include clean interactive bar charts (Recharts) comparing **Base `Inkling-2-Mini`** vs **Row-RLE Ablation** vs **Stage-1A Halo SFT** vs **Final Pixel-Inkling (SFT + VLM + Halo Offline GRPO)** across:
- `32×32`, `64×64` Sprites, `64×64` Landscapes (`55` frozen disjoint prompts × 3 seeds = `165` runs)
- `128×128` Bosses & Scenes (`20` frozen prompts)
- **White Circle 10-Policy Compliance (`clean_pass_rate` & violation drop across `code_safety`, 5-item `pixel_craft` checklist, and `studio_modes`)**
- **Multimodal Visual Self-Refinement (`Turn-1 → Turn-2` lift)**
- **30-Item General Math & Python QA Non-Regression (`Base 100%` vs `Final`)**
*(Exact final numbers inserted from measured evaluation JSONs before publishing.)*

### Section 4: How to Reproduce & Third-Party Attribution
- Exact single-command reproduction inside the stock `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` image (zero extra packages, zero tokens, `--report_to=none`).
- **Team lead:** `@thomasjvu`
- **Third-Party Materials:** `thinkingmachines/Inkling-2-Mini`, `openai/clip-vit-large-patch14-336`, and the open-license Universal LPC Spritesheet Library (48 credited artists documented in `pixel_inkling/LPC_ATTRIBUTION.md`) used strictly for the optional 4-direction RPG character rig layer.

### Section 5: Platforms Used (Required for Partner Tracks!)
Clearly detail what ran on each partner platform, how much, and why:
- **Halo (`whitecircle/halo`):** All 4 post-training stages (`scripts/training/sft.py` packed text + native SFT-VLM, `scripts/training/grpo/offline.py` DAPO, `scripts/before_training/create_whitecircle_policies.py`, and `halo.rewards.scorers.whitecircle`).
- **White Circle (`https://us.whitecircle.com`):** Created 10 custom pixel-art policies across 3 groups (`code_safety`, 5-item `pixel_craft` checklist, `studio_modes`) via Halo's CLI and scored every Stage-2 Offline GRPO rollout (`POST /api/events`) plus all held-out evaluation suites (`Base` vs `SFT` vs `SFT + Offline GRPO`).
- **Modal:** Orchestrated end-to-end B200 GPU training, batched 3-seed evaluations, CPU dataset synthesis, persistent Volume v2 storage (`pixel-inkling-runs`), and the live CORS serverless FastAPI studio backend powering this app.
- **OpenRouter:** Synthesized our core `1,323`-example verified `32×32` and `64×64` `PixelCanvas` dataset using a 4-model frontier ensemble (`google/gemini-3.8-flash`, `google/gemini-3.7-flash`, `google/gemini-3.6-flash`, `openai/gpt-5.6-luna-pro`) with per-model RPM pacing.
- **OpenAI:** Synthesized 4-frame animations, natural-language sprite edits, `224` multimodal vision self-refinement pairs (`gpt-5.4-mini`), plus our `gpt-6-luna` 64×64 polish pack (`393` examples), `128×128` masterpiece pack (`180` examples), and zero-occlusion LPC 4-dir RPG rig scripts (`167` examples).
- **Lovable:** Built and hosts this public zero-login research writeup + live interactive Tri-Resolution Pixel-Inkling Studio & playable WASD RPG sandbox.
- **Hugging Face:** Hosts our public final checkpoint, LoRA adapters, and full synthetic training + held-out evaluation datasets.
