"""90-second proof-of-concept: test Base Inkling-2-Mini generating executable PixelCanvas 32x32 & 64x64 pixel art.

Run on Modal:
    modal run pixel_inkling/modal_canvas_poc.py
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

APP_NAME = "pixel-inkling-canvas-poc"
VOLUME_NAME = "pixel-inkling-runs"
HALO_IMAGE_TAG = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)

gpu_image = (
    modal.Image.from_registry(HALO_IMAGE_TAG)
    .entrypoint([])
    .env({"PYTHONPATH": "/workspace", "HF_HOME": "/mnt/halo/hf", "TMPDIR": "/mnt/halo/tmp"})
    .add_local_dir("pixel_inkling", remote_path="/workspace/pixel_inkling")
)

CANVAS_SYSTEM_PROMPT = """You are Pixel-Inkling, a master pixel artist who writes clean, expressive Python drawing scripts using the provided `PixelCanvas` object `c` (already initialized at size W x H).

Available methods on `c`:
- `c.set_palette({"dark": "#181425", "main": "#...", ...})`
- `c.fill_bg(color)` / `c.gradient_v(y0, y1, [c1, c2, ...], dither=True)` (for landscapes/scenes)
- `c.rect(x, y, w, h, color, outline=None)`
- `c.dither_rect(x, y, w, h, color1, color2)`
- `c.ellipse(x, y, w, h, color, outline=None)` / `c.circle(cx, cy, r, color, outline=None)`
- `c.poly([(x1, y1), (x2, y2), ...], color, outline=None)`
- `c.line(x0, y0, x1, y1, color, width=1)`
- `c.pixel(x, y, color)` / `c.pixels([(x, y), ...], color)`
- `c.mirror_x()` (mirrors left half to right half for symmetrical sprites — call BEFORE asymmetrical highlights)
- `c.auto_outline("#181425")` (adds crisp 1px dark outline around opaque sprite — call at the end for transparent sprites)

Craft rules:
- Use 8-18 cohesive hex colors with dark shadows, midtones, and bright specular highlights.
- Build from back-to-front layers: main silhouette -> secondary structures -> fine details (eyes, rivets, leaves, windows, reflections) -> shading & highlights -> `c.auto_outline()` (for sprites).
- Use almost the full canvas cleanly centered with a small margin.
- Do NOT write imports or function definitions. Output ONLY a single ```python ... ``` code block."""

POC_PROMPTS = [
    (32, True, "a glowing red ruby health potion in a glass flask with a brown cork stopper"),
    (32, True, "a golden medieval sword with a blue gem in the crossguard"),
    (32, True, "a cute orange tabby cat sitting with big green eyes and a curled tail"),
    (32, True, "a wooden pirate treasure chest overflowing with gold coins"),
    (64, True, "a medieval knight in silver armor with a red plumed helmet, shield, and sword"),
    (64, True, "a cute green dragon with wings, horns, and a small orange flame"),
    (64, False, "a sunset over snowy mountains with pine trees and a cabin with glowing windows"),
    (64, False, "a cyberpunk city skyline at night with neon pink and cyan skyscrapers and a crescent moon"),
]


@app.function(
    image=gpu_image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=1800,
)
def run_poc() -> dict:
    import torch
    from pixel_inkling.canvas import execute_canvas_script
    from pixel_inkling.codec import render_rgba, save_comparison_sheet
    from pixel_inkling.eval_pixel_inkling import CLIPScorer, load_inkling_model

    model, tokenizer = load_inkling_model("thinkingmachines/Inkling-2-Mini")
    scorer = CLIPScorer(device="cuda")

    tokenizer.padding_side = "left"
    prompts = []
    for w, transparent, desc in POC_PROMPTS:
        kind = "transparent pixel art sprite" if transparent else "full-frame 16-bit pixel art landscape scene"
        user = f"Write a PixelCanvas script (W={w}, H={w}) to draw a crisp {w}x{w} {kind} of: {desc}"
        prompts.append(
            tokenizer.apply_chat_template(
                [{"role": "system", "content": CANVAS_SYSTEM_PROMPT}, {"role": "user", "content": user}],
                tokenize=False,
                add_generation_prompt=True,
                reasoning_effort="low",
            )
        )

    inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
    prompt_len = int(inputs["input_ids"].shape[1])

    torch.manual_seed(42)
    with torch.inference_mode():
        out_ids = model.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_new_tokens=2048,
            do_sample=True,
            temperature=0.6,
            top_p=0.95,
            pad_token_id=tokenizer.pad_token_id,
        )

    out_dir = Path("/mnt/halo/evals/canvas_poc")
    out_dir.mkdir(parents=True, exist_ok=True)
    imgs_32, imgs_64 = [], []
    report = []

    for i, (w, transparent, desc) in enumerate(POC_PROMPTS):
        raw_with_special = tokenizer.decode(out_ids[i, prompt_len:], skip_special_tokens=False)
        # Extract the final content_text channel after any thinking block.
        if "<|content_text|>" in raw_with_special:
            text = raw_with_special.rsplit("<|content_text|>", 1)[1].split("<|end_message|>", 1)[0].strip()
        else:
            text = tokenizer.decode(out_ids[i, prompt_len:], skip_special_tokens=True)
        res = execute_canvas_script(text, width=w, height=w)
        clip = None
        if res.ok and res.image is not None:
            rgb = render_rgba(__import__("numpy").asarray(res.image), scale=256 // w, background=(128, 128, 128))
            clip = round(scorer.score(rgb, desc), 4)
            res.image.resize((256, 256), resample=0).save(out_dir / f"{i:02d}_{w}x{w}.png")
            (imgs_32 if w == 32 else imgs_64).append(res.image)
        entry = {"idx": i, "size": w, "prompt": desc, "ok": res.ok, "ops": res.op_count, "clip": clip, "error": res.error}
        report.append(entry)
        print(entry, flush=True)

    if imgs_32:
        save_comparison_sheet(imgs_32, out_dir / "poc_32x32.png", scale=4)
    if imgs_64:
        save_comparison_sheet(imgs_64, out_dir / "poc_64x64.png", scale=2)
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    volume.commit()
    return {"report": report}
