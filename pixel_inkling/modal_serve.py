"""Modal serverless FastAPI endpoint serving Pixel-Inkling Studio (PixelCanvas 4-skill engine).

Deploy:
    modal deploy pixel_inkling/modal_serve.py

Endpoints:
    GET  /health      -> Model metadata & supported modes
    POST /generate    -> 32x32 or 64x64 transparent sprite or full-frame 16-bit scene
    POST /animate     -> 4-frame looping pixel-art GIF + individual PNG frames
    POST /edit        -> Natural-language edit of an existing PixelCanvas script
    POST /spritesheet -> 4-direction (down/left/right/up) x 4-frame RPG/anime walk sheet
    POST /render      -> Instant CPU sandbox re-render when user edits Python code in the browser
"""

from __future__ import annotations

import base64
import io
import os
import time
from typing import Any

import modal
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from PIL import Image

APP_NAME = "pixel-inkling-studio-api"
VOLUME_NAME = "pixel-inkling-runs"
HALO_IMAGE_TAG = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)

cpu_web_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("fastapi[standard]", "pillow", "numpy")
    .env({"PYTHONPATH": "/workspace"})
    .add_local_dir("pixel_inkling", remote_path="/workspace/pixel_inkling")
)

serve_image = (
    modal.Image.from_registry(HALO_IMAGE_TAG)
    .entrypoint([])
    .pip_install("fastapi[standard]")
    .env(
        {
            "PYTHONPATH": "/workspace",
            "HF_HOME": "/mnt/halo/hf",
            "TMPDIR": "/mnt/halo/tmp",
            "PIXEL_INKLING_BASE_MODEL": "/mnt/halo/checkpoints/pixel-inkling-v2-final",
            "PIXEL_INKLING_FALLBACK_MODEL": "/mnt/halo/checkpoints/inkling2-mini-studio-vlm-merged",
            "PIXEL_INKLING_ADAPTER_PATH": "",
        }
    )
    .add_local_dir("pixel_inkling", remote_path="/workspace/pixel_inkling")
)


def _img_to_data_uri(img: Image.Image, scale: int = 1) -> str:
    from PIL import Image as PILImage

    if scale > 1:
        img = img.resize((img.width * scale, img.height * scale), resample=PILImage.Resampling.NEAREST)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _frames_to_gif_uri(frames: list[Image.Image], scale: int = 6, duration_ms: int = 180) -> str:
    from PIL import Image as PILImage

    upscaled = [
        f.resize((f.width * scale, f.height * scale), resample=PILImage.Resampling.NEAREST).convert("RGBA")
        for f in frames
    ]
    buf = io.BytesIO()
    upscaled[0].save(
        buf,
        format="GIF",
        save_all=True,
        append_images=upscaled[1:],
        duration=duration_ms,
        loop=0,
        disposal=2,
    )
    return "data:image/gif;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


@app.cls(
    image=serve_image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    scaledown_window=180,
    timeout=600,
)
class PixelInklingService:
    @modal.enter()
    def load_model(self) -> None:
        from pathlib import Path
        from transformers import AutoProcessor
        from pixel_inkling.eval_pixel_inkling import load_inkling_model

        base_default = os.environ.get("PIXEL_INKLING_BASE_MODEL", "thinkingmachines/Inkling-2-Mini")
        fallback_default = os.environ.get("PIXEL_INKLING_FALLBACK_MODEL", "/mnt/halo/checkpoints/inkling2-mini-studio-vlm-merged")
        adapter_default = os.environ.get("PIXEL_INKLING_ADAPTER_PATH", "").strip()

        # Graceful fallback chain: pixel-inkling-v2-final (SFT+VLM+GRPO) -> studio-vlm-merged -> base
        if base_default.startswith("/") and not Path(base_default).exists():
            if Path(fallback_default).exists():
                base_default = fallback_default
            else:
                base_default = "thinkingmachines/Inkling-2-Mini"
        if adapter_default and not Path(adapter_default).exists():
            adapter_default = ""

        self.base_model = base_default
        self.adapter_path = adapter_default
        self.model, self.tokenizer = load_inkling_model(
            self.base_model,
            adapter_path=self.adapter_path or None,
        )
        self.processor = AutoProcessor.from_pretrained("thinkingmachines/Inkling-2-Mini", trust_remote_code=True)

    def _run_chat(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        max_new_tokens: int = 2048,
        temperature: float = 0.6,
        seed: int = 42,
    ) -> tuple[str, float]:
        from pixel_inkling.canvas_grpo_sampler import _generate_messages_batch

        t0 = time.perf_counter()
        msgs = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        gen_text = _generate_messages_batch(
            model=self.model,
            tokenizer=self.tokenizer,
            prompt_msgs_list=[msgs],
            seed=seed,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            reasoning_effort="low",
        )[0]
        return gen_text, round(time.perf_counter() - t0, 2)

    @modal.method()
    def generate_sprite(
        self,
        prompt: str,
        width: int = 32,
        transparent: bool = True,
        temperature: float = 0.6,
        seed: int = 42,
    ) -> dict[str, Any]:
        from pixel_inkling.canvas import extract_python_code
        from pixel_inkling.canvas_prompts import CANVAS_SYSTEM_PROMPT, build_canvas_user_prompt
        from pixel_inkling.canvas_verifier import verify_canvas_script

        size = 128 if width >= 96 else (64 if width >= 48 else 32)
        gen_text, latency_s = self._run_chat(
            CANVAS_SYSTEM_PROMPT,
            build_canvas_user_prompt(prompt, size, size, transparent),
            max_new_tokens=3072 if size >= 128 else 2048,
            temperature=temperature,
            seed=seed,
        )
        code = extract_python_code(gen_text)
        exec_res, metrics = verify_canvas_script(code, width=size, height=size, transparent=transparent)
        scale = max(2, 256 // size)
        return {
            "ok": exec_res.ok,
            "error": exec_res.error,
            "prompt": prompt,
            "width": size,
            "height": size,
            "transparent": transparent,
            "code": code,
            "png_data_uri": _img_to_data_uri(exec_res.image, scale=scale) if exec_res.image else None,
            "png_native_data_uri": _img_to_data_uri(exec_res.image, scale=1) if exec_res.image else None,
            "latency_s": latency_s,
            "metrics": {
                "craft_score": round(metrics.craft_score, 4),
                "used_colors": metrics.used_colors,
                "foreground_ratio": round(metrics.foreground_ratio, 4),
                "op_count": metrics.op_count,
            },
        }

    @modal.method()
    def animate_sprite(
        self,
        prompt: str,
        width: int = 32,
        temperature: float = 0.6,
        seed: int = 42,
        duration_ms: int = 180,
    ) -> dict[str, Any]:
        from pixel_inkling.anim_and_edit import ANIM_SYSTEM_PROMPT, build_anim_user_prompt, execute_anim_script
        from pixel_inkling.canvas import extract_python_code

        size = 64 if width >= 48 else 32
        gen_text, latency_s = self._run_chat(
            ANIM_SYSTEM_PROMPT,
            build_anim_user_prompt(prompt, size, size, True),
            max_new_tokens=2048,
            temperature=temperature,
            seed=seed,
        )
        code = extract_python_code(gen_text)
        ares = execute_anim_script(code, width=size, height=size, transparent=True)
        scale = 256 // size
        return {
            "ok": ares.ok,
            "error": ares.error,
            "prompt": prompt,
            "width": size,
            "height": size,
            "code": code,
            "gif_data_uri": _frames_to_gif_uri(ares.frames, scale=scale, duration_ms=duration_ms)
            if ares.frames
            else None,
            "frames_data_uri": [_img_to_data_uri(f, scale=scale) for f in ares.frames],
            "latency_s": latency_s,
            "metrics": {
                "craft_score": round(ares.avg_craft, 4),
                "motion_ratio": round(ares.avg_motion, 4),
            },
        }

    @modal.method()
    def edit_sprite(
        self,
        base_code: str,
        instruction: str,
        width: int = 32,
        transparent: bool = True,
        temperature: float = 0.5,
        seed: int = 42,
    ) -> dict[str, Any]:
        from pixel_inkling.anim_and_edit import EDIT_SYSTEM_PROMPT, build_edit_user_prompt, verify_edit_pair
        from pixel_inkling.canvas import extract_python_code
        from pixel_inkling.canvas_verifier import verify_canvas_script

        size = 64 if width >= 48 else 32
        gen_text, latency_s = self._run_chat(
            EDIT_SYSTEM_PROMPT,
            build_edit_user_prompt(base_code, instruction, size, size, transparent),
            max_new_tokens=2048,
            temperature=temperature,
            seed=seed,
        )
        code = extract_python_code(gen_text)
        ok_pair, craft, diff_ratio, pair_err = verify_edit_pair(
            base_code, code, width=size, height=size, transparent=transparent
        )
        exec_res, _ = verify_canvas_script(code, width=size, height=size, transparent=transparent)
        scale = 256 // size
        return {
            "ok": exec_res.ok,
            "edit_verified": ok_pair,
            "error": exec_res.error or pair_err,
            "instruction": instruction,
            "width": size,
            "height": size,
            "code": code,
            "png_data_uri": _img_to_data_uri(exec_res.image, scale=scale) if exec_res.image else None,
            "latency_s": latency_s,
            "metrics": {
                "craft_score": round(craft, 4),
                "diff_ratio": round(diff_ratio, 4),
            },
        }

    @modal.method()
    def generate_spritesheet(
        self,
        prompt: str,
        width: int = 64,
        temperature: float = 0.6,
        seed: int = 42,
        duration_ms: int = 150,
    ) -> dict[str, Any]:
        from pixel_inkling.canvas import extract_python_code
        from pixel_inkling.lpc_rig import (
            DIRECTIONS,
            LPC_RIG_SYSTEM_PROMPT,
            build_lpc_rig_user_prompt,
            execute_lpc_rig_script,
        )
        from pixel_inkling.spritesheet_4dir import render_4x4_sheet

        gen_text, latency_s = self._run_chat(
            LPC_RIG_SYSTEM_PROMPT,
            build_lpc_rig_user_prompt(prompt),
            max_new_tokens=1800,
            temperature=temperature,
            seed=seed,
        )
        code = extract_python_code(gen_text)
        lres = execute_lpc_rig_script(code)
        scale = 4
        sheet_uri = None
        frames_by_dir_uri: dict[str, list[str]] = {}
        gifs_by_dir_uri: dict[str, str] = {}
        if lres.frames_by_dir:
            sheet_img = render_4x4_sheet(lres.frames_by_dir, scale=2)
            sheet_uri = _img_to_data_uri(sheet_img, scale=1)
            for d in DIRECTIONS:
                if d in lres.frames_by_dir and lres.frames_by_dir[d]:
                    frames_by_dir_uri[d] = [_img_to_data_uri(f, scale=scale) for f in lres.frames_by_dir[d]]
                    gifs_by_dir_uri[d] = _frames_to_gif_uri(
                        lres.frames_by_dir[d], scale=scale, duration_ms=duration_ms
                    )
        return {
            "ok": lres.ok,
            "error": lres.error,
            "prompt": prompt,
            "width": 64,
            "height": 64,
            "code": code,
            "sheet_data_uri": sheet_uri,
            "frames_by_dir": frames_by_dir_uri,
            "gifs_by_dir": gifs_by_dir_uri,
            "latency_s": latency_s,
            "metrics": {
                "vfx_ops": lres.vfx_ops,
                "walk_motion": round(lres.walk_motion, 4),
                "dir_distinctness": round(lres.dir_distinctness, 4),
            },
        }

    @modal.method()
    def refine_sprite(
        self,
        prompt: str,
        draft_code: str,
        width: int = 32,
        transparent: bool = True,
        temperature: float = 0.5,
        seed: int = 42,
    ) -> dict[str, Any]:
        import torch
        from pixel_inkling.canvas import extract_python_code
        from pixel_inkling.canvas_verifier import verify_canvas_script
        from pixel_inkling.eval_canvas import _extract_final_channel
        from pixel_inkling.visual_refine import (
            VISUAL_REFINE_SYSTEM_PROMPT,
            build_visual_refine_user_text,
            render_inspection_png,
        )

        size = 64 if width >= 48 else 32
        exec1, m1 = verify_canvas_script(draft_code, width=size, height=size, transparent=transparent)
        inspect_img = render_inspection_png(exec1.image if exec1.ok else None, size, size)
        user_text = build_visual_refine_user_text(
            prompt, size, size, transparent, draft_code, error="" if exec1.ok else m1.error
        )
        messages = [
            {"role": "system", "content": VISUAL_REFINE_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": inspect_img},
                    {"type": "text", "text": user_text},
                ],
            },
        ]
        t0 = time.perf_counter()
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        try:
            inputs = self.processor.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
                reasoning_effort="low",
            ).to(self.model.device)
        except TypeError:
            inputs = self.processor.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            ).to(self.model.device)
        prompt_len = inputs["input_ids"].shape[1]
        with torch.inference_mode():
            out = self.model.generate(
                **inputs,
                max_new_tokens=2048,
                do_sample=temperature > 0.0,
                temperature=temperature if temperature > 0.0 else None,
                top_p=0.95 if temperature > 0.0 else None,
                pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        latency_s = round(time.perf_counter() - t0, 2)
        gen_ids = out[0, prompt_len:]
        t2_text = _extract_final_channel(
            self.tokenizer.decode(gen_ids, skip_special_tokens=False),
            self.tokenizer.decode(gen_ids, skip_special_tokens=True),
        )
        critique = t2_text.split("```", 1)[0].strip() if "```" in t2_text else ""
        code = extract_python_code(t2_text)
        exec2, m2 = verify_canvas_script(code, width=size, height=size, transparent=transparent)
        scale = 256 // size
        return {
            "ok": exec2.ok,
            "error": exec2.error,
            "critique": critique,
            "code": code,
            "png_data_uri": _img_to_data_uri(exec2.image, scale=scale) if exec2.image else None,
            "latency_s": latency_s,
            "metrics": {
                "t1_craft": round(m1.craft_score, 4),
                "t2_craft": round(m2.craft_score, 4),
                "t1_ops": m1.op_count,
                "t2_ops": m2.op_count,
            },
        }


@app.function(image=cpu_web_image, volumes={"/mnt/halo": volume})
@modal.asgi_app()
def fastapi_app():
    from fastapi import FastAPI
    from fastapi.middleware.cors import CORSMiddleware
    from pydantic import BaseModel, Field

    from pixel_inkling.anim_and_edit import execute_anim_script
    from pixel_inkling.canvas import execute_canvas_script, extract_python_code
    from pixel_inkling.lpc_rig import DIRECTIONS, execute_lpc_rig_script
    from pixel_inkling.spritesheet_4dir import render_4x4_sheet

    web = FastAPI(title="Pixel-Inkling Studio API", version="2.0.0")
    web.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    class GenerateRequest(BaseModel):
        prompt: str = Field(..., min_length=2, max_length=400)
        width: int = Field(default=32)
        transparent: bool = Field(default=True)
        temperature: float = Field(default=0.6, ge=0.0, le=1.2)
        seed: int = Field(default=42)

    class AnimateRequest(BaseModel):
        prompt: str = Field(..., min_length=2, max_length=400)
        width: int = Field(default=32)
        temperature: float = Field(default=0.6, ge=0.0, le=1.2)
        seed: int = Field(default=42)
        duration_ms: int = Field(default=180, ge=60, le=800)

    class EditRequest(BaseModel):
        base_code: str = Field(..., min_length=10, max_length=20000)
        instruction: str = Field(..., min_length=2, max_length=400)
        width: int = Field(default=32)
        transparent: bool = Field(default=True)
        temperature: float = Field(default=0.5, ge=0.0, le=1.2)
        seed: int = Field(default=42)

    class SheetRequest(BaseModel):
        prompt: str = Field(..., min_length=2, max_length=400)
        width: int = Field(default=32)
        temperature: float = Field(default=0.6, ge=0.0, le=1.2)
        seed: int = Field(default=42)
        duration_ms: int = Field(default=160, ge=60, le=600)

    class RenderRequest(BaseModel):
        code: str = Field(..., min_length=5, max_length=20000)
        mode: str = Field(default="static")  # static | animate | sheet4dir
        width: int = Field(default=32)

    class RefineRequest(BaseModel):
        prompt: str = Field(..., min_length=2, max_length=400)
        draft_code: str = Field(..., min_length=10, max_length=20000)
        width: int = Field(default=32)
        transparent: bool = Field(default=True)
        temperature: float = Field(default=0.5, ge=0.0, le=1.2)
        seed: int = Field(default=42)

    svc = PixelInklingService()

    @web.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "model": "thinkingmachines/Inkling-2-Mini (Pixel-Inkling v2 — Halo SFT + VLM Self-Refine + Offline GRPO + White Circle)",
            "resolutions": [32, 64, 128],
            "modes": ["static", "animate", "edit", "refine", "spritesheet", "live-render"],
        }

    @web.post("/refine")
    def refine(req: RefineRequest) -> dict[str, Any]:
        return svc.refine_sprite.remote(
            prompt=req.prompt,
            draft_code=req.draft_code,
            width=req.width,
            transparent=req.transparent,
            temperature=req.temperature,
            seed=req.seed,
        )

    @web.post("/generate")
    def generate(req: GenerateRequest) -> dict[str, Any]:
        return svc.generate_sprite.remote(
            prompt=req.prompt,
            width=req.width,
            transparent=req.transparent,
            temperature=req.temperature,
            seed=req.seed,
        )

    @web.post("/animate")
    def animate(req: AnimateRequest) -> dict[str, Any]:
        return svc.animate_sprite.remote(
            prompt=req.prompt,
            width=req.width,
            temperature=req.temperature,
            seed=req.seed,
            duration_ms=req.duration_ms,
        )

    @web.post("/edit")
    def edit(req: EditRequest) -> dict[str, Any]:
        return svc.edit_sprite.remote(
            base_code=req.base_code,
            instruction=req.instruction,
            width=req.width,
            transparent=req.transparent,
            temperature=req.temperature,
            seed=req.seed,
        )

    @web.post("/spritesheet")
    def spritesheet(req: SheetRequest) -> dict[str, Any]:
        return svc.generate_spritesheet.remote(
            prompt=req.prompt,
            width=req.width,
            temperature=req.temperature,
            seed=req.seed,
            duration_ms=req.duration_ms,
        )

    @web.post("/render")
    def live_render(req: RenderRequest) -> dict[str, Any]:
        size = 64 if req.width >= 48 else 32
        scale = 256 // size
        code = extract_python_code(req.code)
        if req.mode == "animate":
            ares = execute_anim_script(code, width=size, height=size)
            return {
                "ok": ares.ok,
                "error": ares.error,
                "gif_data_uri": _frames_to_gif_uri(ares.frames, scale=scale) if ares.frames else None,
                "frames_data_uri": [_img_to_data_uri(f, scale=scale) for f in ares.frames],
            }
        if req.mode in ("sheet4dir", "lpc_rig", "spritesheet"):
            lres = execute_lpc_rig_script(code)
            sheet_img = render_4x4_sheet(lres.frames_by_dir, scale=2) if lres.frames_by_dir else None
            return {
                "ok": lres.ok,
                "error": lres.error,
                "sheet_data_uri": _img_to_data_uri(sheet_img, scale=1) if sheet_img else None,
                "frames_by_dir": {
                    d: [_img_to_data_uri(f, scale=4) for f in lres.frames_by_dir[d]]
                    for d in DIRECTIONS
                    if d in lres.frames_by_dir
                },
            }
        res = execute_canvas_script(code, width=size, height=size)
        return {
            "ok": res.ok,
            "error": res.error,
            "png_data_uri": _img_to_data_uri(res.image, scale=scale) if res.image else None,
            "png_native_data_uri": _img_to_data_uri(res.image, scale=1) if res.image else None,
        }

    return web
