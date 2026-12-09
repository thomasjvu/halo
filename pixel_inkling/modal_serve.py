"""Modal serverless FastAPI endpoint serving Pixel-Inkling for the Lovable Pixel Art Studio.

Deploy:
    modal deploy pixel_inkling/modal_serve.py

Endpoints:
    GET  /health   -> Model metadata & supported resolutions
    POST /generate -> Generate a 32x32 or 64x64 PX1 sprite/landscape + crisp upscaled PNG data URI
"""

from __future__ import annotations

import base64
import io
import os
import time
from typing import Any

import modal

APP_NAME = "pixel-inkling-studio-api"
VOLUME_NAME = "pixel-inkling-runs"
HALO_IMAGE_TAG = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)

serve_image = (
    modal.Image.from_registry(HALO_IMAGE_TAG)
    .entrypoint([])
    .pip_install("fastapi[standard]")
    .env(
        {
            "PYTHONPATH": "/workspace",
            "HF_HOME": "/mnt/halo/hf",
            "TMPDIR": "/mnt/halo/tmp",
            "PIXEL_INKLING_BASE_MODEL": "thinkingmachines/Inkling-2-Mini",
            "PIXEL_INKLING_ADAPTER_PATH": "/mnt/halo/checkpoints/inkling2-mini-pixel-sft-v2/checkpoint-390",
        }
    )
    .add_local_dir("pixel_inkling", remote_path="/workspace/pixel_inkling")
)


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
        from pixel_inkling.eval_pixel_inkling import load_inkling_model

        self.base_model = os.environ.get("PIXEL_INKLING_BASE_MODEL", "thinkingmachines/Inkling-2-Mini")
        self.adapter_path = os.environ.get("PIXEL_INKLING_ADAPTER_PATH", "").strip()
        self.model, self.tokenizer = load_inkling_model(
            self.base_model,
            adapter_path=self.adapter_path or None,
        )

    @modal.method()
    def generate_sprite(
        self,
        prompt: str,
        width: int = 32,
        height: int = 32,
        transparent: bool = True,
        max_colors: int = 24,
        temperature: float = 0.6,
        seed: int = 42,
    ) -> dict[str, Any]:
        from pixel_inkling.codec import render_rgba
        from pixel_inkling.eval_pixel_inkling import generate_px1_batch
        from pixel_inkling.verifier import verify_px1

        width = 64 if width >= 48 else 32
        height = width
        max_new_tokens = 2560 if width == 64 else 1536

        t0 = time.perf_counter()
        gen_text, gen_tokens, hit_limit = generate_px1_batch(
            model=self.model,
            tokenizer=self.tokenizer,
            items=[(prompt, width, height, max_colors, transparent)],
            seed=seed,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )[0]
        latency_s = round(time.perf_counter() - t0, 2)

        parsed, metrics = verify_px1(gen_text, expected_width=width, expected_height=height, max_colors=max_colors)
        png_upscaled = None
        png_native = None
        if parsed.grid is not None:
            scale = 256 // width
            for is_native in (True, False):
                img = render_rgba(parsed.grid, scale=1 if is_native else scale)
                buf = io.BytesIO()
                img.save(buf, format="PNG")
                uri = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
                if is_native:
                    png_native = uri
                else:
                    png_upscaled = uri

        return {
            "prompt": prompt,
            "width": width,
            "height": height,
            "transparent": transparent,
            "px1": gen_text,
            "png_data_uri": png_upscaled,
            "png_native_data_uri": png_native,
            "strict_valid": metrics.strict_valid,
            "gen_tokens": gen_tokens,
            "hit_token_limit": hit_limit,
            "latency_s": latency_s,
            "metrics": {
                "width_accuracy": round(metrics.width_accuracy, 4),
                "height_accuracy": round(metrics.height_accuracy, 4),
                "palette_count": metrics.palette_count,
                "structural_score": round(metrics.structural_score, 4),
                "error_count": metrics.error_count,
            },
        }


@app.function(image=modal.Image.debian_slim(python_version="3.12").pip_install("fastapi[standard]"))
@modal.asgi_app()
def fastapi_app():
    from fastapi import FastAPI
    from fastapi.middleware.cors import CORSMiddleware
    from pydantic import BaseModel, Field

    web = FastAPI(title="Pixel-Inkling Studio API", version="1.0.0")
    web.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    class GenerateRequest(BaseModel):
        prompt: str = Field(..., min_length=2, max_length=300)
        width: int = Field(default=32)
        height: int = Field(default=32)
        transparent: bool = Field(default=True)
        max_colors: int = Field(default=24, ge=4, le=32)
        temperature: float = Field(default=0.6, ge=0.0, le=1.2)
        seed: int = Field(default=42)

    svc = PixelInklingService()

    @web.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "model": "thinkingmachines/Inkling-2-Mini (Pixel-Inkling)",
            "resolutions": [32, 64],
            "modes": ["transparent sprite", "full-frame scene"],
        }

    @web.post("/generate")
    def generate(req: GenerateRequest) -> dict[str, Any]:
        return svc.generate_sprite.remote(
            prompt=req.prompt,
            width=req.width,
            height=req.height,
            transparent=req.transparent,
            max_colors=req.max_colors,
            temperature=req.temperature,
            seed=req.seed,
        )

    return web
