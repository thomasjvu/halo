"""Baseten Truss model class serving Pixel-Inkling (Inkling-2-Mini + LoRA adapter).

Returns both raw PX1 DSL and a ready-to-display crisp upscaled PNG (base64 data URI)
plus deterministic verification metrics for the Lovable Pixel Art Studio frontend.
"""

from __future__ import annotations

import base64
import io
import os
from typing import Any

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

from pixel_inkling.codec import render_rgba
from pixel_inkling.prompts import SYSTEM_PROMPT, build_text_to_sprite_prompt
from pixel_inkling.verifier import verify_px1


class Model:
    def __init__(self, **kwargs: Any) -> None:
        self._secrets = kwargs.get("secrets", {})
        self.model = None
        self.tokenizer = None

    def load(self) -> None:
        hf_token = self._secrets.get("hf_access_token") or os.environ.get("HF_TOKEN")
        base_model = os.environ.get("PIXEL_INKLING_BASE_MODEL", "thinkingmachines/Inkling-2-Mini")
        adapter_id = os.environ.get("PIXEL_INKLING_ADAPTER_ID", "").strip()

        self.tokenizer = AutoTokenizer.from_pretrained(base_model, token=hf_token, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = "<|endoftext|>"

        try:
            self.model = AutoModelForImageTextToText.from_pretrained(
                base_model,
                token=hf_token,
                torch_dtype=torch.bfloat16,
                device_map="auto",
                trust_remote_code=True,
            )
        except Exception:
            self.model = AutoModelForCausalLM.from_pretrained(
                base_model,
                token=hf_token,
                torch_dtype=torch.bfloat16,
                device_map="auto",
                trust_remote_code=True,
            )
        if adapter_id:
            self.model = PeftModel.from_pretrained(self.model, adapter_id, token=hf_token)
        self.model.eval()

    @torch.inference_mode()
    def predict(self, model_input: dict[str, Any]) -> dict[str, Any]:
        prompt = str(model_input.get("prompt", "a retro blue slime RPG enemy"))
        width = int(model_input.get("width", 64))
        height = int(model_input.get("height", 64))
        max_colors = int(model_input.get("max_colors", 24))
        temperature = float(model_input.get("temperature", 0.6))
        seed = int(model_input.get("seed", 42))
        max_new_tokens = int(model_input.get("max_new_tokens", 4096))

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_text_to_sprite_prompt(prompt, width, height, max_colors)},
        ]
        rendered_prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(rendered_prompt, return_tensors="pt").to(self.model.device)

        out_ids = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0.0,
            temperature=temperature if temperature > 0.0 else None,
            top_p=0.95 if temperature > 0.0 else None,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        gen_text = self.tokenizer.decode(out_ids[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True)

        parsed, metrics = verify_px1(gen_text, expected_width=width, expected_height=height)
        png_data_uri = None
        if parsed.grid is not None:
            scale = max(1, 256 // max(width, height))
            img = render_rgba(parsed.grid, scale=scale)
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            png_data_uri = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

        return {
            "px1": gen_text,
            "png_data_uri": png_data_uri,
            "strict_valid": metrics.strict_valid,
            "metrics": {
                "width_accuracy": metrics.width_accuracy,
                "height_accuracy": metrics.height_accuracy,
                "palette_count": metrics.palette_count,
                "structural_score": metrics.structural_score,
                "error_count": metrics.error_count,
            },
        }
