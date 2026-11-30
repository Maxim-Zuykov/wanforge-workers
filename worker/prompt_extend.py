"""Local VLM Prompt Expander using Qwen2.5-VL-7B-Instruct (4-bit offload after inference)."""
from __future__ import annotations

import gc
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

MODEL_PATH = "/runpod-volume/models/vlm/qwen25_vl_7b"
LOCK_FILE = Path("/tmp/pipeline_busy.lock")

SYSTEM_INSTRUCTION = (
    "You are a cinematographer writing Wan 2.2 Image-to-Video prompts. "
    "Analyze the reference photo (lighting, camera lens, subject appearance, clothing) "
    "and expand the user's short idea into ONE rich 70-100 word motion prompt in English. "
    "Keep the subject identity and outfit strictly consistent with the image."
)


def extend_prompt_from_image(
    image_path: str,
    user_request: str,
    trigger_word: str = "sks_char01",
) -> str:
    LOCK_FILE.touch()
    model = None
    try:
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)
        processor = AutoProcessor.from_pretrained(MODEL_PATH)
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            MODEL_PATH,
            quantization_config=quant,
            device_map="auto",
        )
        image = Image.open(image_path).convert("RGB")
        messages = [
            {"role": "system", "content": SYSTEM_INSTRUCTION},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": f"Trigger: {trigger_word}. User motion idea: {user_request}"},
                ],
            },
        ]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=[image], return_tensors="pt").to(model.device)
        out_ids = model.generate(**inputs, max_new_tokens=160, temperature=0.5, do_sample=True)
        prompt = processor.batch_decode(
            out_ids[:, inputs.input_ids.shape[1] :], skip_special_tokens=True
        )[0].strip()
        return f"{trigger_word}, {prompt}" if trigger_word not in prompt else prompt
    finally:
        # Освобождаем VRAM до запуска WanVideoSampler
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        LOCK_FILE.unlink(missing_ok=True)
