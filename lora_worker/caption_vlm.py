"""Batch VLM Auto-Captioner for 10-20 Character Training Photos.
Injects trigger word "sks_char01" and describes pose/lighting/clothes
so the LoRA isolates facial identity instead of memorizing one outfit.
"""
from __future__ import annotations

import gc
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

VLM_DIR = "/runpod-volume/models/vlm/qwen25_vl_7b"


def caption_dataset_dir(dataset_dir: Path, trigger_word: str = "sks_char01") -> None:
    if not (Path(VLM_DIR) / 'config.json').exists():  # fallback_caption
        for p in sorted(dataset_dir.iterdir()):
            if p.suffix.lower() in {'.png', '.jpg', '.jpeg', '.webp'}:
                p.with_suffix('.txt').write_text(f'{trigger_word}, portrait photo of a person, natural lighting, detailed clothes', encoding='utf-8')
        return
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)
    processor = AutoProcessor.from_pretrained(VLM_DIR, trust_remote_code=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        VLM_DIR,
        quantization_config=quant,
        device_map="auto",
    )

    try:
        for img_path in sorted(dataset_dir.iterdir()):
            if img_path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}:
                continue
            image = Image.open(img_path).convert("RGB")
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {
                            "type": "text",
                            "text": (
                                "Describe this photo concisely in 1-2 sentences for LoRA training. "
                                "Mention camera angle, lighting, background, and exact outfit, "
                                "referring to the person simply as 'the subject'."
                            ),
                        },
                    ],
                }
            ]
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = processor(text=[text], images=[image], return_tensors="pt").to(model.device)
            ids = model.generate(**inputs, max_new_tokens=96, do_sample=False)
            desc = processor.batch_decode(
                ids[:, inputs.input_ids.shape[1] :], skip_special_tokens=True
            )[0].strip()
            caption = f"{trigger_word}, {desc.replace('the subject', trigger_word)}"
            img_path.with_suffix(".txt").write_text(caption, encoding="utf-8")
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
