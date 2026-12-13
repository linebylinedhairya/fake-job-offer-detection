"""Experimental local AI-writing classifier wrapper.

The model runs in the Streamlit server process. Text input is not sent to an
inference provider. Its score is a model-class score, never proof of authorship.
"""
from __future__ import annotations

import json
import inspect
from pathlib import Path


MODEL_ID = "rasbt/ai-text-detector-distilbert"
MAX_CHARS = 20_000
MAX_LENGTH = 512
STRIDE = 96


def _supported_model_inputs(encoded, input_names, model):
    """Drop tokenizer fields absent from this model architecture's forward API."""
    accepted_inputs = set(inspect.signature(model.forward).parameters)
    return {
        name: encoded[name] for name in input_names
        if name in encoded and name in accepted_inputs
    }


def load_ai_detector():
    """Load model and its published calibration metadata (download on first use)."""
    import torch
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    metadata_path = Path(hf_hub_download(MODEL_ID, "detector-config.json"))
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID)
    model.eval()
    label_map = metadata.get("label_mapping", {})
    ai_index = int(label_map.get("ai", 1))
    temperature = float(metadata.get("temperature", 1.0))
    if temperature <= 0:
        raise ValueError("The detector calibration temperature must be positive.")
    return torch, tokenizer, model, ai_index, temperature


def score_ai_writing(text: str, detector) -> dict[str, object]:
    """Return averaged overlapping-segment class scores from the model."""
    if len(text or "") > MAX_CHARS:
        raise ValueError(f"Please keep the sample under {MAX_CHARS:,} characters.")
    if not (text or "").strip():
        raise ValueError("Paste text to analyze first.")

    torch, tokenizer, model, ai_index, temperature = detector
    encoded = tokenizer(
        text, truncation=True, max_length=MAX_LENGTH, stride=STRIDE,
        return_overflowing_tokens=True, padding=True, return_tensors="pt",
    )
    # Some tokenizers emit token_type_ids even when the selected architecture
    # does not accept them (DistilBERT is one example). Pass only arguments
    # explicitly supported by the loaded model's forward method.
    model_inputs = _supported_model_inputs(encoded, tokenizer.model_input_names, model)
    if model_inputs.get("input_ids") is None or model_inputs["input_ids"].shape[0] == 0:
        raise ValueError("This sample did not produce any text segments.")

    segment_probs: list[list[float]] = []
    segment_weights: list[float] = []
    with torch.inference_mode():
        for start in range(0, len(model_inputs["input_ids"]), 8):
            batch = {key: value[start:start + 8] for key, value in model_inputs.items()}
            logits = model(**batch).logits / temperature
            probabilities = torch.softmax(logits.float(), dim=-1)
            segment_probs.extend(probabilities.cpu().tolist())
            mask = batch.get("attention_mask")
            segment_weights.extend(
                mask.sum(dim=1).cpu().tolist() if mask is not None
                else [1.0] * len(probabilities)
            )

    weights = torch.tensor(segment_weights, dtype=torch.float32)
    probs = torch.tensor(segment_probs, dtype=torch.float32)
    average = (probs * weights[:, None]).sum(dim=0) / weights.sum().clamp(min=1)
    ai_score = float(average[ai_index].item())
    return {
        "ai_score": ai_score,
        "human_score": float(1 - ai_score),
        "segments": len(segment_probs),
        "word_count": len((text or "").split()),
        "model_id": MODEL_ID,
        "interpretation": "Higher AI-class model score" if ai_score >= .5 else "Higher human-class model score",
    }

