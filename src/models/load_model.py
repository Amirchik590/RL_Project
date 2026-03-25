from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import torch
from huggingface_hub.errors import HfHubHTTPError
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, PreTrainedModel, PreTrainedTokenizerBase

from src.models.lora import attach_lora
from src.utils.config import ExperimentConfig
from src.utils.device import get_torch_dtype

LOGGER = logging.getLogger(__name__)


@dataclass
class ModelBundle:
    model: PreTrainedModel
    tokenizer: PreTrainedTokenizerBase
    model_name: str
    used_smoke_fallback: bool = False


def _quant_config(cfg: ExperimentConfig) -> BitsAndBytesConfig | None:
    if not cfg.adapter.use_4bit:
        return None
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=get_torch_dtype(cfg.model.torch_dtype),
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )


def _load_tokenizer(model_name: str, trust_remote_code: bool) -> PreTrainedTokenizerBase:
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote_code)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    return tokenizer


def _load_base_model(model_name: str, cfg: ExperimentConfig) -> PreTrainedModel:
    return AutoModelForCausalLM.from_pretrained(
        model_name,
        revision=cfg.model.revision,
        trust_remote_code=cfg.model.trust_remote_code,
        torch_dtype=get_torch_dtype(cfg.model.torch_dtype),
        device_map=cfg.model.device_map,
        attn_implementation=cfg.model.attn_implementation,
        quantization_config=_quant_config(cfg),
    )


def _maybe_smoke_fallback_name(cfg: ExperimentConfig) -> str | None:
    if cfg.model.use_smoke_model_if_gemma_unavailable:
        return cfg.model.smoke_model_name_or_path
    return None


def load_model_bundle(
    cfg: ExperimentConfig,
    *,
    for_training: bool,
    adapter_checkpoint: str | None = None,
    stage1_checkpoint: str | None = None,
) -> ModelBundle:
    target_model_name = cfg.model.name_or_path
    used_smoke_fallback = False
    try:
        tokenizer = _load_tokenizer(target_model_name, cfg.model.trust_remote_code)
        model = _load_base_model(target_model_name, cfg)
    except Exception as exc:
        fallback = _maybe_smoke_fallback_name(cfg)
        gated = isinstance(exc, HfHubHTTPError) or "gated" in str(exc).lower() or "401" in str(exc)
        if not fallback or not gated:
            raise
        LOGGER.warning("Primary model unavailable, using smoke fallback model %s", fallback)
        target_model_name = fallback
        used_smoke_fallback = True
        tokenizer = _load_tokenizer(target_model_name, cfg.model.trust_remote_code)
        model = _load_base_model(target_model_name, cfg)

    if adapter_checkpoint:
        LOGGER.info("Loading trainable adapter from %s", adapter_checkpoint)
        model = PeftModel.from_pretrained(model, adapter_checkpoint, is_trainable=for_training)
    elif stage1_checkpoint:
        LOGGER.info("Loading Stage I adapter from %s", stage1_checkpoint)
        model = PeftModel.from_pretrained(model, stage1_checkpoint, is_trainable=for_training)
    elif for_training and cfg.adapter.use_lora:
        model = attach_lora(model, cfg.adapter)

    if hasattr(model, "config"):
        model.config.use_cache = False if for_training else getattr(model.config, "use_cache", True)
    if for_training:
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        model.train()
    else:
        model.eval()
    return ModelBundle(model=model, tokenizer=tokenizer, model_name=target_model_name, used_smoke_fallback=used_smoke_fallback)


def save_model_checkpoint(model: PreTrainedModel, path: str | Path, tokenizer: PreTrainedTokenizerBase) -> None:
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
