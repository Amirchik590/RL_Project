from __future__ import annotations

from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import PreTrainedModel

from src.utils.config import AdapterSection


def build_lora_config(adapter_cfg: AdapterSection) -> LoraConfig:
    return LoraConfig(
        r=adapter_cfg.lora_r,
        lora_alpha=adapter_cfg.lora_alpha,
        lora_dropout=adapter_cfg.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=adapter_cfg.target_modules,
    )


def attach_lora(model: PreTrainedModel, adapter_cfg: AdapterSection) -> PreTrainedModel:
    if adapter_cfg.use_4bit:
        model = prepare_model_for_kbit_training(model)
    return get_peft_model(model, build_lora_config(adapter_cfg))
