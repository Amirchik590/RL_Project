from __future__ import annotations

from dataclasses import asdict, dataclass, field, is_dataclass
from pathlib import Path
from typing import Any

import yaml


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_yaml_with_includes(path: str | Path) -> dict[str, Any]:
    path = Path(path).resolve()
    raw = yaml.safe_load(path.read_text()) or {}
    includes = raw.pop("includes", []) or []
    merged: dict[str, Any] = {}
    for include in includes:
        include_path = (path.parent / include).resolve()
        merged = _deep_merge(merged, load_yaml_with_includes(include_path))
    return _deep_merge(merged, raw)


@dataclass
class ExperimentSection:
    name: str = "unnamed"
    seed: int = 42
    stage: str = "eval"
    tags: list[str] = field(default_factory=list)
    description: str = ""


@dataclass
class DataSection:
    dataset_name: str = "EleutherAI/hendrycks_math"
    split_manifest: str = "data_splits/math500_seed_42.json"
    debug_manifest: str = "data_splits/debug_seed_42.json"
    use_debug_split: bool = False
    train_limit: int | None = None
    eval_limit: int | None = None
    train_subset_seed: int = 42
    num_workers: int = 0


@dataclass
class ModelSection:
    name_or_path: str = "google/gemma-2-2b-it"
    revision: str | None = None
    torch_dtype: str = "bfloat16"
    attn_implementation: str | None = None
    device_map: str = "auto"
    trust_remote_code: bool = False
    smoke_model_name_or_path: str = "sshleifer/tiny-gpt2"
    use_smoke_model_if_gemma_unavailable: bool = False


@dataclass
class AdapterSection:
    use_lora: bool = True
    use_4bit: bool = False
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: list[str] = field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "up_proj",
            "down_proj",
            "gate_proj",
        ]
    )


@dataclass
class TrainSection:
    learning_rate: float = 5e-6
    optimizer: str = "adamw"
    weight_decay: float = 0.0
    beta1: float = 0.01
    beta2: float = 0.1
    alpha: float = 10.0
    per_device_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    max_steps: int = 20
    checkpoint_every: int = 10
    eval_every: int = 0
    log_every: int = 1
    max_prompt_tokens: int = 1024
    max_new_tokens_train: int = 256
    max_new_tokens_eval: int = 384
    temperature: float = 1.0
    top_p: float = 1.0
    do_sample: bool = True
    reward_baseline: str = "mean"
    normalize_advantages: bool = True
    max_grad_norm: float = 1.0
    resume_from: str | None = None
    stage1_checkpoint: str | None = None
    fixed_validation_panel_size: int = 12


@dataclass
class DecodeSection:
    greedy_max_new_tokens: int = 384
    greedy_temperature: float = 0.0
    scaling_temperature: float = 0.7
    scaling_budgets_k: list[int] = field(default_factory=lambda: [1, 2, 4, 8, 16])


@dataclass
class LoggingSection:
    save_predictions: bool = True
    save_panel_every: int = 25
    report_aux_symbolic_metrics: bool = True


@dataclass
class OutputSection:
    root_dir: str = "outputs"
    report_dir: str = "report"
    presentation_dir: str = "presentation"


@dataclass
class ExperimentConfig:
    experiment: ExperimentSection = field(default_factory=ExperimentSection)
    data: DataSection = field(default_factory=DataSection)
    model: ModelSection = field(default_factory=ModelSection)
    adapter: AdapterSection = field(default_factory=AdapterSection)
    train: TrainSection = field(default_factory=TrainSection)
    decode: DecodeSection = field(default_factory=DecodeSection)
    logging: LoggingSection = field(default_factory=LoggingSection)
    outputs: OutputSection = field(default_factory=OutputSection)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ExperimentConfig":
        merged = load_yaml_with_includes(path)
        return cls.from_dict(merged)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ExperimentConfig":
        def section(section_cls: type[Any], key: str) -> Any:
            payload = data.get(key, {}) or {}
            return section_cls(**payload)

        return cls(
            experiment=section(ExperimentSection, "experiment"),
            data=section(DataSection, "data"),
            model=section(ModelSection, "model"),
            adapter=section(AdapterSection, "adapter"),
            train=section(TrainSection, "train"),
            decode=section(DecodeSection, "decode"),
            logging=section(LoggingSection, "logging"),
            outputs=section(OutputSection, "outputs"),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def maybe_dataclass_to_dict(value: Any) -> Any:
    if is_dataclass(value):
        return asdict(value)
    return value
