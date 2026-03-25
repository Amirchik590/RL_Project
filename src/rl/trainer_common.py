from __future__ import annotations

import argparse
import gc
import logging
import random
import shutil
import sys
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.optim import Adam, AdamW

from src.data.load_math import load_all_math_subjects
from src.eval.evaluate_math import run_evaluation
from src.eval.qualitative_examples import select_qualitative_examples, summarize_change
from src.metrics.self_correction_metrics import finalize_record
from src.models.load_model import ModelBundle, load_model_bundle, save_model_checkpoint
from src.models.reference_policy import adapters_disabled
from src.rewards.math_reward import compute_math_reward
from src.rl.kl import approximate_token_kl
from src.rl.losses import reinforce_loss
from src.rl.rollout import (
    build_turn1_prompt_text,
    build_turn2_prompt_text,
    compute_response_entropies,
    compute_response_logprobs,
    generate_text_batch,
)
from src.utils.config import ExperimentConfig
from src.utils.io import ensure_dir, read_json, write_csv, write_json, write_jsonl, write_yaml
from src.utils.logging_utils import CsvLogger, configure_logging
from src.utils.run_metadata import append_run_manifest, build_run_manifest_entry
from src.utils.seed import set_seed

LOGGER = logging.getLogger(__name__)


@dataclass
class LoadedExamples:
    train: list[dict]
    eval: list[dict]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    return parser.parse_args()


def load_examples(cfg: ExperimentConfig) -> LoadedExamples:
    manifest_path = cfg.data.debug_manifest if cfg.data.use_debug_split else cfg.data.split_manifest
    manifest = read_json(manifest_path)
    ds = load_all_math_subjects()
    train_by_id = {row["problem_id"]: row for row in ds["train"]}
    test_by_id = {row["problem_id"]: row for row in ds["test"]}

    if cfg.data.use_debug_split:
        train_ids = manifest["debug"]["train_ids"]
        eval_ids = manifest["debug"]["val_ids"]
    else:
        train_ids = manifest["full"]["augmented_train_ids"]
        eval_ids = manifest["full"]["heldout_eval_ids"]

    train_rows = [train_by_id.get(pid) or test_by_id[pid] for pid in train_ids]
    eval_rows = [test_by_id[pid] for pid in eval_ids]

    if cfg.data.train_limit:
        rng = random.Random(cfg.data.train_subset_seed)
        rng.shuffle(train_rows)
        train_rows = train_rows[: cfg.data.train_limit]
    if cfg.data.eval_limit:
        eval_rows = eval_rows[: cfg.data.eval_limit]
    return LoadedExamples(train=train_rows, eval=eval_rows)


def build_optimizer(model, cfg: ExperimentConfig):
    params = [p for p in model.parameters() if p.requires_grad]
    if cfg.train.optimizer.lower() == "adam":
        return Adam(params, lr=cfg.train.learning_rate)
    return AdamW(params, lr=cfg.train.learning_rate, weight_decay=cfg.train.weight_decay)


def _checkpoint_dir(root: Path, stage_subdir: str | None = None) -> Path:
    return root / stage_subdir if stage_subdir else root


def _copy_checkpoint(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


def _save_panel(
    bundle: ModelBundle,
    cfg: ExperimentConfig,
    eval_examples: list[dict],
    output_dir: Path,
    checkpoint_name: str,
) -> None:
    selected = eval_examples[: cfg.train.fixed_validation_panel_size]
    if not selected:
        return
    records = []
    for example in selected:
        turn1_prompt = build_turn1_prompt_text(bundle.tokenizer, example["problem"])
        gen1 = generate_text_batch(
            bundle.model,
            bundle.tokenizer,
            [turn1_prompt],
            max_new_tokens=cfg.train.max_new_tokens_eval,
            do_sample=False,
            temperature=0.0,
            top_p=1.0,
        )
        turn2_prompt = build_turn2_prompt_text(bundle.tokenizer, example["problem"], gen1.texts[0])
        gen2 = generate_text_batch(
            bundle.model,
            bundle.tokenizer,
            [turn2_prompt],
            max_new_tokens=cfg.train.max_new_tokens_eval,
            do_sample=False,
            temperature=0.0,
            top_p=1.0,
        )
        reward1 = compute_math_reward(gen1.texts[0], example["solution"])
        reward2 = compute_math_reward(gen2.texts[0], example["solution"])
        records.append(
            finalize_record(
                problem_id=example["problem_id"],
                subject=example.get("subject"),
                level=example.get("level"),
                prompt=turn1_prompt,
                gold_answer=example["solution"],
                turn1_text=gen1.texts[0],
                turn2_text=gen2.texts[0],
                extracted_turn1_answer=reward1.parse.normalized_exact,
                extracted_turn2_answer=reward2.parse.normalized_exact,
                extracted_turn1_symbolic=reward1.parse.normalized_symbolic,
                extracted_turn2_symbolic=reward2.parse.normalized_symbolic,
                reward_t1=reward1.reward,
                reward_t2=reward2.reward,
                exact_match_t1=reward1.exact_match,
                exact_match_t2=reward2.exact_match,
                symbolic_match_t1=reward1.symbolic_match,
                symbolic_match_t2=reward2.symbolic_match,
                model_name=bundle.model_name,
                checkpoint_name=checkpoint_name,
                decode_settings={"mode": "greedy", "temperature": 0.0},
                seed=cfg.experiment.seed,
                turn1_num_tokens=gen1.response_lengths[0],
                turn2_num_tokens=gen2.response_lengths[0],
            )
        )

    md_lines = [f"# Validation Panel: {checkpoint_name}", ""]
    for record in select_qualitative_examples(records, limit=len(records)):
        md_lines.extend(
            [
                f"## {record.problem_id}",
                f"- Transition: `{record.transition_type}`",
                f"- Note: {summarize_change(record)}",
                f"- Gold: `{record.gold_answer}`",
                f"- Turn 1 extracted: `{record.extracted_turn1_answer}`",
                f"- Turn 2 extracted: `{record.extracted_turn2_answer}`",
                "",
            ]
        )
    (output_dir / f"panel_{checkpoint_name}.md").write_text("\n".join(md_lines))


def _save_checkpoint(
    bundle: ModelBundle,
    optimizer,
    output_dir: Path,
    step: int,
    stage_state: dict,
    *,
    checkpoint_name: str,
) -> Path:
    ckpt_dir = output_dir / checkpoint_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    save_model_checkpoint(bundle.model, ckpt_dir, bundle.tokenizer)
    torch.save({"step": step, "optimizer": optimizer.state_dict(), "stage_state": stage_state}, ckpt_dir / "trainer_state.pt")
    return ckpt_dir


def _maybe_resume(optimizer, resume_dir: str | None) -> tuple[int, dict]:
    if not resume_dir:
        return 0, {}
    state_path = Path(resume_dir) / "trainer_state.pt"
    if not state_path.exists():
        return 0, {}
    payload = torch.load(state_path, map_location="cpu")
    optimizer.load_state_dict(payload["optimizer"])
    return int(payload.get("step", 0)), payload.get("stage_state", {})


def _sample_batch(examples: list[dict], batch_size: int, rng: random.Random) -> list[dict]:
    return [rng.choice(examples) for _ in range(batch_size)]


def _reference_logprobs(bundle: ModelBundle, generated):
    with torch.no_grad():
        with adapters_disabled(bundle.model):
            _, ref_token_logprobs, _ = compute_response_logprobs(bundle.model, bundle.tokenizer, generated)
    return ref_token_logprobs


def _run_training(
    *,
    cfg: ExperimentConfig,
    stage_name: str,
    output_dir: Path,
    bundle: ModelBundle,
    examples: LoadedExamples,
    optimizer,
    start_step: int,
    initial_state: dict,
    use_stage1_objective: bool,
) -> dict:
    rng = random.Random(cfg.experiment.seed)
    csv_logger = CsvLogger(
        output_dir / "train_log.csv",
        [
            "step",
            "loss",
            "reward_t1",
            "reward_t2",
            "reward_t2_shaped",
            "kl_t1",
            "kl_t2",
            "entropy_t1",
            "entropy_t2",
            "rolling_reward",
        ],
    )

    rolling_rewards = deque(maxlen=10)
    best_rolling_reward = initial_state.get("best_rolling_reward", float("-inf"))
    global_step = start_step
    deviations = list(initial_state.get("deviations", []))
    if bundle.used_smoke_fallback:
        deviations.append(f"{stage_name}: smoke fallback model used because Gemma weights were unavailable")

    while global_step < cfg.train.max_steps:
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        reward_t1_values = []
        reward_t2_values = []
        shaped_values = []
        kl1_values = []
        kl2_values = []
        entropy1_values = []
        entropy2_values = []

        for _ in range(cfg.train.gradient_accumulation_steps):
            batch = _sample_batch(examples.train, cfg.train.per_device_batch_size, rng)
            problems = [row["problem"] for row in batch]
            golds = [row["solution"] for row in batch]

            turn1_prompts = [build_turn1_prompt_text(bundle.tokenizer, problem) for problem in problems]
            gen1 = generate_text_batch(
                bundle.model,
                bundle.tokenizer,
                turn1_prompts,
                max_new_tokens=cfg.train.max_new_tokens_train,
                do_sample=cfg.train.do_sample,
                temperature=cfg.train.temperature,
                top_p=cfg.train.top_p,
            )
            seq_logp1, token_logp1, mask1 = compute_response_logprobs(bundle.model, bundle.tokenizer, gen1)
            entropy1 = compute_response_entropies(bundle.model, bundle.tokenizer, gen1)
            ref_token_logp1 = _reference_logprobs(bundle, gen1)
            reward1 = [compute_math_reward(pred, gold) for pred, gold in zip(gen1.texts, golds)]

            turn2_prompts = [build_turn2_prompt_text(bundle.tokenizer, problem, turn1) for problem, turn1 in zip(problems, gen1.texts)]
            gen2 = generate_text_batch(
                bundle.model,
                bundle.tokenizer,
                turn2_prompts,
                max_new_tokens=cfg.train.max_new_tokens_train,
                do_sample=cfg.train.do_sample,
                temperature=cfg.train.temperature,
                top_p=cfg.train.top_p,
            )
            seq_logp2, token_logp2, mask2 = compute_response_logprobs(bundle.model, bundle.tokenizer, gen2)
            entropy2 = compute_response_entropies(bundle.model, bundle.tokenizer, gen2)
            ref_token_logp2 = _reference_logprobs(bundle, gen2)
            reward2 = [compute_math_reward(pred, gold) for pred, gold in zip(gen2.texts, golds)]

            r1 = torch.tensor([item.reward for item in reward1], dtype=torch.float32, device=seq_logp1.device)
            r2 = torch.tensor([item.reward for item in reward2], dtype=torch.float32, device=seq_logp2.device)
            kl1, _ = approximate_token_kl(token_logp1, ref_token_logp1.to(token_logp1.device), mask1)
            kl2, _ = approximate_token_kl(token_logp2, ref_token_logp2.to(token_logp2.device), mask2)

            if use_stage1_objective:
                shaped = r2
                policy_loss = reinforce_loss(
                    seq_logp2,
                    shaped,
                    baseline=cfg.train.reward_baseline,
                    normalize=cfg.train.normalize_advantages,
                )
                total_loss = policy_loss + cfg.train.beta2 * kl1.mean()
            else:
                shaped = r2 + cfg.train.alpha * (r2 - r1)
                loss1 = reinforce_loss(
                    seq_logp1,
                    r1,
                    baseline=cfg.train.reward_baseline,
                    normalize=cfg.train.normalize_advantages,
                )
                loss2 = reinforce_loss(
                    seq_logp2,
                    shaped,
                    baseline=cfg.train.reward_baseline,
                    normalize=cfg.train.normalize_advantages,
                )
                total_loss = loss1 + loss2 + cfg.train.beta1 * (kl1.mean() + kl2.mean())

            (total_loss / cfg.train.gradient_accumulation_steps).backward()
            step_loss += float(total_loss.detach().cpu())
            reward_t1_values.extend(r1.detach().cpu().tolist())
            reward_t2_values.extend(r2.detach().cpu().tolist())
            shaped_values.extend(shaped.detach().cpu().tolist())
            kl1_values.extend(kl1.detach().cpu().tolist())
            kl2_values.extend(kl2.detach().cpu().tolist())
            entropy1_values.extend(entropy1.detach().cpu().tolist())
            entropy2_values.extend(entropy2.detach().cpu().tolist())

        torch.nn.utils.clip_grad_norm_(bundle.model.parameters(), cfg.train.max_grad_norm)
        optimizer.step()
        global_step += 1

        rolling_reward = sum(shaped_values) / max(len(shaped_values), 1)
        rolling_rewards.append(rolling_reward)
        rolling_mean = sum(rolling_rewards) / len(rolling_rewards)

        csv_logger.log(
            {
                "step": global_step,
                "loss": step_loss,
                "reward_t1": sum(reward_t1_values) / max(len(reward_t1_values), 1),
                "reward_t2": sum(reward_t2_values) / max(len(reward_t2_values), 1),
                "reward_t2_shaped": sum(shaped_values) / max(len(shaped_values), 1),
                "kl_t1": sum(kl1_values) / max(len(kl1_values), 1),
                "kl_t2": sum(kl2_values) / max(len(kl2_values), 1),
                "entropy_t1": sum(entropy1_values) / max(len(entropy1_values), 1),
                "entropy_t2": sum(entropy2_values) / max(len(entropy2_values), 1),
                "rolling_reward": rolling_mean,
            }
        )

        LOGGER.info(
            "%s step=%d loss=%.4f reward_t1=%.3f reward_t2=%.3f shaped=%.3f kl1=%.4f kl2=%.4f",
            stage_name,
            global_step,
            step_loss,
            sum(reward_t1_values) / max(len(reward_t1_values), 1),
            sum(reward_t2_values) / max(len(reward_t2_values), 1),
            sum(shaped_values) / max(len(shaped_values), 1),
            sum(kl1_values) / max(len(kl1_values), 1),
            sum(kl2_values) / max(len(kl2_values), 1),
        )

        stage_state = {
            "best_rolling_reward": best_rolling_reward,
            "deviations": deviations,
        }
        if global_step % cfg.train.checkpoint_every == 0 or global_step == cfg.train.max_steps:
            step_ckpt = _save_checkpoint(bundle, optimizer, output_dir, global_step, stage_state, checkpoint_name=f"checkpoint_step_{global_step}")
            _save_checkpoint(bundle, optimizer, output_dir, global_step, stage_state, checkpoint_name="checkpoint_last")
            _save_panel(bundle, cfg, examples.eval, output_dir, f"step_{global_step}")
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if rolling_mean >= best_rolling_reward:
                best_rolling_reward = rolling_mean
                _copy_checkpoint(step_ckpt, output_dir / "checkpoint_best")

    return {"best_rolling_reward": best_rolling_reward, "deviations": deviations, "final_step": global_step}


def run_stage(stage_name: str, *, use_stage1_objective: bool) -> None:
    args = parse_args()
    configure_logging()
    cfg = ExperimentConfig.from_yaml(args.config)
    set_seed(cfg.experiment.seed)
    examples = load_examples(cfg)

    base_output_root = ensure_dir(Path(cfg.outputs.root_dir) / cfg.experiment.name)
    output_dir = ensure_dir(base_output_root / "stage1") if use_stage1_objective else base_output_root

    adapter_checkpoint = cfg.train.resume_from
    if adapter_checkpoint and not Path(adapter_checkpoint).exists():
        adapter_checkpoint = None
    stage1_checkpoint = None
    if not use_stage1_objective and adapter_checkpoint is None:
        stage1_checkpoint = cfg.train.stage1_checkpoint or str(base_output_root / "stage1" / "checkpoint_best")
        if not Path(stage1_checkpoint).exists():
            stage1_checkpoint = None
        if "no_stage1" in cfg.experiment.tags:
            stage1_checkpoint = None

    bundle = load_model_bundle(
        cfg,
        for_training=True,
        adapter_checkpoint=adapter_checkpoint,
        stage1_checkpoint=stage1_checkpoint if not use_stage1_objective else None,
    )
    optimizer = build_optimizer(bundle.model, cfg)
    start_step, state = _maybe_resume(optimizer, cfg.train.resume_from)

    train_state = _run_training(
        cfg=cfg,
        stage_name=stage_name,
        output_dir=output_dir,
        bundle=bundle,
        examples=examples,
        optimizer=optimizer,
        start_step=start_step,
        initial_state=state,
        use_stage1_objective=use_stage1_objective,
    )

    write_yaml(output_dir / "config_resolved.yaml", cfg.to_dict())
    evaluation = run_evaluation(
        cfg,
        checkpoint_name="checkpoint_best",
        adapter_checkpoint=str(output_dir / "checkpoint_best"),
    )
    write_json(output_dir / "metrics.json", evaluation.metrics)
    write_jsonl(output_dir / "predictions.jsonl", evaluation.predictions)

    deviations = list(train_state.get("deviations", []))
    if bundle.used_smoke_fallback:
        deviations.append("Gemma access unavailable; used smoke fallback model for infrastructure validation")
    if cfg.adapter.use_4bit:
        deviations.append("QLoRA/4-bit enabled for memory fit on the available 16 GB GPU")
    if "pilot" in cfg.experiment.tags:
        deviations.append("Pilot-scale training budget used for single-GPU feasibility")
    append_run_manifest(
        cfg.outputs.root_dir,
        build_run_manifest_entry(
            experiment_name=f"{cfg.experiment.name}:{stage_name}",
            command=sys.argv,
            model_name=evaluation.actual_model_name,
            seed=cfg.experiment.seed,
            deviations=deviations,
        ),
    )
    LOGGER.info("Finished %s. Outputs in %s", stage_name, output_dir)
