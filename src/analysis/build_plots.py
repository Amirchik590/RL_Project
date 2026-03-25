from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def _savefig(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=220)
    plt.close()


def plot_main_math_results(df: pd.DataFrame, out_path: Path) -> None:
    if df.empty:
        return
    fig, ax = plt.subplots(figsize=(10, 5))
    x = range(len(df))
    ax.bar([i - 0.25 for i in x], df["acc_t1"], width=0.25, label="Acc@t1")
    ax.bar(x, df["acc_t2"], width=0.25, label="Acc@t2")
    ax.bar([i + 0.25 for i in x], df["delta_t1_t2"], width=0.25, label="Delta")
    ax.set_xticks(list(x), df["experiment"], rotation=20)
    ax.set_ylabel("Score")
    ax.set_title("MATH Results")
    ax.legend()
    _savefig(out_path)


def plot_ablation_delta(df: pd.DataFrame, out_path: Path) -> None:
    if df.empty:
        return
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(df["experiment"], df["delta_t1_t2"], color=["#3b82f6" if e == "exp_full_score" else "#94a3b8" for e in df["experiment"]])
    ax.set_ylabel("Delta(t1,t2)")
    ax.set_title("Ablation on Self-Correction Delta")
    ax.tick_params(axis="x", rotation=20)
    _savefig(out_path)


def plot_transition_breakdown(df: pd.DataFrame, out_path: Path) -> None:
    if df.empty:
        return
    fig, ax = plt.subplots(figsize=(8, 4))
    x = range(len(df))
    ax.bar([i - 0.15 for i in x], df["incorrect_to_correct_rate"], width=0.3, label="i->c")
    ax.bar([i + 0.15 for i in x], df["correct_to_incorrect_rate"], width=0.3, label="c->i")
    ax.set_xticks(list(x), df["experiment"], rotation=20)
    ax.set_ylabel("Rate")
    ax.set_title("Transition Breakdown")
    ax.legend()
    _savefig(out_path)


def plot_collapse_diagnostics(train_logs: dict[str, pd.DataFrame], out_path: Path) -> None:
    if not train_logs:
        return
    fig, ax = plt.subplots(figsize=(9, 5))
    for name, df in train_logs.items():
        if "reward_t2_shaped" not in df.columns:
            continue
        ax.plot(df["step"], df["reward_t2_shaped"], label=name)
    ax.set_xlabel("Step")
    ax.set_ylabel("Shaped Reward")
    ax.set_title("Collapse Diagnostics")
    ax.legend()
    _savefig(out_path)


def plot_scaling_curve(df: pd.DataFrame, out_path: Path) -> None:
    if df.empty:
        return
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(df["K"], df["parallel_only_acc"], marker="o", label="Parallel-only")
    ax.plot(df["K"], df["parallel_plus_self_correction_acc"], marker="o", label="Parallel+self-correct")
    ax.set_xlabel("K")
    ax.set_ylabel("Accuracy")
    ax.set_title("Inference Compute Scaling")
    ax.legend()
    _savefig(out_path)


def plot_breakdown_delta(df: pd.DataFrame, group_key: str, out_path: Path) -> None:
    if df.empty:
        return
    pivot = df.pivot(index=group_key, columns="experiment", values="delta_t1_t2").fillna(0.0)
    fig, ax = plt.subplots(figsize=(10, 5))
    pivot.plot(kind="bar", ax=ax)
    ax.set_xlabel(group_key.capitalize())
    ax.set_ylabel("Delta(t1,t2)")
    ax.set_title(f"Self-Correction Delta by {group_key.capitalize()}")
    ax.tick_params(axis="x", rotation=25)
    _savefig(out_path)


def plot_multi_attempt_curve(df: pd.DataFrame, out_path: Path) -> None:
    if df.empty:
        return
    fig, ax = plt.subplots(figsize=(8, 4))
    for experiment, sub_df in df.groupby("experiment"):
        ax.plot(sub_df["attempt"], sub_df["accuracy"], marker="o", label=experiment)
    ax.set_xlabel("Attempt")
    ax.set_ylabel("Accuracy")
    ax.set_title("Accuracy Across Multiple Attempts")
    ax.legend()
    _savefig(out_path)
