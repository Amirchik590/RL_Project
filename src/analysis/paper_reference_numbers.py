from __future__ import annotations

PAPER_REFERENCE_NUMBERS = {
    "math_base": {"acc_t1": 0.526, "acc_t2": 0.414, "delta_t1_t2": -0.112},
    "math_score": {"acc_t1": 0.600, "acc_t2": 0.644, "delta_t1_t2": 0.044},
    "math_no_stage1": {"delta_t1_t2": 0.022},
    "math_no_reward_shaping": {"delta_t1_t2": 0.026},
    "gemma2_context": {
        "base_acc_t1": 0.168,
        "base_acc_t2": 0.168,
        "score_stage2_acc_t1": 0.230,
        "score_stage2_acc_t2": 0.240,
    },
}
