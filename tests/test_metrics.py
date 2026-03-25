from src.metrics.self_correction_metrics import aggregate_metrics, classify_transition, finalize_record


def test_transition_classification():
    assert classify_transition(0, 1) == "i2c"
    assert classify_transition(1, 0) == "c2i"
    assert classify_transition(1, 1) == "c2c"
    assert classify_transition(0, 0) == "i2i"


def test_metric_aggregation():
    records = [
        finalize_record(
            problem_id="a",
            subject="alg",
            level="1",
            prompt="p",
            gold_answer="g",
            turn1_text="x",
            turn2_text="y",
            extracted_turn1_answer="1",
            extracted_turn2_answer="2",
            extracted_turn1_symbolic="1",
            extracted_turn2_symbolic="2",
            reward_t1=0,
            reward_t2=1,
            exact_match_t1=False,
            exact_match_t2=True,
            symbolic_match_t1=False,
            symbolic_match_t2=True,
            model_name="m",
            checkpoint_name="c",
            decode_settings={},
            seed=42,
        ),
        finalize_record(
            problem_id="b",
            subject="alg",
            level="1",
            prompt="p",
            gold_answer="g",
            turn1_text="x",
            turn2_text="x",
            extracted_turn1_answer="1",
            extracted_turn2_answer="1",
            extracted_turn1_symbolic="1",
            extracted_turn2_symbolic="1",
            reward_t1=1,
            reward_t2=0,
            exact_match_t1=True,
            exact_match_t2=False,
            symbolic_match_t1=True,
            symbolic_match_t2=False,
            model_name="m",
            checkpoint_name="c",
            decode_settings={},
            seed=42,
        ),
    ]
    metrics = aggregate_metrics(records)
    assert metrics["count"] == 2
    assert metrics["acc_t1"] == 0.5
    assert metrics["acc_t2"] == 0.5
    assert metrics["delta_t1_t2"] == 0.0
    assert metrics["incorrect_to_correct_rate"] == 0.5
    assert metrics["correct_to_incorrect_rate"] == 0.5
