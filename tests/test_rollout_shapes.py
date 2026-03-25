import torch

from src.rl.rollout import GeneratedBatch, compute_response_logprobs


class DummyOutput:
    def __init__(self, logits):
        self.logits = logits


class DummyModel:
    def __init__(self):
        self.device = torch.device("cpu")

    def __call__(self, input_ids, attention_mask):
        batch, seq = input_ids.shape
        vocab = 10
        logits = torch.zeros(batch, seq, vocab)
        return DummyOutput(logits)


class DummyTokenizer:
    pad_token_id = 0


def test_response_logprob_shapes():
    generated = GeneratedBatch(
        texts=["a"],
        input_ids=torch.tensor([[1, 2, 3]]),
        attention_mask=torch.tensor([[1, 1, 1]]),
        prompt_lengths=[3],
        response_lengths=[2],
        response_token_ids=torch.tensor([[4, 5]]),
    )
    seq_logprobs, token_logprobs, response_mask = compute_response_logprobs(DummyModel(), DummyTokenizer(), generated)
    assert seq_logprobs.shape == (1,)
    assert token_logprobs.shape == response_mask.shape
    assert int(response_mask.sum().item()) == 2
