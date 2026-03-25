from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn.functional as F
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from src.prompts.math_prompts import build_multi_attempt_messages, build_turn1_user_message, build_turn2_messages


@dataclass
class GeneratedBatch:
    texts: list[str]
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    prompt_lengths: list[int]
    response_lengths: list[int]
    response_token_ids: torch.Tensor


def format_fallback_chat(messages: Sequence[dict[str, str]], add_generation_prompt: bool = True) -> str:
    parts = []
    for message in messages:
        parts.append(f"{message['role'].upper()}:\n{message['content']}")
    if add_generation_prompt:
        parts.append("ASSISTANT:\n")
    return "\n\n".join(parts)


def apply_chat_template_or_fallback(
    tokenizer: PreTrainedTokenizerBase,
    messages: Sequence[dict[str, str]],
    *,
    add_generation_prompt: bool = True,
) -> str:
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=add_generation_prompt)
    return format_fallback_chat(messages, add_generation_prompt=add_generation_prompt)


def encode_prompt(tokenizer: PreTrainedTokenizerBase, prompt_text: str, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    encoded = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False)
    return encoded["input_ids"].to(device), encoded["attention_mask"].to(device)


def generate_text_batch(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    prompt_texts: list[str],
    *,
    max_new_tokens: int,
    do_sample: bool,
    temperature: float,
    top_p: float,
) -> GeneratedBatch:
    device = model.device
    encoded = tokenizer(prompt_texts, return_tensors="pt", padding=True, add_special_tokens=False)
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)
    prompt_lengths = attention_mask.sum(dim=-1).tolist()

    with torch.no_grad():
        generate_kwargs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "pad_token_id": tokenizer.pad_token_id,
            "eos_token_id": tokenizer.eos_token_id,
        }
        if do_sample:
            generate_kwargs["temperature"] = temperature
            generate_kwargs["top_p"] = top_p
        outputs = model.generate(
            **generate_kwargs,
        )

    texts = []
    response_lengths = []
    max_response_len = 0
    response_token_ids: list[torch.Tensor] = []
    for i, prompt_len in enumerate(prompt_lengths):
        seq = outputs[i]
        response = seq[prompt_len:]
        response_token_ids.append(response)
        response_lengths.append(int(response.shape[0]))
        max_response_len = max(max_response_len, int(response.shape[0]))
        texts.append(tokenizer.decode(response, skip_special_tokens=True).strip())

    padded = torch.full((len(response_token_ids), max_response_len), tokenizer.pad_token_id, dtype=torch.long, device=device)
    for i, response in enumerate(response_token_ids):
        if response.numel() > 0:
            padded[i, : response.shape[0]] = response

    return GeneratedBatch(
        texts=texts,
        input_ids=input_ids,
        attention_mask=attention_mask,
        prompt_lengths=[int(x) for x in prompt_lengths],
        response_lengths=response_lengths,
        response_token_ids=padded,
    )


def _pad_concat(prompt_ids: torch.Tensor, response_ids: torch.Tensor, prompt_lengths: list[int], response_lengths: list[int], pad_token_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    batch = prompt_ids.shape[0]
    max_total = max(p + r for p, r in zip(prompt_lengths, response_lengths))
    full_ids = torch.full((batch, max_total), pad_token_id, dtype=prompt_ids.dtype, device=prompt_ids.device)
    full_mask = torch.zeros((batch, max_total), dtype=torch.float32, device=prompt_ids.device)
    for i in range(batch):
        p_len = prompt_lengths[i]
        r_len = response_lengths[i]
        full_ids[i, :p_len] = prompt_ids[i, -p_len:]
        full_mask[i, :p_len] = 1
        if r_len > 0:
            full_ids[i, p_len : p_len + r_len] = response_ids[i, :r_len]
            full_mask[i, p_len : p_len + r_len] = 1
    return full_ids, full_mask


def compute_response_logprobs(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    generated: GeneratedBatch,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    full_ids, full_mask = _pad_concat(
        generated.input_ids,
        generated.response_token_ids,
        generated.prompt_lengths,
        generated.response_lengths,
        tokenizer.pad_token_id,
    )
    outputs = model(input_ids=full_ids, attention_mask=full_mask)
    logits = outputs.logits[:, :-1, :]
    targets = full_ids[:, 1:]
    token_logprobs = F.log_softmax(logits, dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)

    response_mask = torch.zeros_like(token_logprobs, dtype=torch.float32)
    for i, (prompt_len, response_len) in enumerate(zip(generated.prompt_lengths, generated.response_lengths)):
        if response_len <= 0:
            continue
        start = prompt_len - 1
        end = start + response_len
        response_mask[i, start:end] = 1.0

    seq_logprobs = (token_logprobs * response_mask).sum(dim=-1)
    return seq_logprobs, token_logprobs, response_mask


def compute_response_entropies(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    generated: GeneratedBatch,
) -> torch.Tensor:
    with torch.no_grad():
        full_ids, full_mask = _pad_concat(
            generated.input_ids,
            generated.response_token_ids,
            generated.prompt_lengths,
            generated.response_lengths,
            tokenizer.pad_token_id,
        )
        outputs = model(input_ids=full_ids, attention_mask=full_mask)
        logits = outputs.logits[:, :-1, :]
        probs = F.softmax(logits, dim=-1)
        log_probs = F.log_softmax(logits, dim=-1)
        entropies = -(probs * log_probs).sum(dim=-1)
        token_mask = torch.zeros_like(entropies, dtype=torch.float32)
        for i, (prompt_len, response_len) in enumerate(zip(generated.prompt_lengths, generated.response_lengths)):
            if response_len <= 0:
                continue
            start = prompt_len - 1
            end = start + response_len
            token_mask[i, start:end] = 1.0
        token_count = token_mask.sum(dim=-1).clamp(min=1.0)
        return (entropies * token_mask).sum(dim=-1) / token_count


def build_turn1_prompt_text(tokenizer: PreTrainedTokenizerBase, problem: str) -> str:
    return apply_chat_template_or_fallback(
        tokenizer,
        [{"role": "user", "content": build_turn1_user_message(problem)}],
        add_generation_prompt=True,
    )


def build_turn2_prompt_text(tokenizer: PreTrainedTokenizerBase, problem: str, turn1_text: str) -> str:
    return apply_chat_template_or_fallback(
        tokenizer,
        build_turn2_messages(problem, turn1_text),
        add_generation_prompt=True,
    )


def build_multi_attempt_prompt_text(
    tokenizer: PreTrainedTokenizerBase,
    problem: str,
    prior_attempt_texts: list[str],
) -> str:
    return apply_chat_template_or_fallback(
        tokenizer,
        build_multi_attempt_messages(problem, prior_attempt_texts),
        add_generation_prompt=True,
    )
