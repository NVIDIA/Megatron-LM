# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""The sampling distribution that tests of both sampling backends compare against.

TorchSampling and FlashInferSampling are both under test, so this reference uses neither. It
computes one row's distribution in fp64 on the CPU:

* Temperature divides the logits. A temperature below GREEDY_TEMPERATURE, or top_k=1, is greedy:
  all mass on the lowest-index maximum logit.
* Top-k keeps the k largest probabilities and any tied with the k-th. A top_k of 0, or at or
  above the vocabulary, keeps every token.
* Top-p then applies to the renormalized top-k set. In descending order of probability, a token
  is kept while the mass before it is at most top_p, so the token that crosses top_p stays. A
  top_p of 0, or of 1 or more, keeps every token.

Tests should avoid rows where a top-k cutoff ties, or where the mass before a token equals
top_p exactly: backends may legitimately differ there.
"""

import torch

GREEDY_TEMPERATURE = 1.0e-6


def reference_probs(logits, temperature, top_k, top_p):
    """fp64 sampling distribution of one row of logits, on the CPU; zero outside its support."""
    x = logits.detach().double().cpu()
    if temperature < GREEDY_TEMPERATURE or top_k == 1:
        probs = torch.zeros_like(x)
        probs[torch.argmax(x)] = 1.0  # torch.argmax returns the first maximal index.
        return probs
    probs = torch.softmax(x / temperature, dim=-1)
    if 0 < top_k < x.numel():
        cutoff = torch.topk(probs, top_k).values[-1]
        probs = probs.masked_fill(probs < cutoff, 0.0)
        probs = probs / probs.sum()
    if 0.0 < top_p < 1.0:
        values, order = torch.sort(probs, descending=True, stable=True)
        keep = values.cumsum(0) - values <= top_p
        probs = torch.zeros_like(probs).index_put_((order[keep],), values[keep])
        probs = probs / probs.sum()
    return probs


def reference_log_probs(logits, temperature, top_k, top_p):
    """reference_probs as fp64 log-probabilities: -inf outside the support."""
    return reference_probs(logits, temperature, top_k, top_p).log()
