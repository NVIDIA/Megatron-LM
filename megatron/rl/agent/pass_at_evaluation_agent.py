# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import asyncio
import logging
from abc import ABC, abstractmethod
from typing import Any

import numpy as np
from pydantic import Field, PrivateAttr

from .. import GenericGenerationArgs
from ..inference import LLMChatMessage
from .api import EvaluationAgent, EvaluationRequest, EvaluationResponse, RewardEvaluationResult

logger = logging.getLogger(__name__)


def pass_at_k(n_samples: int, n_correct: int, k: int) -> float:
    """Lower variance estimator of pass@k."""
    assert n_samples >= 0, "n_samples should be non-negative"
    assert n_correct >= 0, "n_correct should be non-negative"
    assert k <= n_samples, "k should be less than or equal to n_samples"

    if n_samples - n_correct < k:
        return 1.0

    return 1.0 - np.prod(1.0 - k / np.arange(n_samples - n_correct + 1, n_samples + 1))


class PassAtEvaluationResult(RewardEvaluationResult):
    pass_at: dict[int, float]
    response: list[str | LLMChatMessage]
    reward: list[float]
    greedy_response: str | LLMChatMessage | None
    greedy_reward: float | None
    failed_samples: int = 0


@EvaluationResponse.register_subclass
class PassAtEvaluationResponse(EvaluationResponse[PassAtEvaluationResult]):
    type_name: str = 'PassAtEvaluationResponse'

    def metrics(self):
        metrics = {}
        if self.results:
            pass_at_k_keys = dict.fromkeys(k for el in self.results for k in el.pass_at)
            for k in pass_at_k_keys:
                metrics[f"pass_at_{k}"] = [el.pass_at[k] for el in self.results if k in el.pass_at]
            rewards = [el.greedy_reward for el in self.results if el.greedy_reward is not None]
            if rewards:
                metrics["greedy_reward"] = rewards
            metrics["failed_samples"] = [el.failed_samples for el in self.results]
        return metrics


class PassAtEvaluationAgent(EvaluationAgent, ABC):

    max_k: int = Field(default=32, ge=1)
    # Evaluation episodes (sampled and greedy) in flight at once; None means no cap.
    max_concurrent_eval_episodes: int | None = Field(default=None, ge=1)
    _episode_slots: tuple[asyncio.AbstractEventLoop, asyncio.Semaphore] | None = PrivateAttr(None)

    @abstractmethod
    async def _evaluation(
        self, prompt: Any, golden: dict | None, request: EvaluationRequest
    ) -> EvaluationResponse[RewardEvaluationResult]: ...

    async def _capped_evaluation(self, prompt, golden, request):
        if self.max_concurrent_eval_episodes is None:
            return await self._evaluation(prompt, golden, request)
        # A semaphore binds to one event loop; each loop gets its own.
        loop = asyncio.get_running_loop()
        if self._episode_slots is None or self._episode_slots[0] is not loop:
            self._episode_slots = (loop, asyncio.Semaphore(self.max_concurrent_eval_episodes))
        async with self._episode_slots[1]:
            return await self._evaluation(prompt, golden, request)

    def _log_failed_episode(self, golden, kind, error):
        logger.warning(
            "%s[%s]: %s evaluation episode failed and is not scored: problem_id=%s: %s: %s",
            type(self).__name__,
            self.env_id,
            kind,
            golden["problem_id"] if golden and "problem_id" in golden else None,
            type(error).__name__,
            error,
        )

    async def evaluation(
        self, prompt: Any, golden: dict | None, request: EvaluationRequest
    ) -> PassAtEvaluationResponse:

        evaluations = [self._capped_evaluation(prompt, golden, request) for _ in range(self.max_k)]
        # Every sample finishes before a failure is handled: none is left running unawaited.
        responses = await asyncio.gather(*evaluations, return_exceptions=True)
        failures = [response for response in responses if isinstance(response, BaseException)]
        responses = [response for response in responses if not isinstance(response, BaseException)]
        for failure in failures:
            if not isinstance(failure, Exception):
                raise failure
            self._log_failed_episode(golden, "sampled", failure)
        if not responses:
            raise failures[0]

        rewards = [
            result.reward for result in sum([response.results for response in responses], [])
        ]
        response_texts = [
            result.response for result in sum([response.results for response in responses], [])
        ]

        # Count number of passing solutions (reward == 1.0)
        pass_count = sum(1 for reward in rewards if reward == 1.0)
        total_count = len(rewards)

        # Calculate pass@N for different N values
        pass_at = {
            k: pass_at_k(total_count, pass_count, k)
            for k in [1, self.max_k]  # You can adjust these values as needed
            if k <= total_count
        }

        greedy_generation_args = request.generation_args.add(
            GenericGenerationArgs(top_k=1, temperature=0.0, top_p=0.0)
        )
        greedy_request = request.model_copy(update={'generation_args': greedy_generation_args})
        try:
            greedy_responses = await self._capped_evaluation(prompt, golden, greedy_request)
        except Exception as e:
            self._log_failed_episode(golden, "greedy", e)
            greedy_responses = None
        assert (
            greedy_responses is None or len(greedy_responses.results) == 1
        ), "Evaluation only requested a single response but got multiple responses"
        greedy_response = None if greedy_responses is None else greedy_responses.results[0]
        result = PassAtEvaluationResult(
            prompt=(responses[0].results[0] if greedy_response is None else greedy_response).prompt,
            problem_id=golden['problem_id'] if golden and 'problem_id' in golden else None,
            pass_at=pass_at,
            response=response_texts,
            reward=rewards,
            greedy_response=None if greedy_response is None else greedy_response.response,
            greedy_reward=None if greedy_response is None else greedy_response.reward,
            failed_samples=len(failures),
        )
        return PassAtEvaluationResponse(results=[result], env_id=self.env_id)
