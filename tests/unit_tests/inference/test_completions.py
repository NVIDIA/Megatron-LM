# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""HTTP-level tests for /v1/completions, plus the payload-stager plumbing both endpoints share.

The handler runs under Quart's test client against the fake inference client from
test_endpoints_common.py, which also pins the behavior the two endpoints share; chat-only
behavior is pinned in test_chat_completions.py.
"""

import asyncio
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

pytest.importorskip("quart")

from megatron.core.inference.text_generation_server.dynamic_text_gen_server.endpoints.common import (
    build_response,
    unwrap_batch,
    validate_offload_params,
)
from tests.unit_tests.inference.test_endpoints_common import (
    BODIES,
    CHAT_PATH,
    COMPLETIONS_BODY,
    COMPLETIONS_PATH,
    NOT_A_NUMBER_ERROR,
    NOT_AN_INT_ERROR,
    PATHS,
    ReplyingClient,
    Tokenizer,
    build_app,
    build_streaming_app,
    completed_reply,
    sse_payloads,
)

pytestmark = [pytest.mark.internal]


# --- stage metadata ---------------------------------------------------------


@pytest.mark.asyncio
@PATHS
async def test_stage_metadata_is_surfaced_at_the_top_level(path):
    """An offloaded reply strips the log probs but hands the client the stager's handle."""
    client = ReplyingClient(
        [
            completed_reply(
                "req-0",
                [10, 11],
                [12, 13],
                payload_offloaded=True,
                payload_stage_metadata={"store_key": "abc"},
            )
        ]
    )
    app = build_app(path, client)

    response = await app.test_client().post(
        path,
        json={
            **BODIES[path],
            "logprobs": 1,
            "return_tokenized_data": True,
            "return_raw_text": True,
        },
    )

    assert response.status_code == 200, await response.get_data(as_text=True)
    payload = await response.get_json()
    assert payload["store_key"] == "abc"
    assert payload["id"] == "req-0"
    choice = payload["choices"][0]
    assert choice["logprobs"] is None
    message = choice.get("message", choice)
    assert "generation_log_probs" not in message
    if path == CHAT_PATH:
        # The token echo fields travel with the offloaded payload, not the reply.
        assert set(message) == {"role", "content"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("second_metadata", "expected_status"),
    [
        # Every prompt in a batch goes through the same stager; identical values merge once.
        pytest.param({"store_key": "abc"}, 200, id="identical-values-merge"),
        # Quart turns the handler's ValueError into a 500; the message itself is pinned on
        # unwrap_batch below.
        pytest.param({"store_key": "xyz"}, 500, id="conflicting-values-fail"),
    ],
)
async def test_completions_batch_merges_stage_metadata(second_metadata, expected_status):
    client = ReplyingClient(
        [
            completed_reply("req-0", [10, 11], [12], payload_stage_metadata={"store_key": "abc"}),
            completed_reply("req-1", [10, 11], [13], payload_stage_metadata=second_metadata),
        ]
    )
    app = build_app(COMPLETIONS_PATH, client)

    response = await app.test_client().post(COMPLETIONS_PATH, json={"prompt": ["a", "b"]})

    assert response.status_code == expected_status
    if expected_status == 200:
        payload = await response.get_json()
        assert payload["store_key"] == "abc"
        assert len(payload["choices"]) == 2


def test_unwrap_batch_merges_identical_stage_metadata_and_rejects_conflicts():
    batch = [
        completed_reply(f"req-{i}", [10], [11], **extra)
        for i, extra in enumerate(
            [
                {},
                {"payload_stage_metadata": None},
                {"payload_stage_metadata": {"store_key": "abc"}},
                {"payload_stage_metadata": {"store_key": "abc"}},
            ]
        )
    ]
    results, response_uid, response_metadata = unwrap_batch(batch)
    assert [result["uid"] for result in results] == ["req-0", "req-1", "req-2", "req-3"]
    assert (response_uid, response_metadata) == ("req-0", {"store_key": "abc"})

    batch.append(completed_reply("req-4", [10], [11], payload_stage_metadata={"store_key": "xyz"}))
    with pytest.raises(ValueError, match="conflicting response metadata for 'store_key'"):
        unwrap_batch(batch)


def test_build_response_refuses_to_overwrite_reserved_fields():
    with pytest.raises(ValueError, match=r"reserved fields: \['choices', 'id'\]"):
        build_response("x", "text_completion", [], {}, {"id": "y", "choices": [], "k": 1})


# --- offload_params validation ---------------------------------------------


@pytest.mark.parametrize(
    ("offload_params", "expected"),
    [
        (None, None),
        ({}, None),
        ({"store": "x", "ng_capture": {"rollout_id": "r0"}}, None),
        ("not-a-dict", "'offload_params' must be an object"),
        ([("_k", 1)], "'offload_params' must be an object"),
        (
            {"_request_prompt_preparation_error": "boom"},
            "'offload_params' keys starting with '_' are reserved: "
            "['_request_prompt_preparation_error']",
        ),
        (
            {"store": "x", "_a": 1, "_b": 2},
            "'offload_params' keys starting with '_' are reserved: ['_a', '_b']",
        ),
    ],
)
def test_validate_offload_params(offload_params, expected):
    assert validate_offload_params(offload_params) == expected


@pytest.mark.asyncio
@PATHS
@pytest.mark.parametrize(
    ("offload_params", "status", "expected_error"),
    [
        pytest.param(
            {"store": "x", "nested": {"key": [1, 2]}}, 200, None, id="forwarded-unchanged"
        ),
        pytest.param("x", 400, "'offload_params' must be an object", id="non-object"),
        pytest.param(
            {"store": "x", "_a": 1},
            400,
            "'offload_params' keys starting with '_' are reserved",
            id="reserved-key",
        ),
    ],
)
async def test_offload_params_are_validated_before_submission(
    path, offload_params, status, expected_error
):
    client = ReplyingClient()
    app = build_app(path, client)

    response = await app.test_client().post(
        path, json={**BODIES[path], "offload_params": offload_params}
    )

    assert response.status_code == status, await response.get_data(as_text=True)
    if expected_error is not None:
        assert expected_error in await response.get_data(as_text=True)
    assert client.offload_params == ([offload_params] if status == 200 else [])


# --- request validation -----------------------------------------------------


class _RaisingTokenizer(Tokenizer):
    def tokenize(self, prompt):
        raise ValueError(f"cannot tokenize {prompt!r}")


_INVALID_PROMPT_FORMAT = (
    "Invalid 'prompt' format. Must be str, list[str], list[int], or list[list[int]]"
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("body", "app_config", "status", "expected_error"),
    [
        pytest.param(None, {}, 400, "Invalid or missing JSON body", id="null-json-body"),
        pytest.param({}, {}, 400, "Missing 'prompt' field", id="missing-prompt"),
        pytest.param({"prompt": []}, {}, 400, "Missing 'prompt' field", id="empty-prompt-list"),
        pytest.param({"prompt": ""}, {}, 400, "Missing 'prompt' field", id="empty-prompt-string"),
        pytest.param(
            {"prompt": {"text": "hi"}},
            {},
            400,
            "Invalid 'prompt' type. Must be str or list",
            id="prompt-object",
        ),
        pytest.param(
            {"prompt": 42},
            {},
            400,
            "Invalid 'prompt' type. Must be str or list",
            id="prompt-wrong-type",
        ),
        pytest.param(
            {"prompt": [[1], ["a"]]}, {}, 400, _INVALID_PROMPT_FORMAT, id="prompt-ragged-token-ids"
        ),
        pytest.param({"prompt": [1.5]}, {}, 400, _INVALID_PROMPT_FORMAT, id="prompt-floats"),
        pytest.param({"prompt": ["a", 1]}, {}, 400, _INVALID_PROMPT_FORMAT, id="prompt-mixed-list"),
        # A tokenizer ValueError is a client error: the prompt could not be tokenized.
        pytest.param(
            {"prompt": "hello"},
            {"tokenizer": _RaisingTokenizer()},
            400,
            "cannot tokenize 'hello'",
            id="tokenizer-error",
        ),
        # A sampling field of the wrong type is a client error, whether the conversion raises
        # ValueError or TypeError.
        pytest.param(
            {"prompt": "hello", "temperature": "hot"},
            {},
            400,
            NOT_A_NUMBER_ERROR,
            id="temperature-not-a-number",
        ),
        pytest.param(
            {"prompt": "hello", "logprobs": "many"},
            {},
            400,
            "Invalid sampling parameter: invalid literal for int() with base 10: 'many'",
            id="logprobs-not-an-int",
        ),
        pytest.param(
            {"prompt": "hello", "max_tokens": "lots"},
            {},
            400,
            "Invalid sampling parameter: invalid literal for int() with base 10: 'lots'",
            id="max-tokens-not-an-int",
        ),
        pytest.param({"prompt": "hello", "top_k": [1]}, {}, 400, NOT_AN_INT_ERROR, id="top-k-list"),
    ],
)
async def test_malformed_completions_requests_are_rejected_before_submission(
    body, app_config, status, expected_error
):
    client = ReplyingClient([])
    app = build_app(COMPLETIONS_PATH, client, **app_config)
    # `json=None` sends no body at all; a JSON null needs to go over the wire as text.
    request = (
        {"json": body}
        if body is not None
        else {"data": "null", "headers": {"Content-Type": "application/json"}}
    )

    response = await app.test_client().post(COMPLETIONS_PATH, **request)

    assert response.status_code == status
    if expected_error is not None:
        assert await response.get_data(as_text=True) == expected_error
    assert client.prompt_tokens == []  # nothing reached the engine


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("prompt", "expected_prompt_tokens", "expected_texts"),
    [
        pytest.param("hello", [[10, 11]], ["hello<12><13>"], id="string"),
        pytest.param(
            ["a", "b"], [[10, 11], [10, 11]], ["a<12><13>", "b<12><13>"], id="list-of-strings"
        ),
        pytest.param([5, 6], [[5, 6]], ["<5><6><12><13>"], id="token-ids"),
        pytest.param(
            [[5], [6, 7]], [[5], [6, 7]], ["<5><12><13>", "<6><7><12><13>"], id="list-of-token-ids"
        ),
    ],
)
async def test_completions_prompt_variants_are_tokenized_and_echoed(
    prompt, expected_prompt_tokens, expected_texts
):
    client = ReplyingClient()
    app = build_app(COMPLETIONS_PATH, client)

    response = await app.test_client().post(COMPLETIONS_PATH, json={"prompt": prompt, "echo": True})

    assert response.status_code == 200, await response.get_data(as_text=True)
    assert client.prompt_tokens == expected_prompt_tokens
    payload = await response.get_json()
    assert [choice["text"] for choice in payload["choices"]] == expected_texts


# --- prompt tokenization off the event loop -----------------------------------

# How long the gated tokenizer holds the prompt before giving up on the test releasing it.
_TOKENIZE_GATE_S = 5.0


class _GatedTokenizer(Tokenizer):
    """Holds the first (prompt) call until the test releases it, as a long prompt holds the real
    tokenizer. ``released_in_time`` says whether the release came while the call still waited."""

    def __init__(self) -> None:
        self.entered = threading.Event()
        self.release = threading.Event()
        self.released_in_time = None

    def _hold(self):
        if not self.entered.is_set():
            self.entered.set()
            self.released_in_time = self.release.wait(timeout=_TOKENIZE_GATE_S)

    def tokenize(self, prompt):
        self._hold()
        return super().tokenize(prompt)

    def detokenize(self, token_ids, **kwargs):
        self._hold()
        return super().detokenize(token_ids, **kwargs)


class _ThreadRecordingTokenizer(Tokenizer):
    """Tokenizes every prompt to ``prompt_tokens``, recording the thread each call ran on."""

    def __init__(self, prompt_tokens) -> None:
        self.prompt_tokens = list(prompt_tokens)
        self.threads = []

    def tokenize(self, prompt):
        del prompt
        self.threads.append(threading.current_thread().name)
        return list(self.prompt_tokens)


@pytest.mark.asyncio
@pytest.mark.parametrize("prompt", ["hello", [5, 6]], ids=["text", "token-ids"])
async def test_prompt_tokenization_does_not_block_the_event_loop(prompt):
    """While a prompt is tokenized (or token ids detokenized), the replica's loop keeps running.

    Tokenizing is O(prompt) and request bodies may be up to 1 GiB, so on the loop one long prompt
    stalled every stream, reply and request the replica owns. Here the loop is free only if this
    test can release the tokenizer while it is still holding the prompt.
    """
    tokenizer = _GatedTokenizer()
    client = ReplyingClient()
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="tokenize") as executor:
        # The server's configuration. The gate is on both tokenizers so it holds the prompt
        # wherever the endpoint tokenizes it.
        app = build_app(
            COMPLETIONS_PATH,
            client,
            tokenizer=tokenizer,
            tokenizer_copy=tokenizer,
            tokenize_executor=executor,
        )
        request = asyncio.create_task(
            app.test_client().post(COMPLETIONS_PATH, json={"prompt": prompt})
        )
        deadline = time.monotonic() + _TOKENIZE_GATE_S
        while not tokenizer.entered.is_set():
            assert time.monotonic() < deadline, "the prompt never reached the tokenizer"
            await asyncio.sleep(0.01)
        tokenizer.release.set()
        response = await request

    assert response.status_code == 200, await response.get_data(as_text=True)
    assert tokenizer.released_in_time, "the event loop was blocked while the prompt was tokenized"
    assert len(client.prompt_tokens) == 1


@pytest.mark.asyncio
async def test_prompt_is_tokenized_by_the_private_copy_on_the_tokenize_executor():
    """The shared tokenizer is not thread-safe, so the executor tokenizes with its own copy."""
    tokenizer_copy = _ThreadRecordingTokenizer([20, 21])
    client = ReplyingClient()
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="tokenize") as executor:
        app = build_app(
            COMPLETIONS_PATH, client, tokenizer_copy=tokenizer_copy, tokenize_executor=executor
        )
        response = await app.test_client().post(COMPLETIONS_PATH, json={"prompt": ["a", "b"]})

    assert response.status_code == 200, await response.get_data(as_text=True)
    assert client.prompt_tokens == [[20, 21], [20, 21]]
    assert len(tokenizer_copy.threads) == 2
    assert all(name.startswith("tokenize") for name in tokenizer_copy.threads)


# --- response formatting --------------------------------------------------------

_LOGPROBS_WITHOUT_ECHO = {
    "tokens": ["<12>", "<13>"],
    "token_logprobs": [-0.5, -9999.0],
    "top_logprobs": [{"<12>": -0.5}, {"<13>": -9999.0}],
    "text_offset": [0, 4],
}
_LOGPROBS_WITH_ECHO = {
    "tokens": ["<10>", "<11>", "<12>", "<13>"],
    "token_logprobs": [None, -1.0, -0.5, -9999.0],
    "top_logprobs": [None, {"<11>": -1.0}, {"<12>": -0.5}, {"<13>": -9999.0}],
    "text_offset": [0, 4, 8, 12],
}
# With the prompt scores skipped, the prompt positions are padded so the lists stay aligned.
_LOGPROBS_WITH_ECHO_UNSCORED_PROMPT = {
    **_LOGPROBS_WITH_ECHO,
    "token_logprobs": [None, None, -0.5, -9999.0],
    "top_logprobs": [None, None, {"<12>": -0.5}, {"<13>": -9999.0}],
}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("echo", "logprobs", "engine_top_n", "skip_prompt_log_probs", "expected_logprobs"),
    [
        pytest.param(False, None, True, False, None, id="plain"),
        # Non-finite values are clamped for JSON; generated token scores stay one-to-one.
        pytest.param(False, 1, True, False, _LOGPROBS_WITHOUT_ECHO, id="logprobs"),
        pytest.param(True, 1, True, False, _LOGPROBS_WITH_ECHO, id="echo-with-logprobs"),
        # logprobs=0 asks for per-token log probs only, so the engine returns no top-N to format.
        pytest.param(
            True,
            0,
            False,
            False,
            {**_LOGPROBS_WITH_ECHO, "top_logprobs": None},
            id="echo-with-logprobs-zero",
        ),
        pytest.param(
            True,
            1,
            True,
            True,
            _LOGPROBS_WITH_ECHO_UNSCORED_PROMPT,
            id="echo-with-logprobs-skipping-prompt-scores",
        ),
    ],
)
async def test_completions_response_format(
    echo, logprobs, engine_top_n, skip_prompt_log_probs, expected_logprobs, recwarn
):
    top_n = (
        {
            "generated_top_n_logprobs": [{"<12>": -0.5}, {"<13>": float("-inf")}],
            "prompt_top_n_logprobs": [{"<11>": -1.0}],
        }
        if engine_top_n
        else {}
    )
    first = completed_reply(
        "req-0",
        [10, 11],
        [12, 13],
        num_cached_tokens=2,
        routing_indices=[7, 8, 9, 6],
        generated_log_probs=[-0.5, float("-inf")],
        prompt_log_probs=[-1.0],
        **top_n,
    )
    # Hit its token limit; without prompt_length the prompt count falls back to the token ids.
    second = completed_reply(
        "req-1",
        [10, 11, 12],
        [14, 15],
        sampling_params={"num_tokens_to_generate": 2},
        num_cached_tokens=1,
    )
    del second["prompt_length"]
    if skip_prompt_log_probs:
        # The engine honored the knob and returned no prompt scores.
        del first["prompt_log_probs"], first["prompt_top_n_logprobs"]
    client = ReplyingClient([first, second])
    app = build_app(COMPLETIONS_PATH, client)
    body = {
        "prompt": ["p0", "p1"],
        "echo": echo,
        **({"logprobs": logprobs} if logprobs is not None else {}),
        **({"skip_prompt_log_probs": True} if skip_prompt_log_probs else {}),
    }

    response = await app.test_client().post(COMPLETIONS_PATH, json=body)

    assert response.status_code == 200, await response.get_data(as_text=True)
    payload = await response.get_json()
    # Without a stager there is nothing at the top level beyond the OpenAI fields.
    assert set(payload) == {"id", "object", "created", "model", "choices", "usage"}
    assert payload["id"] == "req-0"
    assert payload["object"] == "text_completion"
    assert payload["model"] == "EMPTY"
    assert isinstance(payload["created"], int)
    assert payload["usage"] == {
        "prompt_tokens": 5,
        "completion_tokens": 4,
        "total_tokens": 9,
        "prompt_tokens_details": {"cached_tokens": 3},
    }
    choice_0, choice_1 = payload["choices"]
    assert (choice_0["index"], choice_1["index"]) == (0, 1)
    assert (choice_0["text"], choice_1["text"]) == (
        ("p0<12><13>", "p1<14><15>") if echo else ("<12><13>", "<14><15>")
    )
    assert (choice_0["finish_reason"], choice_1["finish_reason"]) == ("stop", "length")
    assert choice_0["logprobs"] == expected_logprobs
    assert (choice_1["logprobs"] is None) is (logprobs is None)
    assert choice_0["generation_log_probs"] == [-0.5, -9999.0]
    assert (choice_0["prompt_token_ids"], choice_0["generation_token_ids"]) == ([10, 11], [12, 13])
    assert (choice_0["moe_topk_indices"], choice_0["prompt_moe_topk_indices"]) == (
        [7, 8, 9, 6],
        [7, 8],
    )
    assert "moe_topk_indices" not in choice_1
    assert {key: choice_0[key] for key in ("acceptance_step_lengths", "ttft", "tpot")} == {
        "acceptance_step_lengths": None,
        "ttft": None,
        "tpot": None,
    }
    # The per-prompt SamplingParams copies must not re-feed the derived, deprecated mirror field.
    assert not [w for w in recwarn if "return_prompt_top_n_logprobs" in str(w.message)]


@pytest.mark.asyncio
async def test_completions_streaming_echoes_each_prompt_first(monkeypatch):
    client = ReplyingClient()
    app = build_streaming_app(COMPLETIONS_PATH, client, monkeypatch)

    response = await app.test_client().post(
        COMPLETIONS_PATH, json={"prompt": ["a", "b"], "echo": True, "stream": True}
    )

    assert response.status_code == 200, await response.get_data(as_text=True)
    payloads, done = await sse_payloads(response)
    assert done
    texts = {0: [], 1: []}
    for payload in payloads:
        for choice in payload["choices"]:
            texts[choice["index"]].append(choice["text"])
    assert texts == {0: ["a", "<12><13>", ""], 1: ["b", "<12><13>", ""]}


@pytest.mark.asyncio
@PATHS
@pytest.mark.parametrize("payload_offloaded", [False, True])
@pytest.mark.parametrize("reason", ["stop", "length"])
async def test_engine_finish_reason_wins_at_token_budget(path, payload_offloaded, reason):
    result = completed_reply(
        "boundary",
        [10, 11],
        [12, 2],
        finish_reason=reason,
        sampling_params={"num_tokens_to_generate": 2},
        payload_offloaded=payload_offloaded,
    )
    response = (
        await build_app(path, ReplyingClient([result]))
        .test_client()
        .post(path, json={**BODIES[path], "max_tokens": 2})
    )
    assert response.status_code == 200, await response.get_data(as_text=True)
    payload = await response.get_json()
    assert payload["choices"][0]["finish_reason"] == reason


@pytest.mark.asyncio
@PATHS
async def test_stop_token_ids_reach_each_request(path):
    client = ReplyingClient([completed_reply("a", [10], [12]), completed_reply("b", [10], [12])])
    payload = {**BODIES[path], "stop_token_ids": [0, 7, 7], "ignore_eos": True}
    if path == CHAT_PATH:
        payload["n"] = 2
    else:
        payload["prompt"] = ["hello", "hello"]
    response = await build_app(path, client).test_client().post(path, json=payload)
    assert response.status_code == 200, await response.get_data(as_text=True)
    assert len(client.sampling_params) == 2
    for params in client.sampling_params:
        assert params.stop_token_ids == [0, 7]
        assert params.termination_id == -1


@pytest.mark.asyncio
@PATHS
async def test_invalid_stop_token_ids_rejected_before_submission(path):
    client = ReplyingClient([])
    response = (
        await build_app(path, client)
        .test_client()
        .post(path, json={**BODIES[path], "stop_token_ids": [-1]})
    )
    assert response.status_code == 400
    assert client.sampling_params == []
