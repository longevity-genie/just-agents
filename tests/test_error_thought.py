import json
import warnings
from typing import Any, Optional, Union
from unittest.mock import MagicMock

from just_agents.patterns.interfaces.IThinkingAgent import (
    ErrorThought,
    IThinkingAgent,
    IThought,
    _extract_error_json,
)


class _DummyThought(IThought):
    def is_final(self) -> bool:
        return True


class _FailingThinkingAgent(IThinkingAgent[str, str, str, _DummyThought]):
    shortname: str = "failing_dummy"

    def __init__(self, error: Exception):
        self._error = error

    def query(self, query_input: str, **kwargs) -> Optional[str]:
        raise NotImplementedError

    def stream(self, query_input: str):
        raise NotImplementedError

    def query_structural(
        self,
        query_input: str,
        parser: Any = None,
        response_format: Optional[str] = None,
        **kwargs,
    ) -> Union[dict, Any]:
        raise NotImplementedError

    def thought_query(self, response: str, **kwargs) -> _DummyThought:
        raise self._error


def test_error_thought_extracts_json_from_litellm_message():
    raw_msg = (
        "litellm.RateLimitError: RateLimitError: GroqException - "
        '{"error":{"message":"Rate limit reached for model `llama-3.3-70b-versatile` '
        'in organization `org_01jxdw7hbgfqpvqrrrpr4z5frx`","type":"tokens",'
        '"code":"rate_limit_exceeded"}}\n'
    )
    agent = _FailingThinkingAgent(RuntimeError(raw_msg))

    final, chain = agent.think("hello")

    assert isinstance(final, ErrorThought)
    assert final.is_final() is True
    assert chain == []
    assert final.content == f"Error during thought_query at step 1: {raw_msg}"
    assert final.error_json == {
        "error": {
            "message": (
                "Rate limit reached for model `llama-3.3-70b-versatile` "
                "in organization `org_01jxdw7hbgfqpvqrrrpr4z5frx`"
            ),
            "type": "tokens",
            "code": "rate_limit_exceeded",
        }
    }


def test_error_thought_extracts_json_from_body_dict():
    err = RuntimeError("API failure")
    err.body = {"error": {"code": "invalid_request", "message": "Bad input"}}  # type: ignore[attr-defined]
    agent = _FailingThinkingAgent(err)

    final, _ = agent.think("hello")

    assert isinstance(final, ErrorThought)
    assert final.error_json == {"error": {"code": "invalid_request", "message": "Bad input"}}


def test_error_thought_extracts_json_from_body_str_and_falls_back_on_non_json():
    err_json = RuntimeError("API failure")
    err_json.body = '{"error": "string payload"}'  # type: ignore[attr-defined]
    assert _extract_error_json(err_json) == {"error": "string payload"}

    err_plain = RuntimeError('fallback {"detail": "from message"}')
    err_plain.body = "not json at all"  # type: ignore[attr-defined]
    assert _extract_error_json(err_plain) == {"detail": "from message"}


def test_error_thought_extracts_json_from_body_bytes_with_invalid_utf8():
    err = RuntimeError("API failure")
    err.body = b'\xff{"error": "bytes payload"}'  # type: ignore[attr-defined]

    assert _extract_error_json(err) == {"error": "bytes payload"}


def test_error_thought_empty_body_falls_through():
    err = RuntimeError('fallback {"error": "from msg"}')
    err.body = {}  # type: ignore[attr-defined]

    assert _extract_error_json(err) == {"error": "from msg"}


def test_error_thought_extracts_json_from_response_json_method():
    response = MagicMock()
    response.json.return_value = {"error": "unauthorized"}
    err = RuntimeError("HTTP 401")
    err.response = response  # type: ignore[attr-defined]

    assert _extract_error_json(err) == {"error": "unauthorized"}


def test_error_thought_falls_back_to_response_text_when_json_method_fails_or_scalar():
    response = MagicMock()
    response.json.side_effect = ValueError("not directly json")
    response.text = 'prefix {"error": "from text"} suffix'
    err = RuntimeError("HTTP 500")
    err.response = response  # type: ignore[attr-defined]

    assert _extract_error_json(err) == {"error": "from text"}

    response_scalar = MagicMock()
    response_scalar.json.return_value = "ok"
    response_scalar.text = 'prefix {"error": "from text scalar"} suffix'
    err_scalar = RuntimeError("HTTP 500")
    err_scalar.response = response_scalar  # type: ignore[attr-defined]

    assert _extract_error_json(err_scalar) == {"error": "from text scalar"}


def test_error_thought_skips_async_response_json_without_warning():
    class _AsyncResponse:
        text = 'payload {"error": "sync fallback"}'

        async def json(self):
            return {"error": "should not be awaited"}

    err = RuntimeError("async response error")
    err.response = _AsyncResponse()  # type: ignore[attr-defined]

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = _extract_error_json(err)

    assert result == {"error": "sync fallback"}
    assert not any("never awaited" in str(w.message) for w in caught)


def test_error_thought_skips_invalid_braces_and_finds_valid_json():
    err = RuntimeError('context {not json} followed by {"detail": "found"}')

    assert _extract_error_json(err) == {"detail": "found"}


def test_error_thought_skips_bracketed_scalars_before_real_json_object():
    err_code = RuntimeError('Error [429]: {"error": {"code": "rate_limit_exceeded"}}')
    assert _extract_error_json(err_code) == {"error": {"code": "rate_limit_exceeded"}}

    err_list = RuntimeError('[1, 2] prefix {"detail": "found"}')
    assert _extract_error_json(err_list) == {"detail": "found"}


def test_error_thought_returns_first_of_multiple_json_objects():
    err = RuntimeError('{"a": 1} {"b": 2}')

    assert _extract_error_json(err) == {"a": 1}


def test_error_thought_extracts_json_array_when_no_object_present():
    err = RuntimeError('API error [step 1]: [{"code": "err1"}]')

    assert _extract_error_json(err) == [{"code": "err1"}]


def test_error_thought_walks_chained_exceptions():
    cause = RuntimeError("upstream")
    cause.body = {"error": {"code": "root_cause"}}  # type: ignore[attr-defined]
    try:
        try:
            raise cause
        except RuntimeError as exc:
            raise RuntimeError("wrapped error without json") from exc
    except RuntimeError as wrapped:
        assert _extract_error_json(wrapped) == {"error": {"code": "root_cause"}}


def test_error_thought_returns_none_for_plain_error():
    agent = _FailingThinkingAgent(RuntimeError("something went wrong"))

    final, _ = agent.think("hello")

    assert isinstance(final, ErrorThought)
    assert final.content == "Error during thought_query at step 1: something went wrong"
    assert final.error_json is None


def test_error_thought_backwards_compatible_and_pydantic_roundtrip():
    thought = ErrorThought(content="manual error")
    assert thought.content == "manual error"
    assert thought.error_json is None
    assert thought.is_final() is True
    assert thought.model_dump() == {"content": "manual error", "error_json": None}
    assert json.loads(thought.model_dump_json()) == {
        "content": "manual error",
        "error_json": None,
    }

    with_json = ErrorThought(content="err", error_json={"code": 429})
    assert json.loads(with_json.model_dump_json()) == {
        "content": "err",
        "error_json": {"code": 429},
    }
    assert callable(with_json.json)
