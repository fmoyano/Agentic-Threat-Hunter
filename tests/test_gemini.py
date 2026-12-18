from typing import Final

import pytest
from google.genai import types

from agentichunter.conversation import Conversation
from agentichunter.exceptions import LLMResponseError
from agentichunter.models import LLMResponse, Message, Role, TokenUsage
from agentichunter.providers.gemini import (
    GeminiResponseError,
    _convert_messages,
    _convert_response,
)


def test_convert_message_empty() -> None:
    assert _convert_messages([]) == []


@pytest.mark.parametrize(
    ("role", "expected_role"), [("user", "user"), ("assistant", "model")]
)
def test_convert_messages_role(role: Role, expected_role: str) -> None:
    m = [Message(role=role, content="hi")]
    contents = _convert_messages(m)

    assert len(contents) == 1
    assert contents[0].parts is not None
    assert len(contents[0].parts) == 1
    assert contents[0].parts[0].text == "hi"
    assert contents[0].role == expected_role


def test_convert_messages_preserves_order() -> None:
    conver = Conversation()
    conver.add_message(Message("user", "hi"))
    conver.add_message(Message("assistant", "hi back"))
    conver.add_message(Message("user", "how are you?"))

    contents = _convert_messages(conver.messages)

    expected_texts = ["hi", "hi back", "how are you?"]
    expected_roles = ["user", "model", "user"]

    assert len(contents) == 3

    for content, text, role in zip(
        contents, expected_texts, expected_roles, strict=True
    ):
        assert content.parts is not None
        assert len(content.parts) == 1
        assert content.parts[0].text == text
        assert content.role == role


DEFAULT_TEXT: Final = "Suspicious activity detected"
DEFAULT_INPUT_TOKENS: Final = 100
DEFAULT_OUTPUT_TOKENS: Final = 50
DEFAULT_THINKING_TOKENS: Final = 20


def _make_gemini_response(
    *,
    text: str | None = DEFAULT_TEXT,
    usage_missing: bool = False,
    input_tokens: int | None = DEFAULT_INPUT_TOKENS,
    output_tokens: int | None = DEFAULT_OUTPUT_TOKENS,
    thinking_tokens: int | None = DEFAULT_THINKING_TOKENS,
) -> types.GenerateContentResponse:

    usage_metadata = None
    if not usage_missing:
        usage_metadata = types.GenerateContentResponseUsageMetadata(
            prompt_token_count=input_tokens,
            candidates_token_count=output_tokens,
            thoughts_token_count=thinking_tokens,
        )

    candidates = None
    if text is not None:
        part = types.Part.from_text(text=text)
        content = types.ModelContent(parts=[part])
        candidates = [types.Candidate(content=content)]

    return types.GenerateContentResponse(
        candidates=candidates, usage_metadata=usage_metadata
    )


def test_convert_response_valid() -> None:

    gemini_response = _make_gemini_response()

    llmresponse = _convert_response(gemini_response)
    expected_response = LLMResponse(
        message=Message("assistant", DEFAULT_TEXT),
        usage=TokenUsage(
            DEFAULT_INPUT_TOKENS, DEFAULT_OUTPUT_TOKENS, DEFAULT_THINKING_TOKENS
        ),
    )

    assert llmresponse == expected_response


def test_convert_response_preserves_whitespace() -> None:

    gemini_response = _make_gemini_response(
        text="\n    Suspicious activity detected.\n"
    )

    llmresponse = _convert_response(gemini_response)
    expected_response = LLMResponse(
        message=Message("assistant", "\n    Suspicious activity detected.\n"),
        usage=TokenUsage(
            DEFAULT_INPUT_TOKENS, DEFAULT_OUTPUT_TOKENS, DEFAULT_THINKING_TOKENS
        ),
    )

    assert llmresponse == expected_response


def test_convert_response_missing_thinking_tokens() -> None:

    gemini_response = _make_gemini_response(thinking_tokens=None)

    llmresponse = _convert_response(gemini_response)
    expected_response = LLMResponse(
        message=Message("assistant", DEFAULT_TEXT),
        usage=TokenUsage(DEFAULT_INPUT_TOKENS, DEFAULT_OUTPUT_TOKENS, 0),
    )

    assert llmresponse == expected_response


@pytest.mark.parametrize("text", [None, "", "   "])
def test_convert_response_invalid_text(text: str | None) -> None:

    gemini_response = _make_gemini_response(text=text)

    with pytest.raises(GeminiResponseError, match="Text"):
        _convert_response(gemini_response)


def test_convert_response_missing_usage() -> None:

    gemini_response = _make_gemini_response(usage_missing=True)

    with pytest.raises(GeminiResponseError, match="usage_metadata"):
        _convert_response(gemini_response)


def test_convert_response_missing_input_tokens() -> None:

    gemini_response = _make_gemini_response(input_tokens=None)

    with pytest.raises(GeminiResponseError, match="prompt_token_count"):
        _convert_response(gemini_response)


def test_convert_response_missing_output_tokens() -> None:

    gemini_response = _make_gemini_response(output_tokens=None)

    with pytest.raises(GeminiResponseError, match="candidates_token_count"):
        _convert_response(gemini_response)


@pytest.mark.parametrize("thinking_tokens", [DEFAULT_THINKING_TOKENS, 0])
def test_convert_response_zero_tokens(thinking_tokens: int) -> None:

    gemini_response = _make_gemini_response(
        input_tokens=0, output_tokens=0, thinking_tokens=thinking_tokens
    )

    llmresponse = _convert_response(gemini_response)
    expected_response = LLMResponse(
        message=Message("assistant", DEFAULT_TEXT),
        usage=TokenUsage(0, 0, thinking_tokens),
    )

    assert llmresponse == expected_response


def test_convert_response_error_capture_LLMResponseError() -> None:

    gemini_response = _make_gemini_response(output_tokens=None)

    with pytest.raises(LLMResponseError, match="candidates_token_count"):
        _convert_response(gemini_response)
