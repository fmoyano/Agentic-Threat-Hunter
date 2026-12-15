from dataclasses import FrozenInstanceError

import pytest

from agentichunter.models import LLMResponse, Message, Role, TokenUsage


# --------- Message Tests --------------
@pytest.mark.parametrize("role", ["system", "user", "assistant"])
def test_message_valid_role(role: Role) -> None:
    m = Message(role, "hi")
    assert m.role == role


@pytest.mark.parametrize("role", ["invalid", None])
def test_message_invalid_role(role: str | None) -> None:
    with pytest.raises(ValueError):
        Message(role, "hi")


@pytest.mark.parametrize("content", [1, None])
def test_message_invalid_content_type(content: int | None) -> None:
    with pytest.raises(TypeError):
        Message("system", content)


def test_message_is_immutable() -> None:
    m = Message("system", "hi")
    with pytest.raises(FrozenInstanceError):
        m.role = "assistant"


def test_message_empty_content() -> None:
    m = Message("system", "")
    assert m.content == ""


# --------- TokenUsage tests --------------
TOKEN_FIELDS = ("input_tokens", "output_tokens", "thinking_tokens")


def test_token_usage_2_valid_arguments() -> None:
    usage = TokenUsage(input_tokens=10, output_tokens=20)
    assert usage.input_tokens == 10
    assert usage.output_tokens == 20
    assert usage.thinking_tokens == 0


def test_token_usage_3_valid_arguments() -> None:
    usage = TokenUsage(input_tokens=10, output_tokens=20, thinking_tokens=100)
    assert usage.input_tokens == 10
    assert usage.output_tokens == 20
    assert usage.thinking_tokens == 100


def test_token_usage_zero_is_valid() -> None:
    usage = TokenUsage(input_tokens=0, output_tokens=0, thinking_tokens=0)
    assert usage.input_tokens == 0
    assert usage.output_tokens == 0
    assert usage.thinking_tokens == 0


def test_token_usage_total_tokens() -> None:
    usage = TokenUsage(input_tokens=10, output_tokens=20, thinking_tokens=100)
    assert usage.total_tokens == 130


@pytest.mark.parametrize("field_name", TOKEN_FIELDS)
@pytest.mark.parametrize("field_invalid_value", [-1, -100])
def test_token_usage_invalid_negative_tokens(
    field_name: str, field_invalid_value: int
) -> None:
    fields_dict = {"input_tokens": 0, "output_tokens": 0, "thinking_tokens": 0}
    fields_dict[field_name] = field_invalid_value
    with pytest.raises(ValueError, match=field_name):
        TokenUsage(**fields_dict)


@pytest.mark.parametrize("field_name", TOKEN_FIELDS)
@pytest.mark.parametrize("field_invalid_value", [None, "hi", 3.15, True, False])
def test_token_usage_invalid_tokens_type(
    field_name: str, field_invalid_value: object
) -> None:
    fields_dict = {"input_tokens": 0, "output_tokens": 0, "thinking_tokens": 0}
    fields_dict[field_name] = field_invalid_value
    with pytest.raises(
        TypeError,
        match=rf"{field_name}.*{type(field_invalid_value).__name__}",
    ):
        TokenUsage(**fields_dict)


def test_token_usage_is_immutable() -> None:
    usage = TokenUsage(input_tokens=10, output_tokens=20, thinking_tokens=100)
    with pytest.raises(FrozenInstanceError):
        usage.input_tokens = 5


# --------- LLMResponse tests --------------
def test_llmresponse_valid() -> None:
    response = LLMResponse(Message("assistant", "hi"), TokenUsage(10, 20, 30))
    assert response.message.role == "assistant"
    assert response.message.content == "hi"
    assert response.usage.input_tokens == 10
    assert response.usage.output_tokens == 20
    assert response.usage.thinking_tokens == 30


@pytest.mark.parametrize("role", ["system", "user"])
def test_llmresponse_invalid_role(role: Role) -> None:
    with pytest.raises(ValueError):
        LLMResponse(Message(role, "hi"), TokenUsage(10, 20, 30))


@pytest.mark.parametrize("message", ["hi", True, 1, 1.0])
def test_llmresponse_invalid_message_type(message: object) -> None:
    with pytest.raises(TypeError):
        LLMResponse(message, TokenUsage(10, 20, 30))


@pytest.mark.parametrize("token_usage", ["hi", True, 1, 1.0])
def test_llmresponse_invalid_token_usage_type(token_usage: object) -> None:
    with pytest.raises(TypeError):
        LLMResponse(Message("assistant", "hi"), token_usage)


def test_llmresponse_is_immutable() -> None:
    response = LLMResponse(Message("assistant", "hi"), TokenUsage(10, 20, 30))
    with pytest.raises(FrozenInstanceError):
        response.message = Message("assistant", "bye")
