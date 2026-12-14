from dataclasses import FrozenInstanceError

import pytest

from agentichunter.models import Message, Role


@pytest.mark.parametrize("role", ["system", "user", "assistant"])
def test_message_valid_role(role: Role) -> None:
    m = Message(role, "hi")
    assert m.role == role


def test_message_invalid_role() -> None:
    with pytest.raises(ValueError):
        _ = Message("invalid", "hi")


@pytest.mark.parametrize("content", [1, None])
def test_message_invalid_content_type(content: int | None) -> None:
    with pytest.raises(TypeError):
        _ = Message("system", content)


def test_message_is_immutable() -> None:
    m = Message("system", "hi")
    with pytest.raises(FrozenInstanceError):
        m.role = "assistant"


def test_message_empty_content() -> None:
    m = Message("system", "")
    assert m.content == ""
