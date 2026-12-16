import pytest

from agentichunter.conversation import Conversation
from agentichunter.models import Message


def test_new_conversation_is_empty() -> None:
    c = Conversation()
    assert len(c) == 0
    assert c.messages == ()


@pytest.fixture
def conversation() -> Conversation:
    c = Conversation()
    c.add_message(Message("user", "hi"))
    c.add_message(Message("assistant", "hi back"))
    return c


def test_add_message(conversation: Conversation) -> None:
    previous_len = len(conversation)
    conversation.add_message(Message("assistant", "what?"))
    assert conversation.messages[-1] == Message("assistant", "what?")
    assert len(conversation) == previous_len + 1


def test_message_order(conversation: Conversation) -> None:
    assert conversation.messages == (
        Message("user", "hi"),
        Message("assistant", "hi back"),
    )


def test_invalid_message(conversation: Conversation) -> None:
    with pytest.raises(TypeError):
        conversation.add_message("hello")

    assert conversation.messages == (
        Message("user", "hi"),
        Message("assistant", "hi back"),
    )


def test_clear(conversation: Conversation) -> None:
    conversation.clear()
    assert len(conversation) == 0
    assert conversation.messages == ()


def test_independent_conversations(conversation: Conversation) -> None:
    c2 = Conversation()
    c2.add_message(Message("assistant", "what?"))
    conversation.clear()
    assert len(c2) == 1
    assert c2.messages == (Message("assistant", "what?"),)


def test_messages_snapshot(conversation: Conversation) -> None:
    messages = conversation.messages
    conversation.add_message(Message("user", "another message"))
    assert len(messages) == 2
    assert messages == (Message("user", "hi"), Message("assistant", "hi back"))
    assert len(conversation) == 3


def test_iteration(conversation: Conversation) -> None:
    assert tuple(conversation) == conversation.messages


def test_independent_iterators(conversation: Conversation) -> None:
    iter1 = iter(conversation)
    iter2 = iter(conversation)

    next(iter1)
    m1 = next(iter1)
    assert m1.role == "assistant"
    assert m1.content == "hi back"

    m2 = next(iter2)
    assert m2.role == "user"
    assert m2.content == "hi"
