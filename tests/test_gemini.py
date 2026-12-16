import pytest

from agentichunter.conversation import Conversation
from agentichunter.models import Message, Role
from agentichunter.providers.gemini import _convert_messages


def test_convert_message_empty() -> None:
    assert _convert_messages([]) == []

@pytest.mark.parametrize(
    ("role", "expected_role"),
    [
        ("user", "user"),
        ("assistant", "model")
    ]
)
def test_convert_messages_role(role: Role, expected_role: Role) -> None:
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