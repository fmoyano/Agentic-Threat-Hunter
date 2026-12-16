from collections.abc import Sequence
from typing import assert_never, override

from google.genai import types

from agentichunter.llm import LLMClient
from agentichunter.models import LLMResponse, Message


def _convert_messages(messages: Sequence[Message]) -> list[types.Content]:

    contents: list[types.Content] = []
    
    for message in messages:
        part = types.Part.from_text(text=message.content)
        if message.role == "user":
            contents.append(types.UserContent(part))
        elif message.role == "assistant":
            contents.append(types.ModelContent(part))
        else:
            assert_never(message.role)

    return contents


class GeminiClient(LLMClient):
    @override
    def generate(self, messages: Sequence[Message], *, system_prompt: str | None = None) -> LLMResponse:
        raise NotImplementedError
