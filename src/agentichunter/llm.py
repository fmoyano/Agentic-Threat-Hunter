from collections.abc import Sequence
from typing import Protocol

from agentichunter.models import LLMResponse, Message


class LLMClient(Protocol):
    def generate(
        self, messages: Sequence[Message], *, system_prompt: str | None = None
    ) -> LLMResponse: ...
