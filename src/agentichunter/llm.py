from typing import Protocol
from collections.abc import Sequence

class LLMClient(Protocol):
    def generate(self):