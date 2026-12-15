from dataclasses import dataclass, fields
from typing import Literal, get_args

Role = Literal["system", "user", "assistant"]


@dataclass(frozen=True)
class Message:
    role: Role
    content: str

    def __post_init__(self) -> None:
        if self.role not in get_args(Role):
            raise ValueError(f"Invalid role: {self.role!r}")

        if not isinstance(self.content, str):
            raise TypeError(
                f"Expected str for content, got {type(self.content).__name__}"
            )


@dataclass(frozen=True)
class TokenUsage:
    input_tokens: int
    output_tokens: int
    thinking_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens + self.thinking_tokens

    def __post_init__(self) -> None:
        for f in fields(self):
            value = getattr(self, f.name)

            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(
                    f"Expected int for {f.name}, got {type(value).__name__}"
                )

            if value < 0:
                raise ValueError(f"{f.name} must be non-negative")


@dataclass(frozen=True)
class LLMResponse:
    message: Message
    usage: TokenUsage

    def __post_init__(self) -> None:
        if not isinstance(self.message, Message):
            raise TypeError(
                f"Expected Message for message, got {type(self.message).__name__}"
            )

        if self.message.role != "assistant":
            raise ValueError(
                f"Invalid role: expected 'assistant'; got {self.message.role!r}"
            )

        if not isinstance(self.usage, TokenUsage):
            raise TypeError(
                f"Expected TokenUsage for usage, got {type(self.usage).__name__}"
            )
