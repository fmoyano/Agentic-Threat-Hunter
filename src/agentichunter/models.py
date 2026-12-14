from dataclasses import dataclass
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
