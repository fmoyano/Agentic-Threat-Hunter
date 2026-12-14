from collections.abc import Iterator

from agentichunter.models import Message


class Conversation:
    def __init__(self) -> None:
        self._messages: list[Message] = []

    def add_message(self, message: Message) -> None:
        if not isinstance(message, Message):
            raise TypeError(
                f"Expected Message for message, got {type(message).__name__}"
            )

        self._messages.append(message)

    @property
    def messages(self) -> tuple[Message, ...]:
        return tuple(self._messages)

    def clear(self) -> None:
        self._messages.clear()

    def __len__(self) -> int:
        return len(self._messages)

    def __iter__(self) -> Iterator[Message]:
        return iter(self._messages)


c = Conversation()
c.add_message(Message("system", "hola"))
c.add_message(Message("system", "adios"))
c.add_message(Message("system", "holaOtraVez"))

for m in c:
    print(m.role, m.content)
