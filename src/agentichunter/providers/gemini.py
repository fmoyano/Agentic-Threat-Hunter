from collections.abc import Sequence
from typing import assert_never, final, override

from google.genai import Client, types

from agentichunter.exceptions import LLMResponseError
from agentichunter.llm import LLMClient
from agentichunter.models import LLMResponse, Message, TokenUsage


class GeminiResponseError(LLMResponseError):
    pass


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


def _convert_response(response: types.GenerateContentResponse) -> LLMResponse:

    text = response.text
    if not text or text.isspace():
        raise GeminiResponseError("Text is None or empty")

    message = Message(role="assistant", content=text)

    reported_usage = response.usage_metadata
    if reported_usage is None:
        raise GeminiResponseError("usage_metadata is None")

    if reported_usage.prompt_token_count is None:
        raise GeminiResponseError("prompt_token_count is None")

    if reported_usage.candidates_token_count is None:
        raise GeminiResponseError("candidates_token_count is None")

    input_tokens = reported_usage.prompt_token_count
    output_tokens = reported_usage.candidates_token_count
    thinking_tokens = reported_usage.thoughts_token_count or 0

    token_usage = TokenUsage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        thinking_tokens=thinking_tokens,
    )

    return LLMResponse(message, token_usage)


@final
class GeminiClient(LLMClient):
    def __init__(self, client: Client, model: str) -> None:
        self._client = client
        self._model = model

    @override
    def generate(
        self, messages: Sequence[Message], *, system_prompt: str | None = None
    ) -> LLMResponse:

        contents = _convert_messages(messages)

        config = types.GenerateContentConfig(system_instruction=system_prompt)
        response = self._client.models.generate_content(
            model=self._model, contents=contents, config=config
        )

        return _convert_response(response)
