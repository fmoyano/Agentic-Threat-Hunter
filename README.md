# Agentic Threat Hunter

Agentic Threat Hunter is a Python project exploring how a language model can guide a security investigation. The goal is to let an analyst ask a question about Windows or Linux events, then follow the evidence behind the agent's answer.

**Current status** — The package defines the conversation model and a provider-independent interface for language models. It also converts messages to Gemini's format. Standalone experiments call Gemini through Vertex AI. The integrated Gemini client and the investigation loop are still in development.

## What an investigation could look like

> A user signed in successfully after a series of failed attempts. What should we investigate next?

The planned agent would use the result of each query to decide what to check next.

1. Retrieve the failed attempts and the successful sign-in for the account. Compare timestamps, source addresses and destination hosts.
2. If the attempts came from one address, check whether it also targeted other accounts. If the successful sign-in came from a different address, compare it with the user's previous sign-ins.
3. Look for activity associated with the successful session and report which events support each hypothesis.

A useful answer would distinguish an observed sequence of events from a claim that the account was compromised. If the logs lack session identifiers, the report should explain which actions could not be tied to the sign-in.

## How the code fits together

The core package uses its own Python types so that conversation handling and future investigation logic can stay independent of the model provider.

| Module | Responsibility |
| --- | --- |
| [models.py](src/agentichunter/models.py) | Defines messages, token usage and model responses. |
| [conversation.py](src/agentichunter/conversation.py) | Maintains an ordered message history and exposes it for iteration or as a tuple. |
| [llm.py](src/agentichunter/llm.py) | Defines the protocol that language model clients implement. |
| [providers/gemini.py](src/agentichunter/providers/gemini.py) | Converts application messages into Gemini content objects. |

For example, the application calls a model's reply an `assistant` message. Gemini uses the role `model`. The conversion happens inside the provider module, so callers can use the same role names throughout the conversation.

## Run the unit tests

Use Python 3.12 or later. From the repository root, create a virtual environment and activate it.

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux or macOS**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the package in editable mode, along with pytest and the Gemini SDK, then run the tests.

```shell
python -m pip install -e . pytest google-genai
python -m pytest
```

The [unit tests](tests/) cover model validation, conversation history and Gemini message conversion. These checks run locally without calling Vertex AI.

## Vertex AI experiments

The [experiments](experiments/) directory contains two standalone scripts for exploring the Gemini API.

- [first_request.py](experiments/first_request.py) sends a single request.
- [keep_history.py](experiments/keep_history.py) carries earlier messages into a follow-up request.

Before running either script, review its project, location and model settings and configure Google Cloud credentials for your own Vertex AI project. Live requests may incur charges.

## Roadmap

- [ ] Implement `GeminiClient` to send conversation history and system instructions to Gemini and return an `LLMResponse` with token usage.
- [ ] Add a read-only `query_logs` tool over a small dataset of Windows and Linux events.
- [ ] Build an agent loop that selects a tool, inspects the result and decides whether to continue, with a limit on the number of steps.
- [ ] Enrich indicators of compromise with threat intelligence and map supported findings to MITRE ATT&CK techniques.
- [ ] Evaluate investigations against known scenarios, checking whether the cited events support the conclusions.

## License

This project is licensed under the [MIT License](LICENSE).