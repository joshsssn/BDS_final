"""Single entry point to the chat models. Owner: D.

`LLM_PROVIDER` selects the backend: `anthropic` (Claude API), `openai_compatible` (OpenRouter, NanoGPT or any
OpenAI-compatible API, using `LLM_BASE_URL`) or `fake` (deterministic, no network: tests and CI).

Robustness of the OpenAI-compatible path (BDS project, for OpenRouter):

- the OpenAI SDK retries 408/409/429/5xx and connection errors with exponential backoff (honouring `Retry-After`),
  `LIMITS` sets its timeout and retry count per model size;
- `ResilientChatOpenAI` adds `LLM_EXTRA_ATTEMPTS` attempts with backoff for errors a gateway returns inside an
  HTTP 200 body (provider error, missing or null `choices`), and repairs tool calls that a model wrote as text
  (`<tool_call>{...}</tool_call>`, a bare `{"name": ..., "arguments": ...}`) or with slightly invalid JSON;
- `LLM_FALLBACK_MODELS` (comma separated, e.g. a `:free` model) are tried in order when the main model fails.
"""

import json
import logging
import random
import re
import time
from functools import lru_cache
from itertools import count
from typing import Any, Callable, Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import ToolCall as LCToolCall
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, convert_to_messages
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import BaseModel, Field, ValidationError

from app.config import get_settings

logger = logging.getLogger(__name__)

ModelSize = Literal["small", "large"]
PROVIDERS = ("anthropic", "openai_compatible", "fake")

_call_ids = count(1)


def tool_call(name: str, **args: Any) -> AIMessage:
    """Build an assistant message asking for one tool call (handy to script the fake model)."""
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"fake-call-{next(_call_ids)}"}])


def _to_message(item: Any, default_reply: str) -> AIMessage:
    """Turn one scripted item into an assistant message."""
    if item is None:
        return AIMessage(content=default_reply)
    if isinstance(item, AIMessage):
        return item
    if isinstance(item, BaseModel):
        return AIMessage(content=item.model_dump_json())
    if isinstance(item, (dict, list)):
        return AIMessage(content=json.dumps(item, ensure_ascii=False))
    return AIMessage(content=str(item))


class FakeChatModel(BaseChatModel):  # pylint: disable=abstract-method
    """Deterministic chat model replaying a script, so that tests never touch the network.

    Each call consumes the next item of `script`: an `AIMessage` (use `tool_call()` for tool calls),
    a string, a Pydantic object or a dict (for structured output), or a callable receiving the messages.
    Once the script is exhausted, plain calls answer `default_reply` and structured calls validate
    `structured_defaults[schema name]` (an empty dict by default).
    """

    script: list[Any] = Field(default_factory=list)
    default_reply: str = "I cannot answer from the graph."
    structured_defaults: dict[str, dict[str, Any]] = Field(default_factory=dict)
    calls: list[list[BaseMessage]] = Field(default_factory=list)
    bound_tools: list[str] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        """Identifier used by LangChain callbacks."""
        return "fake-scripted"

    def _next(self, messages: list[BaseMessage]) -> Any:
        """Record the call and pop the next scripted item (None when exhausted)."""
        self.calls.append(list(messages))
        if not self.script:
            return None
        item = self.script.pop(0)
        if callable(item) and not isinstance(item, (BaseMessage, BaseModel, type)):
            return item(messages)
        return item

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs: Any) -> ChatResult:
        """Return the next scripted message."""
        message = _to_message(self._next(messages), self.default_reply)
        return ChatResult(generations=[ChatGeneration(message=message)])

    def bind_tools(self, tools: list[Any], **kwargs: Any) -> "FakeChatModel":
        """Remember the tool names; the script decides which tool calls come back."""
        self.bound_tools = [convert_to_openai_tool(tool)["function"]["name"] for tool in tools]
        return self

    def with_structured_output(self, schema: type[BaseModel], **kwargs: Any) -> RunnableLambda:
        """Return a runnable that validates the next scripted item against `schema`."""

        def run(value: Any) -> BaseModel:
            item = self._next(self._convert_input(value).to_messages())
            if isinstance(item, schema):
                return item
            if isinstance(item, BaseModel):
                return schema.model_validate(item.model_dump())
            if isinstance(item, dict):
                return schema.model_validate(item)
            if isinstance(item, str):
                return schema.model_validate_json(item)
            return schema.model_validate(self.structured_defaults.get(schema.__name__, {}))

        return RunnableLambda(run)


# (timeout in seconds, SDK retries) per size: a stuck small model gives up quickly so the caller can fall back.
LIMITS = {"small": (30, 1), "large": (60, 2)}
# Errors langchain-openai raises for a malformed HTTP 200 reply (gateway error body, missing or null `choices`).
TRANSIENT_REPLY_ERRORS = (ValueError, KeyError, TypeError)
BACKOFF_BASE_S = 1.0
BACKOFF_MAX_S = 8.0

_TOOL_CALL_TAG = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)


def backoff_delay(attempt: int, base: float = BACKOFF_BASE_S, cap: float = BACKOFF_MAX_S) -> float:
    """Exponential backoff with full jitter: attempt 0 -> up to 1 s, 1 -> up to 2 s, ... capped at `cap`."""
    return random.uniform(0, min(cap, base * 2**attempt))


def message_text(message: BaseMessage) -> str:
    """Text of a reply whose content may be a string or a list of blocks (Anthropic, reasoning models)."""
    content = message.content
    if isinstance(content, str):
        return content
    parts = []
    for block in content or []:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") in (None, "text", "output_text"):
            parts.append(str(block.get("text", "")))
    return "".join(parts)


def _tool_call_from_json(raw: Any, tool_names: set[str]) -> LCToolCall | None:
    """A tool call from `{"name": ..., "arguments"|"args"|"parameters": {...}}` (or the OpenAI `function` form)."""
    if not isinstance(raw, dict):
        return None
    if isinstance(raw.get("function"), dict):
        raw = raw["function"]
    name = raw.get("name") or raw.get("tool")
    args = raw.get("arguments", raw.get("args", raw.get("parameters", {})))
    if isinstance(args, str):
        try:
            args = parse_json_object(args)
        except ValueError:
            return None
    if name not in tool_names or not isinstance(args, dict):
        return None
    return {"name": name, "args": args, "id": f"recovered-{next(_call_ids)}", "type": "tool_call"}


def recover_tool_calls(message: AIMessage, tool_names: set[str]) -> AIMessage:
    """Repair the tool calls of a reply, for models that do not use the native format exactly.

    - an invalid tool call whose arguments are almost JSON (fence, prose, trailing text) is parsed again;
    - with no native tool call, `<tool_call>{...}</tool_call>` tags or a bare JSON call in the text are used.
    Calls to unknown tools are never invented. The message is returned unchanged when nothing applies.
    """
    if not tool_names:
        return message
    calls = list(message.tool_calls)
    for invalid in message.invalid_tool_calls:
        recovered = _tool_call_from_json({"name": invalid.get("name"), "arguments": invalid.get("args") or "{}"},
                                         tool_names)
        if recovered:
            calls.append({**recovered, "id": invalid.get("id") or recovered["id"]})
    if not calls:
        text = re.sub(r"<think>.*?</think>", "", message_text(message), flags=re.DOTALL)
        candidates = _TOOL_CALL_TAG.findall(text) or ([text] if '"name"' in text else [])
        for candidate in candidates:
            try:
                parsed = parse_json_object(candidate)
            except ValueError:
                continue
            for item in parsed if isinstance(parsed, list) else [parsed]:
                recovered = _tool_call_from_json(item, tool_names)
                if recovered:
                    calls.append(recovered)
        if calls:
            return AIMessage(content="", tool_calls=calls, id=message.id, response_metadata=message.response_metadata,
                             usage_metadata=message.usage_metadata)
    if len(calls) == len(message.tool_calls):
        return message
    return message.model_copy(update={"tool_calls": calls, "invalid_tool_calls": []})


def _bound_tool_names(kwargs: dict[str, Any]) -> set[str]:
    """Names of the tools bound to a call (OpenAI format)."""
    names = set()
    for tool in kwargs.get("tools") or []:
        function = tool.get("function", tool) if isinstance(tool, dict) else {}
        if function.get("name"):
            names.add(function["name"])
    return names


@lru_cache(maxsize=1)
def _build_resilient_class():
    """`ChatOpenAI` subclass with extra attempts and tool-call repair (built lazily: langchain-openai is optional)."""
    from langchain_openai import ChatOpenAI  # pylint: disable=import-outside-toplevel

    class ResilientChatOpenAI(ChatOpenAI):
        """ChatOpenAI that retries malformed 200 replies and repairs tool calls written as text."""

        extra_attempts: int = 2

        def _generate(self, messages, stop=None, run_manager=None, **kwargs: Any) -> ChatResult:
            """Call the API; retry with backoff when the gateway answers 200 with an error body."""
            for attempt in range(self.extra_attempts + 1):
                try:
                    result = super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)
                    break
                except TRANSIENT_REPLY_ERRORS as error:
                    if attempt == self.extra_attempts:
                        raise
                    logger.warning(f"malformed reply from {self.model_name} ({str(error)[:200]}), retrying")
                    time.sleep(backoff_delay(attempt))
            names = _bound_tool_names(kwargs)
            for generation in result.generations:
                if isinstance(generation.message, AIMessage):
                    generation.message = recover_tool_calls(generation.message, names)
            return result

    return ResilientChatOpenAI


def _build_anthropic(model: str, size: str, api_key: str, _base_url: str) -> BaseChatModel:
    """Claude through the Anthropic API (temperature 0: reproducible answers and evaluations)."""
    from langchain_anthropic import ChatAnthropic  # pylint: disable=import-outside-toplevel

    return ChatAnthropic(
        model=model,
        api_key=api_key or None,
        temperature=0,
        max_tokens=2048,
        timeout=LIMITS[size][0],
        max_retries=LIMITS[size][1],
    )


def _build_openai_compatible(model: str, size: str, api_key: str, base_url: str) -> BaseChatModel:
    """Any OpenAI-compatible endpoint (OpenRouter, NanoGPT, a local server...) reached through `LLM_BASE_URL`."""
    headers = {"X-Title": "Football Scout Assistant"} if "openrouter.ai" in (base_url or "") else None
    return _build_resilient_class()(
        model=model,
        base_url=base_url or None,
        api_key=api_key or None,
        temperature=0,
        timeout=LIMITS[size][0],
        max_retries=LIMITS[size][1],
        extra_attempts=get_settings().llm_extra_attempts,
        default_headers=headers,
    )


_BUILDERS: dict[str, Callable[[str, str, str, str], BaseChatModel]] = {
    "anthropic": _build_anthropic,
    "openai_compatible": _build_openai_compatible,
}


@lru_cache(maxsize=16)
def _cached_model(provider: str, model: str, size: str, api_key: str, base_url: str) -> BaseChatModel:
    """One client per configuration, so that every request reuses its HTTP connection pool."""
    return _BUILDERS[provider](model, size, api_key, base_url)


def primary_model(model: Any) -> Any:
    """The main model behind a fallback chain (the model itself when there is none)."""
    return getattr(model, "runnable", model)


def structured(model: BaseChatModel, schema: type[BaseModel]):
    """`model` constrained to return a validated `schema` object.

    Claude and the fake model use LangChain's native structured output. OpenAI-compatible models get the JSON
    schema in the prompt instead: NanoGPT models refuse both the `json_schema` response format
    (`model_response_format_unsupported`) and forced tool calls (`tool_choice` other than `auto`).
    """
    if isinstance(model, FakeChatModel) or type(primary_model(model)).__name__ == "ChatAnthropic":
        return model.with_structured_output(schema)
    return RunnableLambda(lambda value: json_output(model, schema, value))


def parse_json_object(text: str) -> Any:
    """The JSON object of a reply, ignoring `<think>` blocks, code fences and prose around it.

    Tolerates what models commonly get slightly wrong: trailing commas, and prose after the object that
    contains a closing brace (the first complete object is used).
    """
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end < start:
        raise ValueError("no JSON object in the reply")
    candidate = text[start : end + 1]
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        pass
    try:
        return json.loads(re.sub(r",\s*([}\]])", r"\1", candidate))
    except json.JSONDecodeError:
        pass
    try:
        return json.JSONDecoder().raw_decode(text[start:])[0]
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid JSON object in the reply: {error}") from error


def json_output(model: BaseChatModel, schema: type[BaseModel], value: Any, retries: int = 1) -> BaseModel:
    """Ask for one JSON object matching `schema`, validate it, and retry once with the error if it is invalid."""
    instruction = (
        "Reply with ONE JSON object only, no prose and no code fence, valid against this JSON schema: "
        + json.dumps(schema.model_json_schema(), ensure_ascii=False)
    )
    messages: list[BaseMessage] = [*convert_to_messages(value), SystemMessage(instruction)]
    for attempt in range(retries + 1):
        reply = model.invoke(messages)
        content = message_text(reply)
        try:
            return schema.model_validate(parse_json_object(content))
        except (ValueError, ValidationError) as error:
            if attempt == retries:
                raise
            messages += [reply, HumanMessage(f"Invalid answer ({str(error)[:300]}). Reply with the JSON object only.")]
    raise RuntimeError("unreachable")


def get_chat_model(size: ModelSize = "small"):
    """Return a LangChain chat model: `small` for routing and extraction, `large` for planning and writing.

    With `LLM_FALLBACK_MODELS`, the result is a fallback chain (main model, then each fallback in order); it still
    supports `invoke`, `bind_tools` and `with_structured_output`. `primary_model()` gives back the main model.
    """
    if size not in ("small", "large"):
        raise ValueError(f"Unknown model size {size!r}: expected 'small' or 'large'")
    settings = get_settings()
    provider = settings.llm_provider.strip().lower()
    if provider not in PROVIDERS:
        raise ValueError(f"Unknown LLM_PROVIDER {provider!r}: expected one of {', '.join(PROVIDERS)}")
    if provider == "fake":
        return FakeChatModel()  # never cached: a fake model holds its own script
    model = settings.llm_model_small if size == "small" else settings.llm_model_large
    api_key = settings.anthropic_api_key if provider == "anthropic" else settings.openai_api_key
    main = _cached_model(provider, model, size, api_key, settings.llm_base_url)
    fallbacks = [
        _cached_model(provider, name, size, api_key, settings.llm_base_url)
        for name in settings.fallback_models
        if name != model
    ]
    return main.with_fallbacks(fallbacks) if fallbacks else main
