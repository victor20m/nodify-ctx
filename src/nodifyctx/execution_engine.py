from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Callable, TypedDict
from uuid import uuid4

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from openai import APIConnectionError, APITimeoutError

from .config import AgentRuntimeConfig, _default_chat_base_url
from .tools import TOOL_FUNCTIONS, build_langchain_tools, semantic_search


class AgentState(TypedDict):
    messages: list[BaseMessage]
    search_results: list[dict[str, str]]
    traversal_count: int
    iteration_count: int


class ModelServiceError(RuntimeError):
    """Raised when the configured chat model service cannot complete a request."""


@dataclass(slots=True)
class ChatBackend:
    label: str
    provider: str
    model_name: str
    base_url: str | None
    model: Any
    tool_model: Any


class NodifyCtxAgent:
    """LangGraph-powered CLI agent for graph-guided code exploration."""

    SYSTEM_PROMPT = (
        "You are NodifyCtx, a local code exploration agent.\n"
        "Follow these rules strictly:\n"
        "1. Never inspect code immediately.\n"
        "2. Always begin from semantic_search results.\n"
        "3. Build a mental map with get_callers and get_dependencies before inspect_code.\n"
        "4. Only inspect code when the correct node is isolated.\n"
        "5. Keep final answers concise and grounded in tool outputs.\n"
        "6. Never output <think>, <tool_call>, <function=...>, or XML-like tool markup.\n"
        "7. If you need a tool, use the model's native tool call interface only.\n"
        "8. If a tool returns an error or ambiguity, continue by choosing another valid tool instead of stopping."
    )

    def __init__(
        self,
        config: AgentRuntimeConfig,
        *,
        semantic_search_fn: Callable[[str], list[dict[str, str]]] = semantic_search,
        tool_functions: dict[str, Callable[..., Any]] | None = None,
        tools: list[Any] | None = None,
        model_backends: list[ChatBackend] | None = None,
    ) -> None:
        self.config = config
        self.semantic_search = semantic_search_fn
        self.tool_functions = tool_functions or {
            tool_function.__name__: tool_function for tool_function in TOOL_FUNCTIONS
        }
        self.tools = tools or build_langchain_tools()
        self.model_backends = model_backends or self._build_chat_backends()
        self.model = self.model_backends[0].model
        self.tool_model = self.model_backends[0].tool_model
        self.graph = self._build_graph()

    def run(self, query: str) -> str:
        if not query.strip():
            raise ValueError("query must not be empty.")

        initial_state: AgentState = {
            "messages": [
                SystemMessage(content=self.SYSTEM_PROMPT),
                HumanMessage(content=query.strip()),
            ],
            "search_results": [],
            "traversal_count": 0,
            "iteration_count": 0,
        }
        final_state = self.graph.invoke(
            initial_state,
            config={"recursion_limit": self.config.graph_recursion_limit},
        )
        final_answer = self._last_final_answer(final_state["messages"])
        print(f"[final]\n{final_answer}\n")
        return final_answer

    def _build_graph(self) -> Any:
        graph = StateGraph(AgentState)
        graph.add_node("semantic_seed", self._semantic_seed)
        graph.add_node("reason", self._reason)
        graph.add_node("execute_tools", self._execute_tools)
        graph.add_edge(START, "semantic_seed")
        graph.add_edge("semantic_seed", "reason")
        graph.add_conditional_edges("reason", self._route_after_reason)
        graph.add_edge("execute_tools", "reason")
        return graph.compile()

    def _semantic_seed(self, state: AgentState) -> AgentState:
        query = self._latest_user_query(state["messages"])
        results = self.semantic_search(query)
        self._print_step("semantic_search", results)

        seed_message = SystemMessage(
            content=(
                "Initial semantic_search results are below. Use them as your starting map.\n"
                f"{json.dumps(results, ensure_ascii=True)}\n"
                "You must call get_callers or get_dependencies before inspect_code."
            )
        )
        return {
            **state,
            "messages": state["messages"] + [seed_message],
            "search_results": results,
        }

    def _reason(self, state: AgentState) -> AgentState:
        if state["iteration_count"] >= self.config.max_tool_iterations:
            response = self._invoke_chat_model(
                state["messages"]
                + [
                    SystemMessage(
                        content=(
                            "Tool budget reached. Do not call more tools. "
                            "Provide the best final answer now in plain text using only the existing tool outputs."
                        )
                    )
                ],
                use_tools=False,
            )
            response = self._finalize_budget_response(state, response)
        else:
            response = self._invoke_chat_model(state["messages"], use_tools=True)
            response = self._coerce_tool_calls(response)

        visible_content = self._visible_message_content(response.content)
        if visible_content:
            print(f"[agent]\n{visible_content}\n")

        return {
            **state,
            "messages": state["messages"] + [response],
        }

    def _route_after_reason(self, state: AgentState) -> str:
        last_message = state["messages"][-1]
        if isinstance(last_message, AIMessage):
            if last_message.tool_calls:
                return "execute_tools"
            if self._parse_tool_calls_from_text(str(last_message.content or "")):
                return "execute_tools"
        return END

    def _execute_tools(self, state: AgentState) -> AgentState:
        last_message = state["messages"][-1]
        if not isinstance(last_message, AIMessage):
            raise RuntimeError("Expected the last graph message to be an AI tool-selection message.")

        messages = list(state["messages"])
        traversal_count = state["traversal_count"]
        tool_calls = last_message.tool_calls or self._parse_tool_calls_from_text(str(last_message.content or ""))

        for tool_call in tool_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call.get("args", {})

            if tool_name == "inspect_code" and traversal_count == 0:
                result: Any = {
                    "error": "inspect_code is blocked until get_callers or get_dependencies has been used.",
                }
            else:
                try:
                    tool_function = self.tool_functions[tool_name]
                except KeyError as exc:
                    raise RuntimeError(f"Unknown tool requested by the model: {tool_name}") from exc

                result = tool_function(**tool_args)
                if tool_name in {"get_callers", "get_dependencies"}:
                    traversal_count += 1

            self._print_step(tool_name, result)
            messages.append(
                ToolMessage(
                    content=self._serialize_tool_result(result),
                    tool_call_id=tool_call["id"],
                )
            )

        return {
            **state,
            "messages": messages,
            "traversal_count": traversal_count,
            "iteration_count": state["iteration_count"] + 1,
        }

    @staticmethod
    def _latest_user_query(messages: list[BaseMessage]) -> str:
        for message in reversed(messages):
            if isinstance(message, HumanMessage):
                return str(message.content)
        raise RuntimeError("No user query was found in the agent state.")

    @staticmethod
    def _last_final_answer(messages: list[BaseMessage]) -> str:
        for message in reversed(messages):
            if isinstance(message, AIMessage) and message.content and not message.tool_calls:
                return NodifyCtxAgent._visible_message_content(message.content)
        raise RuntimeError("The agent did not produce a final answer.")

    @staticmethod
    def _visible_message_content(content: Any) -> str:
        text = str(content or "")
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()
        return text

    @staticmethod
    def _contains_raw_tool_markup(content: Any) -> bool:
        text = str(content or "")
        return "<tool_call>" in text or "<function=" in text

    def _coerce_tool_calls(self, response: AIMessage) -> AIMessage:
        if response.tool_calls:
            return response

        fallback_tool_calls = self._parse_tool_calls_from_text(str(response.content or ""))
        if not fallback_tool_calls:
            return response

        return AIMessage(
            content=response.content,
            additional_kwargs=response.additional_kwargs,
            response_metadata=response.response_metadata,
            id=response.id,
            tool_calls=fallback_tool_calls,
        )

    def _parse_tool_calls_from_text(self, text: str) -> list[dict[str, Any]]:
        pattern = re.compile(
            r"<tool_call>\s*<function=(?P<name>[a-zA-Z_][\w]*)>\s*(?P<body>.*?)\s*</function>\s*</tool_call>",
            flags=re.DOTALL | re.IGNORECASE,
        )
        parameter_pattern = re.compile(
            r"<parameter=(?P<key>[a-zA-Z_][\w]*)>\s*(?P<value>.*?)\s*</parameter>",
            flags=re.DOTALL | re.IGNORECASE,
        )

        tool_calls: list[dict[str, Any]] = []
        for match in pattern.finditer(text):
            tool_name = match.group("name")
            if tool_name not in self.tool_functions:
                continue

            raw_body = match.group("body")
            args: dict[str, Any] = {}
            for parameter_match in parameter_pattern.finditer(raw_body):
                key = parameter_match.group("key")
                value = parameter_match.group("value").strip()
                args[key] = value

            tool_calls.append(
                {
                    "name": tool_name,
                    "args": args,
                    "id": f"fallback_{uuid4().hex}",
                    "type": "tool_call",
                }
            )

        return tool_calls

    def _finalize_budget_response(self, state: AgentState, response: AIMessage) -> AIMessage:
        visible_content = self._visible_message_content(response.content)
        if visible_content and not self._contains_raw_tool_markup(response.content):
            return response

        retry_response = self._invoke_chat_model(
            state["messages"]
            + [
                SystemMessage(
                    content=(
                        "Answer now in plain text only. Do not request tools. Do not emit XML, <tool_call>, "
                        "or reasoning tags. Use only the evidence already gathered."
                    )
                )
            ],
            use_tools=False,
        )
        retry_visible_content = self._visible_message_content(retry_response.content)
        if retry_visible_content and not self._contains_raw_tool_markup(retry_response.content):
            return retry_response

        return AIMessage(
            content=(
                "Unable to complete the analysis within the configured tool budget. "
                "Increase NODIFYCTX_MAX_TOOL_ITERATIONS, increase NODIFYCTX_GRAPH_RECURSION_LIMIT, "
                "or ask a narrower question."
            )
        )

    @staticmethod
    def _serialize_tool_result(result: Any) -> str:
        if isinstance(result, str):
            return result
        return json.dumps(result, ensure_ascii=True)

    @staticmethod
    def _print_step(name: str, payload: Any) -> None:
        print(f"[tool] {name}")
        if isinstance(payload, str):
            print(f"{payload}\n")
            return
        print(f"{json.dumps(payload, indent=2, ensure_ascii=True)}\n")

    def _build_chat_backends(self) -> list[ChatBackend]:
        backends = [
            self._build_chat_backend(
                provider=self.config.chat_provider,
                model_name=self.config.chat_model,
                base_url=self.config.chat_base_url,
                api_key=self.config.model_api_key,
            )
        ]

        if self.config.fallback_chat_model:
            fallback_backend = self._build_chat_backend(
                provider=self.config.fallback_chat_provider or self.config.chat_provider,
                model_name=self.config.fallback_chat_model,
                base_url=self.config.fallback_chat_base_url,
                api_key=self.config.fallback_model_api_key,
            )
            if fallback_backend.label != backends[0].label:
                backends.append(fallback_backend)

        return backends

    def _build_chat_backend(self, *, provider: str, model_name: str, base_url: str | None, api_key: str | None) -> ChatBackend:
        if provider == "anthropic":
            try:
                from langchain_anthropic import ChatAnthropic
            except ImportError as exc:
                raise RuntimeError(
                    "Claude support requires langchain-anthropic. Reinstall dependencies after updating requirements."
                ) from exc

            if api_key is None or not api_key.strip():
                raise ValueError(
                    "An API key is required for Anthropic chat models. Set NODIFYCTX_ANTHROPIC_API_KEY or NODIFYCTX_MODEL_API_KEY."
                )

            model = ChatAnthropic(
                model=model_name,
                api_key=api_key,
                timeout=self.config.model_timeout_seconds,
                temperature=self.config.temperature,
                max_retries=self.config.model_max_retries,
            )
            resolved_base_url = None
        else:
            resolved_base_url = base_url or _default_chat_base_url(provider)
            if resolved_base_url is None or not resolved_base_url.strip():
                raise ValueError(
                    f"A chat base URL is required for provider '{provider}'. Set NODIFYCTX_CHAT_BASE_URL or pass --chat-base-url."
                )
            if api_key is None or not api_key.strip():
                provider_hint = provider.upper().replace("-", "_")
                raise ValueError(
                    f"An API key is required for provider '{provider}'. Set NODIFYCTX_{provider_hint}_API_KEY or NODIFYCTX_MODEL_API_KEY."
                )

            model = ChatOpenAI(
                model=model_name,
                base_url=resolved_base_url,
                api_key=api_key,
                timeout=self.config.model_timeout_seconds,
                temperature=self.config.temperature,
                max_retries=self.config.model_max_retries,
            )

        return ChatBackend(
            label=f"{provider}:{model_name}",
            provider=provider,
            model_name=model_name,
            base_url=resolved_base_url,
            model=model,
            tool_model=model.bind_tools(self.tools),
        )

    def _invoke_chat_model(self, messages: list[BaseMessage], *, use_tools: bool) -> AIMessage:
        failures: list[tuple[ChatBackend, Exception]] = []
        for index, backend in enumerate(self.model_backends):
            runnable = backend.tool_model if use_tools else backend.model
            try:
                return runnable.invoke(messages)
            except Exception as exc:
                failures.append((backend, exc))
                if index < len(self.model_backends) - 1:
                    print(f"[model] {backend.label} failed: {self._summarize_model_exception(exc)}")

        _, last_exception = failures[-1]
        raise ModelServiceError(self._format_model_failure_message(failures)) from last_exception

    @staticmethod
    def _summarize_model_exception(exc: Exception) -> str:
        message = str(exc).strip()
        if message:
            return message
        return exc.__class__.__name__

    def _format_model_failure_message(self, failures: list[tuple[ChatBackend, Exception]]) -> str:
        summaries = []
        for backend, exc in failures:
            endpoint = backend.base_url or backend.provider
            summaries.append(f"{backend.label} at {endpoint}: {self._summarize_model_exception(exc)}")

        last_exception = failures[-1][1]
        if isinstance(last_exception, (APITimeoutError, APIConnectionError)) or "timed out" in str(last_exception).lower():
            guidance = (
                "Increase NODIFYCTX_MODEL_TIMEOUT_SECONDS, raise NODIFYCTX_MODEL_MAX_RETRIES, "
                "or configure NODIFYCTX_FALLBACK_CHAT_MODEL to fail over to another provider."
            )
        else:
            guidance = "Check the configured provider, model name, API key, and base URL."

        return "All configured chat models failed. " + "; ".join(summaries) + f". {guidance}"