import datetime
import json
import pathlib
import re
import threading
from typing import Any, Optional
from uuid import UUID
from langchain_core.callbacks import BaseCallbackHandler

_VALUE_TAG_RE = re.compile(r"</?value#[^>]*>\s*")
_SCHEMA_BLOCK_RE = re.compile(
    r"\n\nIMPORTANT: Respond with ONLY a valid JSON object matching this JSON Schema.*$",
    re.DOTALL,
)


def _clean_str(val: Any) -> Any:
    if isinstance(val, str):
        cleaned = _VALUE_TAG_RE.sub("", val).strip()
        cleaned = _SCHEMA_BLOCK_RE.sub("", cleaned).strip()
        return cleaned
    return val


def _summarize_instruction_prompt(text: str) -> str:
    """Strip internal agent system/instruction boilerplate from trace inputs."""
    if text.startswith("You are a planner agent"):
        m = re.search(r"User prompt:\s*(.+?)(?:\n\nRespond with ONLY|$)", text, re.DOTALL)
        return f"[Planner] {m.group(1).strip()}" if m else "[Planner]"
    if text.startswith("You are an architect agent"):
        m = re.search(r"Project Plan:\s*(\{.*?\})", text, re.DOTALL)
        return f"[Architect] Plan: {m.group(1).strip()}" if m else "[Architect]"
    if text.startswith("You are the Supervisor Agent"):
        m = re.search(r"User request:\s*(.+?)\n", text)
        return f"[Supervisor] {m.group(1).strip()}" if m else "[Supervisor]"
    return text


def _serialize_message(msg: Any, include_system: bool = False) -> Optional[dict]:
    """Convert a LangChain message into a compact, noise-free dict."""
    if isinstance(msg, dict):
        role = msg.get("role", "message")
        if role == "system" and not include_system:
            return None
        return {"role": role, "content": _clean_str(msg.get("content", ""))}

    role = getattr(msg, "type", msg.__class__.__name__)
    if role == "system" and not include_system:
        return None

    data: dict[str, Any] = {}
    data["role"] = role
    content = _clean_str(getattr(msg, "content", ""))
    if content:
        if role == "human":
            content = _summarize_instruction_prompt(content)
        data["content"] = content

    tool_calls = getattr(msg, "tool_calls", None)
    if tool_calls:
        data["tool_calls"] = [
            {"name": tc.get("name"), "args": {k: _clean_str(v) for k, v in (tc.get("args") or {}).items()}}
            for tc in tool_calls
        ]
    return data


def _compact_token_usage(llm_output: Any) -> Optional[dict]:
    if not isinstance(llm_output, dict):
        return None
    usage = llm_output.get("token_usage") or llm_output.get("usage_metadata")
    out: dict[str, Any] = {}
    if llm_output.get("model_name"):
        out["model"] = llm_output["model_name"]
    if isinstance(usage, dict):
        out["tokens"] = {
            k: usage[k]
            for k in ("prompt_tokens", "completion_tokens", "total_tokens")
            if k in usage
        }
    return out or None


class ProjectTraceCallbackHandler(BaseCallbackHandler):
    """
    Captures clean LLM inputs/outputs and tool calls for a generation run
    and writes them as JSONL under <project_dir>/traces/llm_traces.jsonl.
    """

    def __init__(self) -> None:
        super().__init__()
        self._lock = threading.Lock()
        self._trace_file: Optional[pathlib.Path] = None
        self._buffer: list[dict] = []
        self._step_counter = 0

    def set_project_dir(self, project_dir: pathlib.Path) -> pathlib.Path:
        """Bind the trace output file to <project_dir>/traces/llm_traces.jsonl and flush buffer."""
        with self._lock:
            traces_dir = pathlib.Path(project_dir) / "traces"
            traces_dir.mkdir(parents=True, exist_ok=True)
            self._trace_file = traces_dir / "llm_traces.jsonl"
            if self._buffer:
                with open(self._trace_file, "a", encoding="utf-8") as f:
                    for item in self._buffer:
                        f.write(json.dumps(item, ensure_ascii=False, default=str) + "\n")
                self._buffer.clear()
            return self._trace_file

    def _record(self, event_type: str, payload: dict[str, Any]) -> None:
        with self._lock:
            self._step_counter += 1
            entry = {
                "seq": self._step_counter,
                "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
                "event": event_type,
                **payload,
            }
            if self._trace_file is not None:
                with open(self._trace_file, "a", encoding="utf-8") as f:
                    f.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")
            else:
                self._buffer.append(entry)

    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[Any]],
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        kw = (serialized or {}).get("kwargs", {})
        model_name = kw.get("model") or kw.get("model_name") or (serialized or {}).get("name", "chat_model")
        # Keep only the latest non-system message(s) to avoid repeating long system prompts
        latest_msgs = []
        for batch in messages:
            non_sys = [_serialize_message(m, include_system=False) for m in batch]
            non_sys = [m for m in non_sys if m]
            if non_sys:
                latest_msgs.append(non_sys[-1])
        self._record("llm_input", {
            "model": model_name,
            "messages": latest_msgs,
        })

    def on_llm_start(
        self,
        serialized: dict[str, Any],
        prompts: list[str],
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        kw = (serialized or {}).get("kwargs", {})
        model_name = kw.get("model") or kw.get("model_name") or (serialized or {}).get("name", "llm")
        self._record("llm_input", {
            "model": model_name,
            "prompts": [_clean_str(p) for p in prompts],
        })

    def on_llm_end(self, response: Any, *, run_id: UUID, **kwargs: Any) -> None:
        generations = []
        for gen_list in getattr(response, "generations", []) or []:
            for gen in gen_list:
                msg = getattr(gen, "message", None)
                if msg is not None:
                    serialized_msg = _serialize_message(msg, include_system=True)
                    if serialized_msg:
                        generations.append(serialized_msg)
                else:
                    generations.append({"text": _clean_str(getattr(gen, "text", str(gen)))})
        payload: dict[str, Any] = {"outputs": generations}
        usage = _compact_token_usage(getattr(response, "llm_output", None))
        if usage:
            payload.update(usage)
        self._record("llm_output", payload)

    def on_llm_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        self._record("llm_error", {
            "error": f"{type(error).__name__}: {error}",
        })

    def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        self._record("tool_input", {
            "tool": (serialized or {}).get("name", "tool"),
            "input": _clean_str(input_str),
        })

    def on_tool_end(self, output: Any, *, run_id: UUID, **kwargs: Any) -> None:
        clean_out = getattr(output, "content", output)
        self._record("tool_output", {
            "output": _clean_str(str(clean_out)),
        })

    def on_tool_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        self._record("tool_error", {
            "error": f"{type(error).__name__}: {error}",
        })
