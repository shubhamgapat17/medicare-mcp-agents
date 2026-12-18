"""Minimal tracing: records every agent run, LLM call and MCP tool call as spans.

Traces are written as JSON lines to ``traces/<trace_id>.jsonl`` and can be
printed as a tree with ``Tracer.render()``. Swap this for OpenTelemetry or
another tracing backend in a production build.
"""

from __future__ import annotations

import contextvars
import json
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

_current_span: contextvars.ContextVar[str | None] = contextvars.ContextVar("current_span", default=None)


@dataclass
class Span:
    span_id: str
    parent_id: str | None
    kind: str  # agent | llm | tool | guardrail
    name: str
    start: float
    end: float | None = None
    attributes: dict[str, Any] = field(default_factory=dict)

    @property
    def ms(self) -> float:
        return ((self.end or time.time()) - self.start) * 1000


class Tracer:
    def __init__(self, workflow: str = "medicare-assistant") -> None:
        self.trace_id = uuid.uuid4().hex[:12]
        self.workflow = workflow
        self.spans: list[Span] = []

    @contextmanager
    def span(self, kind: str, name: str, **attributes: Any) -> Iterator[Span]:
        s = Span(uuid.uuid4().hex[:8], _current_span.get(), kind, name, time.time(), attributes=dict(attributes))
        self.spans.append(s)
        token = _current_span.set(s.span_id)
        try:
            yield s
        except Exception as e:
            s.attributes["error"] = repr(e)
            raise
        finally:
            s.end = time.time()
            _current_span.reset(token)

    def usage_totals(self) -> dict[str, int]:
        tot = {"input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0}
        for s in self.spans:
            for k in tot:
                tot[k] += int(s.attributes.get(k) or 0)
        return tot

    def save(self, directory: str | Path) -> Path:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"{self.trace_id}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for s in self.spans:
                f.write(json.dumps({"trace_id": self.trace_id, "workflow": self.workflow, **asdict(s)}, default=str) + "\n")
        return path

    def render(self) -> str:
        children: dict[str | None, list[Span]] = {}
        for s in self.spans:
            children.setdefault(s.parent_id, []).append(s)
        icons = {"agent": "🤖", "llm": "🧠", "tool": "🔧", "guardrail": "🛡️"}
        lines = [f"trace {self.trace_id} ({self.workflow})"]

        def walk(pid: str | None, depth: int) -> None:
            for s in children.get(pid, []):
                extra = ""
                if s.kind == "tool":
                    extra = f" args={json.dumps(s.attributes.get('arguments', {}))[:80]}"
                    if s.attributes.get("is_error"):
                        extra += " ERROR"
                elif s.kind == "llm" and "output_tokens" in s.attributes:
                    extra = f" in={s.attributes.get('input_tokens')} out={s.attributes.get('output_tokens')} stop={s.attributes.get('stop_reason')}"
                lines.append(f"{'  ' * depth}{icons.get(s.kind, '•')} {s.kind}:{s.name} [{s.ms:.0f} ms]{extra}")
                walk(s.span_id, depth + 1)

        walk(None, 1)
        return "\n".join(lines)
