"""Runtime configuration, read from environment variables (and an optional .env file)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:  # optional convenience
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass


def _has_anthropic_credentials() -> bool:
    """True if the Anthropic SDK is likely to find credentials.

    The SDK resolves ANTHROPIC_API_KEY, ANTHROPIC_AUTH_TOKEN, an `ant auth login`
    profile, or workload identity federation, so an unset API key alone does not
    mean there are no credentials.
    """
    if any(os.getenv(k) for k in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE", "ANTHROPIC_FEDERATION_RULE_ID")):
        return True
    cfg = Path(os.getenv("XDG_CONFIG_HOME", Path.home() / ".config")) / "anthropic"
    return cfg.exists() and any(cfg.iterdir())


@dataclass
class Settings:
    # Model + effort. Claude Opus 5.5 defaults to "medium" effort; set it explicitly.
    model: str = field(default_factory=lambda: os.getenv("MEDICARE_AGENTS_MODEL", "claude-opus-5-5"))
    orchestrator_effort: str = field(default_factory=lambda: os.getenv("MEDICARE_ORCHESTRATOR_EFFORT", "medium"))
    specialist_effort: str = field(default_factory=lambda: os.getenv("MEDICARE_SPECIALIST_EFFORT", "low"))
    max_tokens: int = 16000
    max_agent_turns: int = 12
    # "llm" (Claude), "offline" (deterministic rule-based agents, no API calls) or "auto".
    mode: str = field(default_factory=lambda: os.getenv("MEDICARE_AGENTS_MODE", "auto"))
    # How to reach the MCP server: "stdio" spawns `python -m medicare_mcp.server`;
    # "inprocess" connects in memory (fast, used by tests); or an http(s) URL.
    mcp_transport: str = field(default_factory=lambda: os.getenv("MEDICARE_MCP_TRANSPORT", "stdio"))
    trace_dir: str = field(default_factory=lambda: os.getenv("MEDICARE_TRACE_DIR", "traces"))

    def resolved_mode(self) -> str:
        if self.mode in ("llm", "offline"):
            return self.mode
        return "llm" if _has_anthropic_credentials() else "offline"
