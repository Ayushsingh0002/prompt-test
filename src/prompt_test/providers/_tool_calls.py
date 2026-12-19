"""Normalize provider-specific tool calls without storing raw argument strings."""

from __future__ import annotations

import json
from typing import Any


def tool_metadata(calls: object, *, anthropic: bool = False) -> dict[str, Any]:
    """Preserve call order and represent malformed arguments as None."""
    if not isinstance(calls, (list, tuple)):
        return {}
    normalized = []
    for call in calls:
        if not isinstance(call, dict) or (anthropic and call.get("type") != "tool_use"):
            continue
        function = call if anthropic else call.get("function", call)
        if not isinstance(function, dict) or not isinstance(function.get("name"), str):
            continue
        args = function.get("input" if anthropic else "arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                args = None
        normalized.append(
            {"name": function["name"], "arguments": args if isinstance(args, dict) else None}
        )
    return {"tool_calls": normalized} if normalized else {}
