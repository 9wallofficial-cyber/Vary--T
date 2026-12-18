# Vendored from OpenSK v40 (agentcore/tool_json_repair.py), unchanged apart from this header.
r"""Deterministic Stdlib JSON Tool-Argument Repair Engine (OpenSK v33.0).

Rescues common LLM tool-call serialization glitches without an extra model round-trip:
  1. Markdown code fences wrapping JSON payloads (```json ... ```)
  2. Trailing commas before `}` or `]`
  3. Raw unescaped newlines/tabs inside JSON string literals
  4. Truncated/unbalanced trailing `}` or `]` delimiters
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Tuple


def extract_fenced_json_blocks(raw_text: str) -> List[str]:
    """Extract JSON blocks inside ```json ... ``` or ``` ... ``` fences."""
    blocks = re.findall(r"```(?:json)?\s*\n(.*?)```", raw_text or "", flags=re.S | re.I)
    return [b.strip() for b in blocks if b.strip()]


def _escape_control_chars_in_strings(text: str) -> str:
    """Escape raw newlines, carriage returns, and tabs only inside double-quoted JSON strings."""
    out: List[str] = []
    in_str = False
    escaped = False
    for ch in text:
        if escaped:
            out.append(ch)
            escaped = False
            continue
        if ch == "\\" and in_str:
            out.append(ch)
            escaped = True
            continue
        if ch == '"':
            in_str = not in_str
            out.append(ch)
            continue
        if in_str:
            if ch == "\n":
                out.append("\\n")
            elif ch == "\r":
                out.append("\\r")
            elif ch == "\t":
                out.append("\\t")
            else:
                out.append(ch)
        else:
            out.append(ch)
    return "".join(out)


def _balance_delimiters(text: str) -> str:
    """Close any unclosed JSON string, array, or object delimiters at the tail of truncated output."""
    stack: List[str] = []
    in_str = False
    escaped = False
    for ch in text:
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_str:
            escaped = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if not in_str:
            if ch == "{":
                stack.append("}")
            elif ch == "[":
                stack.append("]")
            elif ch in ("}", "]") and stack and stack[-1] == ch:
                stack.pop()
    res = text
    if in_str:
        res += '"'
    if stack:
        res += "".join(reversed(stack))
    return res


def repair_tool_json(raw_text: str) -> Dict[str, Any]:
    """Attempt deterministic JSON parsing and multi-stage repair on a raw LLM tool-argument string.

    Returns: {"ok": bool, "data": Any, "repaired": bool, "stages_applied": list[str], "error": str | None}
    """
    src = (raw_text or "").strip()
    if not src:
        return {"ok": False, "data": None, "repaired": False, "stages_applied": [], "error": "Empty input"}

    # Stage 0: direct parse
    try:
        return {"ok": True, "data": json.loads(src), "repaired": False, "stages_applied": [], "error": None}
    except json.JSONDecodeError:
        pass

    stages: List[str] = []
    candidate = src

    # Stage 1: strip markdown fences
    fenced = extract_fenced_json_blocks(candidate)
    if fenced:
        candidate = fenced[0]
        stages.append("strip_markdown_fence")

    # Stage 2: trim leading/trailing prose outside first { or [
    first_obj = min([i for i in (candidate.find("{"), candidate.find("[")) if i != -1], default=-1)
    if first_obj > 0:
        candidate = candidate[first_obj:]
        stages.append("trim_leading_prose")

    # Stage 3: escape raw newlines/tabs inside quoted strings
    esc = _escape_control_chars_in_strings(candidate)
    if esc != candidate:
        candidate = esc
        stages.append("escape_string_control_chars")

    # Stage 4: remove trailing commas before } or ]
    no_trailing = re.sub(r",\s*([}\]])", r"\1", candidate)
    if no_trailing != candidate:
        candidate = no_trailing
        stages.append("strip_trailing_commas")

    try:
        return {"ok": True, "data": json.loads(candidate), "repaired": True, "stages_applied": stages, "error": None}
    except json.JSONDecodeError:
        pass

    # Stage 5: balance truncated trailing quotes/brackets/braces
    balanced = _balance_delimiters(candidate)
    balanced = re.sub(r",\s*([}\]])", r"\1", balanced)
    if balanced != candidate:
        stages.append("balance_truncated_delimiters")
    try:
        return {"ok": True, "data": json.loads(balanced), "repaired": True, "stages_applied": stages, "error": None}
    except json.JSONDecodeError as exc:
        return {"ok": False, "data": None, "repaired": False, "stages_applied": stages, "error": str(exc)}


def validate_tool_call_schema(payload: Any, required_keys: List[str]) -> Tuple[bool, List[str]]:
    """Validate that a parsed tool-argument payload is a dict containing all required keys."""
    if not isinstance(payload, dict):
        return False, ["Payload must be a JSON object"]
    missing = [k for k in required_keys if k not in payload or payload[k] is None]
    return len(missing) == 0, missing
