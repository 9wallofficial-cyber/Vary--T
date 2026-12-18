# Vendored from OpenSK v40 (opensk_guard/secret_redactor.py), unchanged apart from this header.
r"""High-Precision Secret & Credential Redactor for OpenSK Guard.

Detects and redacts OpenAI, Anthropic, NVIDIA, GitHub, and AWS keys, JWT tokens,
PEM private keys, Bearer auth headers, passwords, and database connection strings
using deterministic cryptographic hash tokens: [REDACTED:<type>:<sha256_prefix_6>].
"""

import hashlib
import re
from typing import Any


def _make_redact_token(secret_type: str, raw_secret: str) -> str:
    """Generate deterministic redacted replacement token with 6-char SHA-256 fingerprint."""
    digest = hashlib.sha256(raw_secret.encode("utf-8")).hexdigest()[:6]
    return f"[REDACTED:{secret_type}:{digest}]"


SECRET_REGEX_SPECS: list[tuple[str, re.Pattern]] = [
    # 1. PEM Private Keys
    ("PEM_PRIVATE_KEY", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----")),
    # 2. Anthropic Keys (must precede generic sk- OpenAI pattern)
    ("ANTHROPIC_KEY", re.compile(r"\b(sk-ant-[A-Za-z0-9_-]{20,})\b")),
    # 3. OpenAI Keys
    ("OPENAI_KEY", re.compile(r"\b(sk-(?!ant-)(?:proj-)?[A-Za-z0-9_-]{20,})\b")),
    # 4. NVIDIA API Keys
    ("NVIDIA_KEY", re.compile(r"\b(nvapi-[A-Za-z0-9_-]{20,})\b")),
    # 5. GitHub Tokens
    ("GITHUB_TOKEN", re.compile(r"\b(gh[pousr]_[A-Za-z0-9]{36}|github_pat_[A-Za-z0-9_]{22,})\b")),
    # 6. AWS Access Key IDs
    ("AWS_KEY", re.compile(r"\b(AKIA[0-9A-Z]{16})\b")),
    # 7. JWT Tokens
    ("JWT_TOKEN", re.compile(r"\b(eyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,})\b")),
    # 8. Bearer Authentication Tokens
    ("BEARER_TOKEN", re.compile(r"(?i)\bBearer\s+([A-Za-z0-9_\-\.+=/]{16,})\b")),
    # 9. Password assignments
    ("PASSWORD", re.compile(r"(?i)\b(password|passwd|pwd|secret)\s*[:=]\s*['\"]?([^\s'\";,]{4,})['\"]?")),
    # 10. Database Connection Strings with embedded credentials
    ("CONN_STRING", re.compile(r"([a-zA-Z][a-zA-Z0-9+.-]*://[^:\s]+):([^@\s]+)@")),
]


class SecretRedactor:
    """Recursively scans and redacts secrets from text, data structures, and tool outputs."""

    def __init__(self) -> None:
        """Initialize redactor with compiled regex patterns."""
        self.patterns = SECRET_REGEX_SPECS

    def redact_text(self, text: str) -> tuple[str, dict[str, Any]]:
        """Redact secrets within a string and return redacted text with telemetry counts."""
        if not isinstance(text, str) or not text:
            return text, {"redacted_count": 0, "by_type": {}}

        redacted_text = text
        by_type: dict[str, int] = {}
        total_count = 0

        # Special handling for PEM keys first (multiline)
        for type_name, pat in self.patterns:
            if type_name == "BEARER_TOKEN":
                def replace_bearer(match: re.Match) -> str:
                    nonlocal total_count
                    raw_secret = match.group(1)
                    by_type[type_name] = by_type.get(type_name, 0) + 1
                    total_count += 1
                    token = _make_redact_token(type_name, raw_secret)
                    return f"Bearer {token}"
                redacted_text = pat.sub(replace_bearer, redacted_text)

            elif type_name == "PASSWORD":
                def replace_pwd(match: re.Match) -> str:
                    nonlocal total_count
                    key_name = match.group(1)
                    raw_secret = match.group(2)
                    by_type[type_name] = by_type.get(type_name, 0) + 1
                    total_count += 1
                    token = _make_redact_token(type_name, raw_secret)
                    return f"{key_name}={token}"
                redacted_text = pat.sub(replace_pwd, redacted_text)

            elif type_name == "CONN_STRING":
                def replace_conn(match: re.Match) -> str:
                    nonlocal total_count
                    prefix = match.group(1)
                    raw_secret = match.group(2)
                    by_type[type_name] = by_type.get(type_name, 0) + 1
                    total_count += 1
                    token = _make_redact_token(type_name, raw_secret)
                    return f"{prefix}:{token}@"
                redacted_text = pat.sub(replace_conn, redacted_text)

            else:
                def replace_generic(match: re.Match) -> str:
                    nonlocal total_count
                    raw_secret = match.group(0)
                    by_type[type_name] = by_type.get(type_name, 0) + 1
                    total_count += 1
                    return _make_redact_token(type_name, raw_secret)
                redacted_text = pat.sub(replace_generic, redacted_text)

        return redacted_text, {
            "redacted_count": total_count,
            "by_type": by_type,
        }

    def redact(self, data: Any) -> tuple[Any, dict[str, Any]]:
        """Recursively redact secrets across arbitrary nested dictionaries, lists, or strings."""
        aggregated_by_type: dict[str, int] = {}
        total_redacted = 0

        def _merge_telemetry(t: dict[str, Any]) -> None:
            nonlocal total_redacted
            total_redacted += t.get("redacted_count", 0)
            for k, count in t.get("by_type", {}).items():
                aggregated_by_type[k] = aggregated_by_type.get(k, 0) + count

        def _walk(item: Any) -> Any:
            if isinstance(item, str):
                red_str, tel = self.redact_text(item)
                _merge_telemetry(tel)
                return red_str
            elif isinstance(item, dict):
                return {k: _walk(v) for k, v in item.items()}
            elif isinstance(item, list):
                return [_walk(v) for v in item]
            elif isinstance(item, tuple):
                return tuple(_walk(v) for v in item)
            elif isinstance(item, set):
                return {_walk(v) for v in item}
            return item

        redacted_data = _walk(data)
        return redacted_data, {
            "redacted_count": total_redacted,
            "by_type": aggregated_by_type,
        }
