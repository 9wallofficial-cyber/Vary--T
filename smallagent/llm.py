"""Minimal OpenAI-compatible chat client (llama-server, Ollama /v1, vLLM, or a hosted teacher). Stdlib only."""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request


class LLMError(RuntimeError):
    pass


class LLMContextError(LLMError):
    """the request does not fit the server's context window (the caller can shorten the conversation and retry)"""


CONTEXT_WORDS = ("context", "exceed", "too long", "maximum", "n_ctx", "too many tokens")


class LLM:
    def __init__(self, base_url: str = "http://127.0.0.1:8080", model: str = "local", api_key: str = "",
                 temperature: float = 0.3, max_tokens: int = 700, timeout: int = 300, no_think: bool = False,
                 extra_body: dict | None = None):
        self.base = base_url.rstrip("/")
        if self.base.endswith("/v1"):
            self.base = self.base[:-3]
        self.model, self.key, self.temperature, self.max_tokens, self.timeout = model, api_key, temperature, max_tokens, timeout
        self.extra = dict(extra_body or {})
        local = any(h in self.base for h in ("127.0.0.1", "localhost", "0.0.0.0"))
        if local:                      # llama-server: reuse the KV cache of the unchanged prompt prefix (append-only conversation)
            self.extra.setdefault("cache_prompt", True)
        if no_think:  # llama-server forwards this to the Jinja chat template (Qwen3-style switch). Verify on your build.
            self.extra.setdefault("chat_template_kwargs", {"enable_thinking": False})

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> dict:
        body = {"model": self.model, "messages": messages, "temperature": self.temperature, "max_tokens": self.max_tokens}
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        body.update(self.extra)
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", **({"Authorization": f"Bearer {self.key}"} if self.key else {})})
        last = None
        waited = 0.0
        for attempt in range(6):
            t0 = time.time()
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    data = json.loads(r.read().decode())
                if not data.get("choices"):
                    raise KeyError("no choices in the response")
                msg = data["choices"][0]["message"]
                usage = data.get("usage") or {}
                timings = data.get("timings") or {}
                return {"message": msg, "finish_reason": data["choices"][0].get("finish_reason"),
                        "prompt_tokens": usage.get("prompt_tokens", 0), "completion_tokens": usage.get("completion_tokens", 0),
                        "latency": time.time() - t0, "gen_tps": timings.get("predicted_per_second"),
                        "prompt_tps": timings.get("prompt_per_second")}
            except urllib.error.HTTPError as e:
                body = ""
                try:
                    body = e.read().decode(errors="replace")[:400]
                except Exception:
                    pass
                if e.code in (400, 413) and any(w in body.lower() for w in CONTEXT_WORDS):
                    raise LLMContextError(f"the conversation does not fit the model's context: {body[:200]}")
                if e.code in (500, 502, 503, 504, 429) and waited < 90:
                    last = f"HTTP {e.code}: {body[:200]}"     # loading the model, busy, or overloaded: wait and retry
                    d = min(30.0, 3.0 * (attempt + 1))
                    time.sleep(d)
                    waited += d
                    continue
                raise LLMError(f"model server refused the request (HTTP {e.code}): {body[:300]}")
            except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError, KeyError) as e:
                last = e
                if attempt >= 2:
                    break
                time.sleep(1.5 * (attempt + 1))
        raise LLMError(f"model server unreachable or returned garbage at {self.base}: {last}")
