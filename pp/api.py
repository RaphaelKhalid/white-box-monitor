"""Addendum 14: one small client for the Anthropic API calls of the dataset build (writer of constructed attempts,
final answers, judge). Claude Haiku 5.5. Every call is counted in a ledger file; a script stops at its own cap.
Raphael's word of 2026-12-02: API output may enter probe training data. It never enters data that trains a model."""
import json
import os
import subprocess
import threading

MODEL = "claude-haiku-5-5"
PRICE_IN, PRICE_OUT = 0.10, 0.50  # $ per million tokens


def user_env(name):
    """An environment variable, from this process or from the Windows user level. Never printed."""
    v = os.environ.get(name)
    if not v:
        v = subprocess.run(["powershell", "-NoProfile", "-Command", f"[Environment]::GetEnvironmentVariable('{name}','User')"],
                           capture_output=True, text=True).stdout.strip()
    return v


class Api:
    def __init__(self, ledger, max_usd):
        import anthropic
        key = user_env("ANTHROPIC_API_KEY")
        assert key, "no ANTHROPIC_API_KEY in the environment or at the user level"
        ws = user_env("ANTHROPIC_WORKSPACE_ID")
        self.client = anthropic.Anthropic(api_key=key, base_url="https://api.anthropic.com", max_retries=8,
                                          default_headers={"anthropic-workspace-id": ws} if ws else None)
        self.ledger, self.max_usd, self.lock = ledger, max_usd, threading.Lock()
        self.n = json.load(open(ledger, encoding="utf-8")) if os.path.exists(ledger) else {"model": MODEL, "calls": 0, "tokens_in": 0, "tokens_out": 0, "usd": 0.0}

    def call(self, prompt, max_tokens, system=None):
        """(text, request id). Raises when the script's cap is reached. The SDK version in use takes no sampling settings."""
        with self.lock:
            assert self.n["usd"] < self.max_usd, f"spend cap reached: ${self.n['usd']:.3f} of ${self.max_usd}"
        kw = {"system": system} if system else {}
        r = self.client.messages.create(model=MODEL, max_tokens=max_tokens, messages=[{"role": "user", "content": prompt}], **kw)
        with self.lock:
            self.n["calls"] += 1; self.n["tokens_in"] += r.usage.input_tokens; self.n["tokens_out"] += r.usage.output_tokens
            self.n["usd"] = self.n["tokens_in"] / 1e6 * PRICE_IN + self.n["tokens_out"] / 1e6 * PRICE_OUT
            if self.n["calls"] % 20 == 0:
                self.save()
        return "".join(b.text for b in r.content if b.type == "text"), r.id

    def save(self):
        json.dump(self.n, open(self.ledger + ".tmp", "w", encoding="utf-8", newline="\n"), indent=1)
        os.replace(self.ledger + ".tmp", self.ledger)

    def close(self):
        with self.lock:
            self.save()
        return dict(self.n)
