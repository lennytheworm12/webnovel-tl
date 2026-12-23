"""Tests for scripts/run_gemini_bench.py API key loading, retry backend, and syntax."""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
from typing import Any

import pytest

_ROOT = Path(__file__).resolve().parents[1]


def _load_gemini_bench_module() -> Any:
    script_path = _ROOT / "scripts" / "run_gemini_bench.py"
    spec = importlib.util.spec_from_file_location("run_gemini_bench", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_run_gemini_bench_script_syntax() -> None:
    src = (_ROOT / "scripts" / "run_gemini_bench.py").read_text(encoding="utf-8")
    ast.parse(src)


def test_load_api_key_prefers_env_then_dotenv_and_errors_when_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod = _load_gemini_bench_module()
    env_file = tmp_path / ".env"
    env_file.write_text("# comment\nOTHER=1\nGEMINI_API_KEY=\"from-dotenv-key\"\n", encoding="utf-8")

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert mod.load_api_key(env_file) == "from-dotenv-key"

    monkeypatch.setenv("GEMINI_API_KEY", "from-env-key")
    assert mod.load_api_key(env_file) == "from-env-key"

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY not found"):
        mod.load_api_key(tmp_path / "missing.env")


class _TransientApiError(RuntimeError):
    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code


class _FakeUsage:
    total_input_tokens = 12
    total_output_tokens = 8
    total_tokens = 20


class _FakeInteraction:
    output_text = "  [1] Hello world.  "
    usage = _FakeUsage()


def test_gemini_interactions_backend_calls_store_false_and_retries_transient() -> None:
    mod = _load_gemini_bench_module()
    calls: list[dict[str, Any]] = []
    sleeps: list[float] = []

    class _FakeInteractionsResource:
        def create(self, **kwargs: Any) -> Any:
            calls.append(kwargs)
            if len(calls) == 1:
                raise _TransientApiError(429, "rate limit")
            return _FakeInteraction()

    class _FakeClient:
        interactions = _FakeInteractionsResource()

    backend = mod._GeminiInteractionsBackend(
        _FakeClient(),
        "gemini-4-hydrogen",
        max_output_tokens=1024,
        timeout_s=60.0,
        max_retries=2,
        backoff_base_s=0.5,
        sleep_fn=sleeps.append,
    )
    out = backend.complete("System instructions", "User prompt")

    assert out == "[1] Hello world."
    assert len(calls) == 2
    assert sleeps == [0.5]
    assert calls[1]["model"] == "gemini-4-hydrogen"
    assert calls[1]["system_instruction"] == "System instructions"
    assert calls[1]["input"] == "User prompt"
    assert calls[1]["store"] is False
    assert calls[1]["generation_config"] == {"max_output_tokens": 1024}
    assert backend.request_count == 1
    assert backend.total_tokens == 20


def test_is_transient_error_rejects_billing_and_free_tier_limits() -> None:
    mod = _load_gemini_bench_module()
    assert mod._is_transient_error(_TransientApiError(429, "Temporary rate limit")) is True
    assert mod._is_transient_error(
        _TransientApiError(429, "Rate limit exceeded (limit: 20 requests per day on Free Tier).")
    ) is False
    assert mod._is_transient_error(
        _TransientApiError(402, "payment_required: Your prepayment credits are depleted.")
    ) is False

