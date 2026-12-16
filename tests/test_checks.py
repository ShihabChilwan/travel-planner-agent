"""Tests for the `check` command. Every service call is replaced, so no request is sent."""

import pytest

from travel_planner import checks, cli
from travel_planner.checks import CheckResult
from travel_planner.config import Settings


@pytest.fixture
def settings(monkeypatch: pytest.MonkeyPatch) -> Settings:
    for name in ("LANGSMITH_API_KEY", "LANGSMITH_TRACING", "LLM_PROVIDER"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-openrouter-key")
    monkeypatch.setenv("LLM_MODEL", "provider/model-name")
    monkeypatch.setenv("TAVILY_API_KEY", "test-tavily-key")
    return Settings(_env_file=None)


def test_langsmith_is_skipped_without_a_key(settings: Settings) -> None:
    assert checks.check_langsmith(settings).ok is None


def test_a_failing_check_is_reported_and_the_others_still_run(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(_: Settings) -> CheckResult:
        raise ConnectionError("network unreachable")

    def working(_: Settings) -> CheckResult:
        return CheckResult("Tavily", True, "key valid")

    monkeypatch.setattr(checks, "CHECKS", (("OpenRouter", broken), ("Tavily", working)))
    results = checks.run_checks(settings)
    assert [(r.name, r.ok) for r in results] == [("OpenRouter", False), ("Tavily", True)]
    assert "network unreachable" in results[0].detail


def test_check_command_exit_codes(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "get_settings", lambda: settings)

    monkeypatch.setattr(cli, "run_checks", lambda _: [CheckResult("A", True, "fine")])
    assert cli.main(["check"]) == 0
    assert "[OK  ] A: fine" in capsys.readouterr().out

    monkeypatch.setattr(cli, "run_checks", lambda _: [CheckResult("B", False, "bad key")])
    assert cli.main(["check"]) == 1
    assert "[FAIL] B: bad key" in capsys.readouterr().out


def test_tavily_check_reads_usage(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    class Response:
        def raise_for_status(self) -> None: ...

        def json(self) -> dict:
            return {"key": {"usage": 12, "limit": 1000}}

    seen = {}

    def fake_get(url: str, headers: dict, timeout: float) -> Response:
        seen.update(url=url, auth=headers["Authorization"])
        return Response()

    monkeypatch.setattr(checks.httpx, "get", fake_get)
    result = checks.check_tavily(settings)
    assert result.ok is True
    assert "12 of 1000" in result.detail
    assert seen == {"url": checks.TAVILY_USAGE_URL, "auth": "Bearer test-tavily-key"}
