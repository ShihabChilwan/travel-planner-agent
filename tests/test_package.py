"""Smoke tests: the package installs, exposes its version and runs its entry point."""

import travel_planner


def test_version_is_set() -> None:
    assert travel_planner.__version__ == "0.1.0"


def test_main_prints_name_and_version(capsys) -> None:
    travel_planner.main()
    assert capsys.readouterr().out.strip() == f"travel-planner {travel_planner.__version__}"
