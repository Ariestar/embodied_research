from force_estimator.selfcheck import main


def test_selfcheck_returns_zero() -> None:
    assert main(["--case", "synthetic"]) == 0
