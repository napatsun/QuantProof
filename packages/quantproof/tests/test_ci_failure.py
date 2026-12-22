def test_ci_can_fail() -> None:
    raise AssertionError("deliberate failure to prove that CI can fail")
