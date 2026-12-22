import pytest

from pipelines.cli import main


def test_shows_help(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([]) == 0
    assert "usage: qts" in capsys.readouterr().out


def test_unknown_command_fails() -> None:
    with pytest.raises(SystemExit) as error:
        main(["daily"])
    assert error.value.code == 2
