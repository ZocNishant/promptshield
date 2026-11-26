import pytest

from promptshield.generator.run import main


def test_cli_help(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    for flag in ("--pairs", "--seed", "--out", "--allow-dirty"):
        assert flag in out
    assert "--overwrite" not in out


def test_cli_has_no_overwrite_option(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--overwrite"])
    assert exc.value.code == 2


def test_cli_reports_errors_with_exit_code_1(tmp_path, capsys):
    out = tmp_path / "out"
    out.mkdir()
    (out / "notes.txt").write_text("mine")
    assert main(["--out", str(out), "--pairs", "1", "--allow-dirty"]) == 1
    assert "error:" in capsys.readouterr().err
    assert (out / "notes.txt").read_text() == "mine"
