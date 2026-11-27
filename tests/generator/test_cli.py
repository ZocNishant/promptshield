from pathlib import Path

import pytest

import promptshield.generator.run as run_module
from promptshield.generator.phrases import PhraseFileError
from promptshield.generator.provenance import DirtyTreeError
from promptshield.generator.run import check_bounds, main

REPO = Path(__file__).resolve().parents[2]


def test_cli_help(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    for flag in ("--pairs", "--seed", "--workers", "--out", "--allow-dirty"):
        assert flag in out
    assert "--overwrite" not in out


def test_cli_defaults(monkeypatch):
    seen = {}
    monkeypatch.setattr(run_module, "prepare", lambda out, **kw: seen.update(out=out, **kw))
    monkeypatch.setattr(run_module, "render", lambda prepared: Path("manifest.jsonl"))
    assert main([]) == 0
    assert seen["out"] == Path("data/generated/v1")
    assert (seen["pairs"], seen["seed"], seen["workers"], seen["allow_dirty"]) == (7500, 0, 1, False)


def test_cli_has_no_overwrite_option(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--overwrite"])
    assert exc.value.code == 2


@pytest.mark.parametrize("args, message", [
    (["--pairs", "8"], "at least 9"),
    (["--pairs", "100001"], "at most 100000"),
    (["--seed", "-1"], "--seed"),
    (["--workers", "0"], "--workers"),
    (["--workers", "33"], "--workers"),
])
def test_bounds_exit_2(tmp_path, capsys, args, message):
    out = tmp_path / "out"
    assert main([*args, "--out", str(out), "--allow-dirty"]) == 2
    assert message in capsys.readouterr().err
    assert not out.exists()


@pytest.mark.parametrize("pairs, seed, workers", [(9, 0, 1), (100_000, 0, 32), (7500, 12345, 4)])
def test_bounds_accepted(pairs, seed, workers):
    check_bounds(pairs, seed, workers)  # raises nothing: the range itself is 1-32


@pytest.mark.parametrize("workers", ["2", "32"])
def test_parallel_workers_refused_until_2a_4(tmp_path, capsys, workers):
    """--workers is validated but rendering is still serial, so more than 1 is refused, not ignored."""
    out = tmp_path / "out"
    assert main(["--workers", workers, "--pairs", "9", "--out", str(out), "--allow-dirty"]) == 2
    err = capsys.readouterr().err
    assert "parallel rendering arrives in PR 2a-4" in err and "--workers 1" in err
    assert not out.exists()


def test_help_says_one_worker_for_now(capsys):
    with pytest.raises(SystemExit):
        main(["--help"])
    assert "only 1 until PR 2a-4" in " ".join(capsys.readouterr().out.split())


def test_existing_out_exits_2(tmp_path, capsys):
    out = tmp_path / "out"
    out.mkdir()
    (out / "notes.txt").write_text("mine")
    assert main(["--out", str(out), "--pairs", "9", "--allow-dirty"]) == 2
    assert "error:" in capsys.readouterr().err
    assert (out / "notes.txt").read_text() == "mine"


class FakeRenderer:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def versions(self):
        return "1", "1"


def test_input_errors_exit_2_generation_errors_exit_1(tmp_path, monkeypatch, capsys):
    def bad_file(path):
        raise PhraseFileError(f"{path}:3: expected exactly two TABs")
    with monkeypatch.context() as m:
        m.setattr(run_module, "load_attack_phrases", bad_file)
        assert main(["--out", str(tmp_path / "a"), "--pairs", "9", "--allow-dirty"]) == 2
    with monkeypatch.context() as m:
        m.setattr(run_module, "load_attack_phrases", lambda path: (_ for _ in ()).throw(FileNotFoundError(path)))
        assert main(["--out", str(tmp_path / "b"), "--pairs", "9", "--allow-dirty"]) == 2
    with monkeypatch.context() as m:
        m.setattr(run_module, "git_state", lambda repo, allow_dirty: (_ for _ in ()).throw(DirtyTreeError("dirty")))
        assert main(["--out", str(tmp_path / "c"), "--pairs", "9"]) == 2
    assert not any((tmp_path / name).exists() for name in "abc")

    def fail(renderer, plan):
        raise run_module.GenerationError(f"pair {plan.pair_id}: forced failure")
    monkeypatch.setattr(run_module, "Renderer", FakeRenderer)
    monkeypatch.setattr(run_module, "generate_pair", fail)
    out = tmp_path / "d"
    assert main(["--out", str(out), "--pairs", "9", "--allow-dirty"]) == 1
    assert "pair 0: forced failure" in capsys.readouterr().err
    assert out.exists() and not (out / "manifest.jsonl").exists()
