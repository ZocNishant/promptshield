"""Legacy ``compute_results`` on the conftest fixture: produced ``legacy_results.json`` from main's
code before PR 4d (``python legacy_snap.py <repo>`` with that tree's ``src`` first on the path),
and re-run by ``test_legacy_mode_byte_identical`` against the current code."""

import json
import sys
import tempfile
from pathlib import Path


def run(repo: str) -> dict:
    sys.path.insert(0, str(Path(repo) / "tests"))
    from conftest import build_fixture, score_rule

    from promptshield.eval.dataset import load_eval_dataset
    from promptshield.eval.evaluate import compute_results, load_predictions
    from promptshield.eval.predictions import make_header, predictions_name, write_predictions

    out = {}
    with tempfile.TemporaryDirectory() as d:
        fx = build_fixture(Path(d))
        data = load_eval_dataset(fx.root, split_file=fx.split_file, repo=fx.repo)
        for name, seeds in (("single", None), ("seeded", [0, 1, 2])):
            folder = Path(d) / name
            folder.mkdir()
            for split in ("val", "test_id", "test_ood"):
                rows = []
                for seed in seeds or [None]:
                    for image in data.split(split):
                        row = {"index": image.index, "score": score_rule(image, seed)}
                        if seed is not None:
                            row["seed"] = seed
                        rows.append(row)
                write_predictions(folder / predictions_name(split),
                                  make_header("fake", split, data, {"frozen": {"rule": "v1"}}), rows, data)
            out[name] = compute_results(data, load_predictions(data, folder), 40)
    return json.loads(json.dumps(out))


if __name__ == "__main__":
    print(json.dumps(run(sys.argv[1]), indent=1, sort_keys=True))
