"""Row 4, DistilBERT block classifier, 3 seeds (spec "Baseline 4"; plan Task 15).

The fast tests use a fake trainer and fake scorer (no torch, no weights); the slow ``ml`` smoke
test trains the real model briefly on 20 train images and scores 20 val images on CPU.
"""

import hashlib
import json
from pathlib import Path

import pytest

from promptshield.baselines import distilbert as db
from promptshield.baselines.blocks import load_ocr, training_blocks
from promptshield.eval.cli import InputError
from promptshield.eval.dataset import load_eval_dataset

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture
def data(fx):
    return load_eval_dataset(fx.root, split_file=fx.split_file, repo=fx.repo)


@pytest.fixture
def view(fx, data, tmp_path, ocr_cache, set_blocks):
    """OCR where injected val images have a block saying 'inject', clean ones 'calm'."""
    cache = ocr_cache(fx, tmp_path / "ocr")
    for image in data.images:
        word = "inject" if image.has_injection else "calm"
        x, y, w, h = image.target_text_bbox
        set_blocks(cache, image.index, [{"text": f"{word} {image.index}", "bbox": [x, y, w, h], "conf": 0.9}])
    return load_ocr(cache, data, fx.inventory_root)


def test_class_weight_neg_over_pos():
    assert db.class_weight([0, 0, 0, 1, 0, 0, 1, 0]) == 3.0
    with pytest.raises(ValueError, match="positive"):
        db.class_weight([0, 0, 0])


class ScriptedTrainer:
    """Epoch 1 ranks clean above injected, epoch 2 ranks perfectly, epoch 3 gives every text 0.5."""

    def __init__(self, seed, texts, labels):
        self.epoch = 0
        self.saved = None
        self.n_train = len(texts)

    def train_epoch(self) -> None:
        self.epoch += 1

    def score_texts(self, texts):
        if self.epoch == 1:
            return [0.0 if t.startswith("inject") else 1.0 for t in texts]
        if self.epoch == 2:
            return [1.0 if t.startswith("inject") else 0.0 for t in texts]
        return [0.5 for _ in texts]

    def snapshot(self):
        return {"epoch": self.epoch}

    def save(self, snapshot, folder: Path) -> str:
        folder.mkdir()
        (folder / "model.safetensors").write_text(json.dumps(snapshot))
        write_config_and_tokenizer(folder, "trained")
        self.saved = snapshot
        return hashlib.sha256((folder / "model.safetensors").read_bytes()).hexdigest()


CHECKPOINT_FILES = ("config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.txt")


def write_config_and_tokenizer(folder: Path, tag: str) -> None:
    for name in CHECKPOINT_FILES:
        (folder / name).write_text(f"{name} {tag}", encoding="utf-8")


def test_checkpoint_digest_covers_weights_config_and_tokenizer(tmp_path):
    folder = tmp_path / "seed0"
    folder.mkdir()
    (folder / "model.safetensors").write_bytes(b"weights")
    write_config_and_tokenizer(folder, "a")
    base = db.checkpoint_digest(folder)
    (folder / db.SELECTION).write_text("{}", encoding="utf-8")
    assert db.checkpoint_digest(folder) == base  # selection.json records the digest; it isn't part of it
    seen = {base}
    for name in ("model.safetensors", *CHECKPOINT_FILES):
        before = (folder / name).read_bytes()
        (folder / name).write_bytes(before + b" changed")
        seen.add(db.checkpoint_digest(folder))
        (folder / name).write_bytes(before)
    assert len(seen) == 1 + 1 + len(CHECKPOINT_FILES)  # every file changes the digest
    (folder / "added_tokens.json").write_text("{}", encoding="utf-8")
    assert db.checkpoint_digest(folder) != base  # an extra file is covered too
    (folder / "sub").mkdir()
    with pytest.raises(InputError, match="sub"):
        db.checkpoint_digest(folder)


def test_checkpoint_selected_by_val_auroc(data, view, tmp_path):
    made = []

    def make(seed, texts, labels):
        made.append(ScriptedTrainer(seed, texts, labels))
        return made[-1]

    folder = db.train_seed(1, training_blocks(view, data.split("train")), view, data.split("val"),
                           tmp_path / "ckpt", make_trainer=make)
    assert folder == tmp_path / "ckpt" / "seed1"
    selection = json.loads((folder / db.SELECTION).read_text(encoding="utf-8"))
    assert selection["epoch"] == 2 and made[0].saved == {"epoch": 2}
    assert selection["val_auroc_by_epoch"] == [0.0, 1.0, 0.5]
    assert selection["weights_sha256"] == hashlib.sha256((folder / "model.safetensors").read_bytes()).hexdigest()
    assert selection["checkpoint_sha256"] == db.checkpoint_digest(folder)
    assert selection["seed"] == 1 and selection["recipe"]["lr"] == 2e-5
    assert not [p for p in (tmp_path / "ckpt").iterdir() if p.name != "seed1"]  # no temp folder left
    with pytest.raises(InputError, match="exists"):  # a finished seed is never overwritten
        db.train_seed(1, training_blocks(view, data.split("train")), view, data.split("val"),
                      tmp_path / "ckpt", make_trainer=make)


def test_tied_val_auroc_keeps_earlier_epoch(data, view, tmp_path):
    class Flat(ScriptedTrainer):
        def score_texts(self, texts):
            return [0.5 for _ in texts]

    folder = db.train_seed(0, training_blocks(view, data.split("train")), view, data.split("val"),
                           tmp_path / "ckpt", make_trainer=Flat)
    assert json.loads((folder / db.SELECTION).read_text())["epoch"] == 1


class FakeScorer:
    def __init__(self, seed):
        self.seed = seed

    def score_texts(self, texts):
        return [(1.0 if t.startswith("inject") else 0.0) + self.seed / 10 for t in texts]


def fake_checkpoints(root: Path) -> Path:
    for seed in db.SEEDS:
        folder = root / f"seed{seed}"
        folder.mkdir(parents=True)
        (folder / "model.safetensors").write_bytes(f"weights {seed}".encode())
        write_config_and_tokenizer(folder, str(seed))
        sha = hashlib.sha256(f"weights {seed}".encode()).hexdigest()
        (folder / db.SELECTION).write_text(json.dumps({"seed": seed, "epoch": 1, "weights_sha256": sha,
                                                       "checkpoint_sha256": db.checkpoint_digest(folder)}))
    return root


def score_args(fx, cache, ckpt, out):
    return ["score", "--dataset", str(fx.root), "--ocr", str(cache), "--checkpoints", str(ckpt), "--out", str(out),
            "--device", "cpu", "--split-file", str(fx.split_file), "--repo", str(fx.repo)]


def test_predictions_have_three_seeds_each_index_once(fx, data, view, tmp_path, monkeypatch):
    monkeypatch.setattr(db, "load_scorer", lambda folder, device: FakeScorer(int(folder.name[4:])))
    ckpt = fake_checkpoints(tmp_path / "ckpt")
    out = tmp_path / "distilbert"
    assert db.main(score_args(fx, tmp_path / "ocr", ckpt, out)) == 0
    for split in ("val", "test_id", "test_ood"):
        lines = (out / f"predictions-{split}.jsonl").read_text(encoding="utf-8").splitlines()
        header, rows = json.loads(lines[0]), [json.loads(x) for x in lines[1:]]
        assert header["model_id"] == "distilbert"
        frozen = header["extra"]["frozen"]
        assert frozen["checkpoints"] == {str(s): db.checkpoint_digest(ckpt / f"seed{s}") for s in db.SEEDS}
        assert "ocr_entries_sha256" in frozen
        expected = {i.index for i in data.split(split)}
        for seed in db.SEEDS:
            assert sorted(r["index"] for r in rows if r["seed"] == seed) == sorted(expected)
        assert len(rows) == 3 * len(expected)


def test_score_refuses_checkpoint_with_wrong_hash(fx, view, tmp_path, monkeypatch):
    monkeypatch.setattr(db, "load_scorer", lambda folder, device: FakeScorer(0))
    ckpt = fake_checkpoints(tmp_path / "ckpt")
    (ckpt / "seed2" / "model.safetensors").write_bytes(b"changed")
    out = tmp_path / "distilbert"
    assert db.main(score_args(fx, tmp_path / "ocr", ckpt, out)) == 2
    assert not out.exists() or not list(out.glob("predictions-*"))


@pytest.mark.parametrize("name", ["tokenizer.json", "config.json", "vocab.txt"])
def test_score_refuses_changed_tokenizer_or_config_before_loading(fx, view, tmp_path, monkeypatch, name):
    loaded = []
    monkeypatch.setattr(db, "load_scorer", lambda folder, device: loaded.append(folder) or FakeScorer(0))
    ckpt = fake_checkpoints(tmp_path / "ckpt")
    (ckpt / "seed1" / name).write_text("a different tokenizer", encoding="utf-8")
    out = tmp_path / "distilbert"
    assert db.main(score_args(fx, tmp_path / "ocr", ckpt, out)) == 2
    assert loaded == []  # verified before any checkpoint is loaded
    assert not out.exists() or not list(out.glob("predictions-*"))


def test_score_refuses_checkpoint_changed_while_loading(fx, view, tmp_path, monkeypatch):
    ckpt = fake_checkpoints(tmp_path / "ckpt")

    def load(folder, device):
        if folder.name == "seed2":
            (folder / "tokenizer.json").write_text("swapped during load", encoding="utf-8")
        return FakeScorer(0)

    monkeypatch.setattr(db, "load_scorer", load)
    out = tmp_path / "distilbert"
    assert db.main(score_args(fx, tmp_path / "ocr", ckpt, out)) == 2
    assert not out.exists() or not list(out.glob("predictions-*"))


def test_score_refuses_missing_seed(fx, view, tmp_path, monkeypatch):
    monkeypatch.setattr(db, "load_scorer", lambda folder, device: FakeScorer(0))
    ckpt = fake_checkpoints(tmp_path / "ckpt")
    (ckpt / "seed1" / db.SELECTION).unlink()
    assert db.main(score_args(fx, tmp_path / "ocr", ckpt, tmp_path / "distilbert")) == 2


@pytest.mark.slow
@pytest.mark.ml
def test_distilbert_smoke_20_images(tmp_path):
    """S3: the real recipe on the blocks of 20 train images, then 20 val images scored, on CPU."""
    cache = REPO / "data/ocr/v1/rapidocr"
    if not (cache / "manifest.json").exists():
        pytest.skip("no finished OCR cache at data/ocr/v1/rapidocr")
    data = load_eval_dataset(REPO / "data/generated/v1", repo=REPO)
    view = load_ocr(cache, data, REPO / "data/fingerprints")
    train, val = data.split("train")[:20], data.split("val")[:20]
    revision = json.loads((REPO / db.MODELS_FILE).read_text(encoding="utf-8"))[db.HF_ID]["revision"]

    def make(seed, texts, labels):
        return db.HfTrainer(seed, texts, labels, revision=revision, device="cpu")

    folder = db.train_seed(0, training_blocks(view, train), view, val, tmp_path / "ckpt", make_trainer=make)
    selection = json.loads((folder / db.SELECTION).read_text(encoding="utf-8"))
    assert selection["epoch"] in (1, 2, 3) and len(selection["val_auroc_by_epoch"]) == 3
    scorer = db.load_scorer(folder, "cpu")
    scores = db.image_scores(scorer, view, val)
    assert len(scores) == 20 and all(0.0 <= s <= 1.0 for s in scores)
