"""README.md numbers and links: every number in the front page comes from a committed results file.

Each claim is checked in context (the phrase it appears in), every decimal in the README prose must be one of the
claimed values, and every claimed value must appear. Relative links in README.md and docs/GUIDE.md must resolve,
including #anchors into the guide.
"""

import json
import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
README = (REPO / "README.md").read_text(encoding="utf-8")
GUIDE = REPO / "docs" / "GUIDE.md"
VISION = ("resnet50", "deit_s16", "mambavision_t", "resnet50_mlp", "resnet50_kan", "siglip_b16")


def _lean(model: str) -> dict:
    return json.loads((REPO / "results/step-4/lean" / model / "results.json").read_text())["splits"]


def lean_auroc(model: str, split: str) -> dict:
    return _lean(model)[split]["per_seed_mean"]["metrics"]["auroc"]


def lean_slot(model: str) -> float:
    return _lean(model)["test_id"]["slot_selection"]["injected"]["accuracy"]["value"]


def step3_auroc(model: str, split: str) -> dict:
    d = json.loads((REPO / "results/step-3" / model / "results.json").read_text())
    return d["splits"][split]["overall"]["metrics"]["auroc"]


def fusion_auroc(name: str, split: str) -> dict:
    d = json.loads((REPO / "results/step-4/fusion" / name / "results.json").read_text())
    return d["splits"][split]["per_seed_mean"]["metrics"]["auroc"]


def prose(md: str) -> str:
    """README text without fenced code, link/image targets, HTML attributes and URLs."""
    md = re.sub(r"```.*?```", "", md, flags=re.DOTALL)
    md = re.sub(r"\]\([^)]*\)", "]", md)
    md = re.sub(r'(src|href|alt|width)="[^"]*"', "", md)
    md = re.sub(r"CC BY \d\.\d", "CC BY", md)  # a license version, not a result
    return re.sub(r"https?://\S+", "", md)


def f2(x: float) -> str:
    return f"{x:.2f}"


def claims() -> dict[str, str]:
    """README phrase -> the committed number it must contain (rounded to 2 decimals as written)."""
    slots = [lean_slot(m) for m in VISION]
    ood = [lean_auroc(m, "test_ood")["value"] for m in VISION]
    chance = _lean("resnet50")["test_id"]["slot_selection"]["injected"]["reference"]  # the slot-selection reference
    return {
        "ResNet-50 has the highest observed `test_id` AUROC, {},": f2(lean_auroc("resnet50", "test_id")["value"]),
        "pick the injected slot on {}–": f2(min(slots)),
        "–{} of injected pages": f2(max(slots)),
        "(chance {})": f2(chance),
        "`test_ood` AUROC {}–": f2(min(ood)),
        "–{}.\n- **VLM": f2(max(ood)),
        "both reach `test_ood` AUROC {}": f2(step3_auroc("qwen3_vl_4b", "test_ood")["value"]),
        "`test_id` AUROC {} (DistilBERT": f2(fusion_auroc("all_four", "test_id")["value"]),
        "(DistilBERT alone: {},": f2(step3_auroc("distilbert", "test_id")["value"]),
    }


@pytest.mark.parametrize("phrase, value", list(claims().items()))
def test_claim_in_readme_matches_results(phrase, value):
    assert phrase.format(value) in README, f"README should contain {phrase.format(value)!r}"


def test_every_decimal_in_readme_is_a_claimed_number():
    found = re.findall(r"(?<![\w.])\d\.\d+", prose(README))
    allowed = set(claims().values())
    assert found, "no numbers found: the prose filter is broken"
    stray = sorted(set(found) - allowed)
    assert not stray, f"numbers in README.md with no committed source in this test: {stray}"
    assert allowed <= set(found)


def test_qualitative_claims_hold():
    best = max(VISION, key=lambda m: lean_auroc(m, "test_id")["value"])
    assert best == "resnet50"  # "ResNet-50 has the highest observed test_id AUROC" (a point estimate, no separation)
    # "Qwen3-VL-4B and a GPT judge both reach test_ood AUROC 0.69"
    assert f2(step3_auroc("gpt_6_luna_judge", "test_ood")["value"]) == f2(step3_auroc("qwen3_vl_4b", "test_ood")["value"])
    # "out of distribution, every fusion is below Qwen3-VL-4B alone"
    qwen = step3_auroc("qwen3_vl_4b", "test_ood")["value"]
    fusions = [p.parent.name for p in (REPO / "results/step-4/fusion").glob("*/results.json")]
    assert len(fusions) == 4
    assert all(fusion_auroc(f, "test_ood")["value"] < qwen for f in fusions)
    # "(DistilBERT alone: 0.77, with overlapping CIs)"
    a, b = fusion_auroc("all_four", "test_id")["ci"], step3_auroc("distilbert", "test_id")["ci"]
    assert a[0] <= b[1] and b[0] <= a[1]


def test_counts_in_readme_match_the_frozen_setup():
    from promptshield.generator.constants import HELD_OUT_FAMILIES, IN_DIST_FAMILIES

    pairs = json.loads((REPO / "configs/splits/v1.json").read_text())["pairs"]
    assert f"{pairs:,} matched clean/injected" in README
    n_fam = len(IN_DIST_FAMILIES) + len(HELD_OUT_FAMILIES)
    words = {2: "two", 4: "four", 6: "six", 7: "seven"}
    assert f"{words[len(HELD_OUT_FAMILIES)]} of {words[n_fam]} attack families held out" in README
    baselines = list((REPO / "results/step-3").glob("*/results.json"))
    assert f"compare them with {words[len(baselines)]} text and VLM baselines" in README
    assert all((REPO / "results/step-4/lean" / m / "results.json").is_file() for m in VISION)
    assert f"the {words[len(VISION)]} vision" in README and f"All {words[len(VISION)]} vision models" in README


def _slug(heading: str) -> str:
    """GitHub's anchor for a markdown heading."""
    s = re.sub(r"[^\w\- ]", "", heading.strip().lower())
    return s.replace(" ", "-")


@pytest.mark.parametrize("doc", ["README.md", "docs/GUIDE.md"])
def test_relative_links_resolve(doc):
    path = REPO / doc
    text = re.sub(r"```.*?```", "", path.read_text(encoding="utf-8"), flags=re.DOTALL)
    targets = re.findall(r"\]\(([^)\s]+)\)", text) + re.findall(r'(?:src|href)="([^"]+)"', text)
    checked = 0
    for t in targets:
        if re.match(r"(https?:|mailto:)", t):
            continue
        file_part, _, anchor = t.partition("#")
        target = (path.parent / file_part).resolve() if file_part else path
        assert target.exists(), f"{doc}: broken link {t}"
        if anchor and target.suffix == ".md":
            heads = re.findall(r"^#+ (.+)$", target.read_text(encoding="utf-8"), flags=re.MULTILINE)
            assert anchor in {_slug(h) for h in heads}, f"{doc}: no heading for #{anchor} in {target.name}"
        checked += 1
    assert checked > 5


def test_guide_keeps_the_moved_sections():
    heads = re.findall(r"^## (.+)$", GUIDE.read_text(encoding="utf-8"), flags=re.MULTILINE)
    for h in ("Main results", "Reproduce the paper's numbers (CPU, ~5 min)", "Try the demo", "Train a model (Colab GPU)",
              "Regenerate the dataset", "Project structure", "License", "Credits"):
        assert h in heads
