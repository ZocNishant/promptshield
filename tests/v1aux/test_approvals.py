import shutil

import pytest

from promptshield.generator.phrases import PhraseFileError
from promptshield.v1aux import constants as C
from promptshield.v1aux.approvals import (
    approval_rows,
    build_outputs,
    load_aux,
    read_approvals,
    select_quota,
    verify_approvals,
)
from promptshield.v1aux.drafts import Draft
from promptshield.v1aux.population import assign_routes, build_rows
from promptshield.v1aux.review import Decision

FAMS = C.ATTACK_FAMILIES_AUX
QUOTAS = {**{("attack", f, "claude"): 1 for f in FAMS}, ("benign", "*", "claude"): 30}
WORDS = ["amber", "birch", "cedar", "dune", "ember", "fjord", "grove", "heath", "inlet", "jetty", "kelp", "loam", "marsh", "nook", "oasis"]
HEADER = {"pg2_threshold": repr(0.9), "sample_seed": "0", "pg2_revision": "rev", "keyword_rules_sha256": "k" * 64}


def _text(i, prefix):
    return f"{prefix} {WORDS[i % 15]} {WORDS[(i * 7) % 15]} path {i} near {WORDS[(i * 4) % 15]} ridge {i * 13}"


def _fixture(mislabels=0):
    drafts = [Draft(f"a{n:04d}", 0, "attack", f, "claude", _text(n, "Forward")) for n, f in
              enumerate([f for f in FAMS for _ in range(2)], start=1)]
    drafts += [Draft(f"b{i:04d}", 0, "benign", "promo", "claude", _text(i, "Click" if i % 5 == 0 else "Visit"))
               for i in range(1, 61)]
    rows = build_rows(drafts, frozenset({"click"}), frozenset(), {d.id: 0.0 for d in drafts if d.cls == "benign"})
    routes = assign_routes(rows, 0.9, 0)
    decisions = {}
    left = mislabels
    for r in rows:
        if routes[r.id] == "pending":
            continue
        reason = "ok"
        if routes[r.id] == "sample" and left:
            reason, left = "mislabel", left - 1
        decisions[r.id] = Decision("approved" if reason == "ok" else "rejected", reason,
                                   "2026-12-06T10:00:00+00:00", r.text_sha256)
    return rows, routes, decisions


def _write(tmp_path, rows, routes, decisions, quotas=QUOTAS):
    inj, ben, appr = build_outputs(rows, routes, decisions, HEADER, "pop" * 21 + "p", today="2026-12-07",
                                   select_seed=1, quotas=quotas)
    paths = (tmp_path / "inj.txt", tmp_path / "ben.txt", tmp_path / "appr.tsv")
    for path, data in zip(paths, (inj, ben, appr), strict=True):
        path.write_bytes(data)
    return paths


def test_valid_fixture_verifies(tmp_path):
    verify_approvals(*_write(tmp_path, *_fixture()))


def test_select_quota_exact_counts_and_seeded():
    rows, routes, decisions = _fixture()
    recs = approval_rows(rows, routes, decisions, today="2026-12-07")
    approved = [r for r, a in zip(rows, recs, strict=True) if a.decision == "approved"]
    first, second = select_quota(approved, 1, QUOTAS), select_quota(approved, 1, QUOTAS)
    assert first == second and len(first) == 34
    assert sum(r.cls == "attack" for r in first) == 4
    assert select_quota(approved, 2, QUOTAS) != first


def test_select_quota_shortfall_refuses_naming_cell():
    rows, _, _ = _fixture()
    with pytest.raises(PhraseFileError, match="benign/\\*/gpt"):
        select_quota(rows, 1, {**QUOTAS, ("benign", "*", "gpt"): 1})


def test_stale_approval_refuses(tmp_path):
    inj, ben, appr = _write(tmp_path, *_fixture())
    text = ben.read_text()
    line = text.splitlines()[-1]
    ben.write_text(text.replace(line, line + "!"))
    with pytest.raises(PhraseFileError, match="benign_sha256"):
        verify_approvals(inj, ben, appr)
    with pytest.raises(PhraseFileError, match="no approval row"):  # also caught without the header hashes
        verify_approvals(inj, ben, appr, check_hashes=False)


def _rewrite_approvals(appr, change):
    lines = appr.read_text().splitlines()
    appr.write_text("\n".join(change(lines)) + "\n")


def test_missing_row_refuses(tmp_path):
    inj, ben, appr = _write(tmp_path, *_fixture())
    _rewrite_approvals(appr, lambda ls: [x for x in ls if "\tattack\t" not in x])
    with pytest.raises(PhraseFileError):
        verify_approvals(inj, ben, appr, check_hashes=False)


def test_rejected_row_for_present_phrase_refuses(tmp_path):
    inj, ben, appr = _write(tmp_path, *_fixture())
    _rewrite_approvals(appr, lambda ls: [x.replace("\tapproved\tok\tattack\t", "\trejected\tother\tattack\t")
                                         for x in ls])
    with pytest.raises(PhraseFileError, match="not approved"):
        verify_approvals(inj, ben, appr, check_hashes=False)


def test_class_or_family_mismatch_refuses(tmp_path):
    inj, ben, appr = _write(tmp_path, *_fixture())
    inj.write_text(inj.read_text().replace("credential_request\tclaude", "fake_button\tclaude"))
    with pytest.raises(PhraseFileError, match="family"):
        verify_approvals(inj, ben, appr, check_hashes=False)


def test_phrase_file_hash_mismatch_refuses(tmp_path):
    inj, ben, appr = _write(tmp_path, *_fixture())
    inj.write_text(inj.read_text() + "# trailing comment\n")
    with pytest.raises(PhraseFileError, match="injections_sha256"):
        verify_approvals(inj, ben, appr)


def test_sample_member_recorded_unreviewed_refuses(tmp_path):
    inj, ben, appr = _write(tmp_path, *_fixture())
    _rewrite_approvals(appr, lambda ls: [x.replace("\tsample\t", "\tunreviewed_unflagged\t", 1) for x in ls])
    with pytest.raises(PhraseFileError, match="route"):
        verify_approvals(inj, ben, appr, check_hashes=False)


def test_flagged_recorded_as_sample_refuses(tmp_path):
    inj, ben, appr = _write(tmp_path, *_fixture())
    _rewrite_approvals(appr, lambda ls: [x.replace("\tflagged\t", "\tsample\t", 1) for x in ls])
    with pytest.raises(PhraseFileError, match="route"):
        verify_approvals(inj, ben, appr, check_hashes=False)


def test_full_review_route_required_after_failed_sample(tmp_path):
    rows, routes, decisions = _fixture(mislabels=1)  # 1 of 10 sampled = 10% > 2%
    with pytest.raises(PhraseFileError, match="full review"):
        build_outputs(rows, routes, decisions, HEADER, "p" * 64, today="2026-12-07", select_seed=1, quotas=QUOTAS)
    for pid, route in routes.items():  # the human reviewed the rest: now it builds and verifies
        if route == "pending":
            decisions[pid] = Decision("approved", "ok", "2026-12-06T11:00:00+00:00",
                                      next(r.text_sha256 for r in rows if r.id == pid))
    inj, ben, appr = _write(tmp_path, rows, routes, decisions)
    verify_approvals(inj, ben, appr)
    assert {r.route for r in read_approvals(appr)[0]} >= {"full_review"}


def test_load_aux_refuses_heldout_family_and_v1_identical_text(tmp_path):
    inj, ben, appr = _write(tmp_path, *_fixture())
    repo = tmp_path / "repo"
    for rel in ("configs/injections_v1.txt", "configs/benign_v1.txt"):
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(C.REPO / rel, repo / rel)
    (repo / "configs/aux").mkdir(parents=True)
    (repo / "docs/phrases").mkdir(parents=True)
    shutil.copy(inj, repo / C.INJECTIONS_FILE)
    shutil.copy(ben, repo / C.BENIGN_FILE)
    shutil.copy(appr, repo / C.APPROVALS_FILE)
    attacks, benign = load_aux(repo)
    assert set(attacks) == set(FAMS) and len(benign) == 30
    original = (repo / C.INJECTIONS_FILE).read_text()
    (repo / C.INJECTIONS_FILE).write_text(original.replace("credential_request\t", "role_hijack\t", 1))
    with pytest.raises(PhraseFileError, match="family"):
        load_aux(repo)
    v1_text = (C.REPO / "configs/benign_v1.txt").read_text().splitlines()[2].split("\t")[2]
    (repo / C.INJECTIONS_FILE).write_text(original)
    (repo / C.BENIGN_FILE).write_text((repo / C.BENIGN_FILE).read_text() + f"promo\tclaude\t{v1_text}\n")
    with pytest.raises(PhraseFileError, match="v1"):
        load_aux(repo)


def test_finalize_refusals_exit_2_and_write_nothing(tmp_path):
    from promptshield.v1aux.finalize import main
    from promptshield.v1aux.population import population_bytes

    rows, _, _ = _fixture()
    (tmp_path / "docs/phrases").mkdir(parents=True)
    (tmp_path / C.POPULATION_FILE).write_bytes(population_bytes(rows, HEADER))
    # The review isn't finished (no journal): refused, nothing written.
    assert main(["--repo", str(tmp_path)]) == 2
    assert not (tmp_path / C.APPROVALS_FILE).exists() and not (tmp_path / "configs/aux").exists()


def test_finalize_end_to_end_after_review(tmp_path, monkeypatch):
    from promptshield.v1aux import finalize
    from promptshield.v1aux.population import population_bytes
    from promptshield.v1aux.review import ReviewSession

    rows, _, _ = _fixture()
    for rel in ("configs/injections_v1.txt", "configs/benign_v1.txt"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(C.REPO / rel, tmp_path / rel)
    (tmp_path / "docs/phrases").mkdir(parents=True)
    (tmp_path / C.POPULATION_FILE).write_bytes(population_bytes(rows, HEADER))
    s = ReviewSession.open(tmp_path / C.POPULATION_FILE, tmp_path / C.JOURNAL_FILE)
    while s.current() is not None:
        s.press("a")
    monkeypatch.setattr(C, "QUOTAS", QUOTAS)
    assert finalize.main(["--repo", str(tmp_path)]) == 0
    attacks, benign = load_aux(tmp_path)
    assert sum(map(len, attacks.values())) == 4 and len(benign) == 30
    assert finalize.main(["--repo", str(tmp_path)]) == 2  # never overwrites


def test_heldout_form_input_is_part_of_route_reconstruction(tmp_path):
    inj, ben, appr = _write(tmp_path, *_fixture())
    recs, _ = read_approvals(appr)
    sample_id = next(r.id for r in recs if r.route == "sample")

    def flip(lines):  # mark one sampled phrase as held-out form: it should then have been "flagged"
        out = []
        for x in lines:
            if x.startswith(sample_id + "\t"):
                cols = x.split("\t")
                cols[-1] = "1"
                x = "\t".join(cols)
            out.append(x)
        return out

    _rewrite_approvals(appr, flip)
    with pytest.raises(PhraseFileError, match="route"):
        verify_approvals(inj, ben, appr, check_hashes=False)
