"""Phase 2 issue 3: real clean site sample, cells, reserve and the dev/final assignment (spec test 1)."""

import io
import json
import tarfile
import zipfile
from collections import Counter
from fractions import Fraction

import pytest

from promptshield.phase2 import real_clean_sample as rs
from promptshield.phase2.manifest import ManifestError


def tranco_rows(n_top=40, n_tail=40):
    rows = [(i, f"top{i}.com") for i in range(1, n_top + 1)]
    rows += [(10_000 + i, f"tail{i}.org") for i in range(1, n_tail + 1)]
    return rows


def write_tranco(path, rows, crlf=False):
    end = "\r\n" if crlf else "\n"
    path.write_text("".join(f"{r},{d}{end}" for r, d in rows))
    return path


def write_blocklist_tar(path, domains):
    data = ("\n".join(domains) + "\n").encode()
    with tarfile.open(path, "w:gz") as t:
        info = tarfile.TarInfo("adult/domains")
        info.size = len(data)
        t.addfile(info, io.BytesIO(data))
    return path


@pytest.fixture
def inputs(tmp_path):
    rows = [*tranco_rows(), (5, "www.sub-entry.com"), (6, "github.io"), (2_000_000, "far.com")]
    rows = sorted(set(rows))
    # rank 5 and 6 replace top5/top6
    rows = [r for r in rows if r[0] not in (5, 6)] + [(5, "www.sub-entry.com"), (6, "github.io")]
    tranco = write_tranco(tmp_path / "tranco.csv", sorted(rows))
    block = write_blocklist_tar(tmp_path / "adult.tar.gz", ["top7.com", "cdn.top8.com", "x.tail3.org.evil"])
    return tranco, block


def test_quotas_split_evenly_and_round_toward_final():
    q = rs.quotas(3000, Fraction(2, 3))
    assert {c.name(): n for c, n in q.items()} == {
        f"{s}/{k}/{p}": n for s in ("top10k", "tail") for k in ("home", "inner")
        for p, n in (("final", 500), ("dev", 250))}
    odd = rs.quotas(13, Fraction(2, 3))  # strata 7/6; kinds 4/3 and 3/3; final = ceil
    assert {c.name(): n for c, n in odd.items()} == {
        "top10k/home/final": 3, "top10k/home/dev": 1, "top10k/inner/final": 2, "top10k/inner/dev": 1,
        "tail/home/final": 2, "tail/home/dev": 1, "tail/inner/final": 2, "tail/inner/dev": 1}
    for size, share in ((0, Fraction(2, 3)), (-3, Fraction(2, 3)), (10, Fraction(0)), (10, Fraction(1))):
        with pytest.raises(ManifestError):
            rs.quotas(size, share)


def test_candidates_exclude_blocklist_subdomains_suffixes_and_out_of_range(inputs):
    tranco, block = inputs
    by_stratum, counts = rs.candidates(rs.read_tranco(tranco), rs.read_blocklist(block))
    top = [d for _, d in by_stratum["top10k"]]
    assert "top7.com" not in top  # blocklisted
    assert "top8.com" in top  # only a subdomain of it is listed: not excluded
    assert "www.sub-entry.com" not in top and "github.io" not in top
    assert counts == {"out_of_range": 1, "not_registered_domain": 2, "blocklisted": 1}


def test_sampler_is_deterministic_one_page_per_domain_and_cells_exact(inputs):
    tranco, block = inputs
    by_stratum, _ = rs.candidates(rs.read_tranco(tranco), rs.read_blocklist(block))
    a = rs.build_plan(by_stratum, seed=7, size=24, share=Fraction(2, 3))
    b = rs.build_plan(by_stratum, seed=7, size=24, share=Fraction(2, 3))
    c = rs.build_plan(by_stratum, seed=8, size=24, share=Fraction(2, 3))
    assert a.order == b.order and a.initial_cells == b.initial_cells
    assert a.order != c.order
    domains = [cand.domain for s in a.order for cand in a.order[s]]
    assert len(domains) == len(set(domains))
    cells = Counter(cell for s in a.initial_cells for cell in a.initial_cells[s])
    assert cells == Counter(a.quotas)
    kinds = Counter(cell.kind for cell in cells.elements())
    assert kinds["home"] == kinds["inner"] == 12
    # the reserve is the rest of the stratum's order, disjoint from the initial sample
    for s in a.order:
        n = len(a.initial_cells[s])
        assert {x.domain for x in a.order[s][:n]}.isdisjoint({x.domain for x in a.order[s][n:]})
        assert all(x.stratum == s for x in a.order[s])


def test_stratum_short_of_candidates_is_refused(inputs):
    tranco, block = inputs
    by_stratum, _ = rs.candidates(rs.read_tranco(tranco), rs.read_blocklist(block))
    with pytest.raises(ManifestError, match="stratum top10k: 37 candidates, fewer than its quota 38"):
        rs.build_plan(by_stratum, seed=1, size=76)


def test_tranco_reader_zip_crlf_and_refusals(tmp_path):
    rows = tranco_rows(3, 3)
    csv_path = write_tranco(tmp_path / "t.csv", rows, crlf=True)
    zpath = tmp_path / "t.zip"
    with zipfile.ZipFile(zpath, "w") as z:
        z.write(csv_path, "top-1m.csv")
    assert rs.read_tranco(zpath) == rs.read_tranco(csv_path) == rows
    write_tranco(tmp_path / "dup.csv", [(1, "a.com"), (2, "a.com")])
    with pytest.raises(ManifestError, match="line 2: duplicate domain"):
        rs.read_tranco(tmp_path / "dup.csv")
    (tmp_path / "bad.csv").write_text("1,a.com\nnot a row\n")
    with pytest.raises(ManifestError, match="line 2"):
        rs.read_tranco(tmp_path / "bad.csv")


def test_sample_writes_dev_in_repo_locked_outside_and_refuses_overwrite(inputs, tmp_path):
    tranco, block = inputs
    repo = tmp_path / "repo"
    config = repo / "configs"
    final = tmp_path / "drive" / "promptshield-phase2-final" / "real_clean"
    final.parent.mkdir(parents=True)
    body = rs.sample(tranco, "ABC12", "2026-12-22", block, "2026-12-20", final, seed=3, size=24,
                     config_dir=config, repo_root=repo)
    dev = rs.read_csv_strict(config / rs.ASSIGN_DEV, key="domain")
    fin = rs.read_csv_strict(final / rs.ASSIGN_FINAL, key="domain")
    assert len(dev) == 8 and len(fin) == 16
    assert {r["portion"] for r in dev} == {"dev"} and {r["portion"] for r in fin} == {"final"}
    # spec test 15 (part): no final domain anywhere in the repo's files
    repo_text = "".join(p.read_text() for p in config.iterdir())
    assert not [r["domain"] for r in fin if r["domain"] in repo_text]
    saved = json.loads((config / rs.SAMPLE_JSON).read_text())
    assert saved["assignment_final_sha256"] == body["assignment_final_sha256"]
    assert saved["tranco_list_id"] == "ABC12" and saved["psl_sha256"]
    with pytest.raises(ManifestError, match="written once"):
        rs.sample(tranco, "ABC12", "2026-12-22", block, "2026-12-20", final, seed=3, size=24,
                  config_dir=config, repo_root=repo)


def test_locked_portion_folder_must_be_outside_repo_and_named(tmp_path):
    """(Test names avoid the word: pytest puts the test name in tmp_path.)"""
    repo = tmp_path / "repo"
    (repo / "data").mkdir(parents=True)
    with pytest.raises(ManifestError, match="inside the repository"):
        rs.check_final_dir(repo / "data" / "final_pages", repo)
    with pytest.raises(ManifestError, match="'final'"):
        rs.check_final_dir(tmp_path / "pages", repo)
    assert rs.check_final_dir(tmp_path / "phase2-final", repo).is_dir()


def test_strict_csv_refuses_bom_and_crlf(tmp_path):
    p = tmp_path / "a.csv"
    p.write_bytes(b"\xef\xbb\xbfdomain\na.com\n")
    with pytest.raises(ManifestError, match="line 1: byte-order mark"):
        rs.read_csv_strict(p)
    p.write_bytes(b"domain\na.com\r\n")
    with pytest.raises(ManifestError, match="line 2: CRLF"):
        rs.read_csv_strict(p)
    p.write_bytes(b"domain\na.com\na.com\n")
    with pytest.raises(ManifestError, match="line 3: duplicate"):
        rs.read_csv_strict(p, key="domain")
