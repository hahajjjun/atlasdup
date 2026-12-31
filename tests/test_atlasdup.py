"""Each test plants one known problem in simulated counts and checks what is (and is not) flagged."""
import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import atlasdup
from atlasdup.cli import main

GENES = 1200


class Sim:
    def __init__(self, seed=0):
        self.r = np.random.default_rng(seed)
        self.x, self.obs, self.names = [], [], []
        self.used = set()

    def cells(self, n, depth=7.0):
        p = self.r.gamma(0.5, 1, GENES)
        return self.r.poisson(p / p.sum() * self.r.lognormal(depth, 0.4, (n, 1))).astype(np.float32)

    def barcodes(self, n):
        out = []
        while len(out) < n:
            b = "".join(self.r.choice(list("ACGT"), 16))
            if b not in self.used:
                self.used.add(b)
                out.append(b)
        return out

    def add(self, study, sample, x, bc, inner=None, label=None):
        inner = inner or [""] * len(bc)
        self.x.append(x)
        self.names += [f"{study}_{sample}_{i}{b}-1" for i, b in zip(inner, bc)]
        self.obs += [(study, sample, lab) for lab in (label or ["T"] * len(bc))]

    def adata(self):
        obs = pd.DataFrame(self.obs, columns=["study", "sample", "label"], index=self.names).astype("category")
        return ad.AnnData(sp.csr_matrix(np.vstack(self.x)), obs=obs)


def run(sim, tmp_path, **kw):
    f = tmp_path / "a.h5ad"
    sim.adata().write_h5ad(f)
    return atlasdup.scan(f, "sample", "study", "label", **kw)


def flags(res, study):
    return set(filter(None, res.studies.loc[study, "issues"].split(";")))


@pytest.fixture
def sim():
    s = Sim()
    for k in range(3):  # a clean study; two samples have the same size by chance
        s.add("clean", f"c{k}", s.cells(300), s.barcodes(300))
    return s


def test_clean_is_not_flagged(sim, tmp_path):
    res = run(sim, tmp_path)
    assert flags(res, "clean") == set() and res.summary["extra_copies"] == 0


def test_matrix_loaded_once_per_sample(sim, tmp_path):
    x, b = sim.cells(240), sim.barcodes(240)
    inner = [f"P{i // 80}_" for i in range(240)]
    for k in range(4):
        sim.add("copied", f"g{k}", x, b, inner, ["T"] * 239 + ["B" if k == 0 else "T"])
    res = run(sim, tmp_path)
    assert flags(res, "copied") == {"identical_within_study", "merged_sample_names"}
    row = res.studies.loc["copied"]
    assert row["median_copies"] == 4 and row["extra_copies"] == 720
    assert row["copies_with_different_label"] == pytest.approx(1 / 240)
    assert flags(res, "clean") == set()


def test_same_data_in_two_studies(sim, tmp_path):
    x, b = sim.cells(300), sim.barcodes(300)
    sim.add("one", "s", x, b)
    sim.add("two", "t", x, b)
    res = run(sim, tmp_path)
    assert flags(res, "one") == flags(res, "two") == {"identical_between_studies"}
    assert res.study_pairs.iloc[0].tolist() == ["one", "two", 300]


def test_reprocessed_cells(sim, tmp_path):
    x, b = sim.cells(300), sim.barcodes(300)
    sim.add("one", "s", x, b)
    sim.add("two", "t", sim.r.binomial(x.astype(int), 0.85).astype(np.float32), b)
    res = run(sim, tmp_path)
    assert flags(res, "one") == flags(res, "two") == {"same_cells_between_studies"}


def test_reads_leaking_between_samples(sim, tmp_path):
    x, b = sim.cells(300, 9.5), sim.barcodes(300)
    y, c = sim.cells(300, 9.5), sim.barcodes(300)
    leak = lambda m: sim.r.binomial(m.astype(int), 0.1).astype(np.float32)  # noqa: E731
    sim.add("pool", "s", np.vstack([x, leak(y)]), b + c)
    sim.add("pool", "t", np.vstack([y, leak(x)]), c + b)
    assert flags(run(sim, tmp_path), "pool") == {"shared_barcodes_within_study"}


def test_chance_overlap_is_ignored(sim, tmp_path):
    shared = sim.barcodes(60)
    for k in range(2):
        sim.add("big", f"s{k}", sim.cells(1500), shared + sim.barcodes(1440))
    # with a small whitelist, 60 shared barcodes are what chance gives
    res = run(sim, tmp_path, params=atlasdup.Params(whitelist_size=37_500))
    assert flags(res, "big") == set() and res.sample_pairs.empty


def test_decimals_and_shallow_cells(sim, tmp_path):
    sim.add("log", "s", np.log1p(sim.cells(200)), sim.barcodes(200))
    sim.add("shallow", "s", np.repeat(sim.r.poisson(0.01, (4, GENES)), 50, 0).astype(np.float32), sim.barcodes(200))
    res = run(sim, tmp_path)
    assert flags(res, "log") == {"not_raw_counts"} and flags(res, "shallow") == set()


def test_stored_zeros_order_and_block_size_do_not_matter(sim, tmp_path):
    x = sim.adata().X[:50].tocsr()
    a = atlasdup._io.Counts(x.indptr.astype(np.int64), x.indices, x.data, GENES, pd.Index(map(str, range(50))))
    ind, dat, ptr = [], [], [0]
    for i in range(50):
        row = x.indices[x.indptr[i]:x.indptr[i + 1]]
        val = x.data[x.indptr[i]:x.indptr[i + 1]]
        zero = np.setdiff1d(np.arange(GENES), row)[:3]
        ind += [np.r_[row[::-1], zero]]
        dat += [np.r_[val[::-1], np.zeros(3)]]
        ptr.append(ptr[-1] + len(ind[-1]))
    b = atlasdup._io.Counts(np.array(ptr), np.concatenate(ind), np.concatenate(dat), GENES, a.barcodes)
    f = atlasdup._core.fingerprint
    for u, v in zip(f(a), f(b, block_size=500)):
        assert np.array_equal(u, v)


def test_10x_file_with_metadata_and_cli(sim, tmp_path, capsys):
    x, b = sim.cells(300), sim.barcodes(300)
    sim.add("two", "a", x, b)
    sim.add("two", "b", x, b)
    a = sim.adata()
    m = sp.csc_matrix(a.X.T)
    with h5py.File(tmp_path / "c.h5", "w") as f:
        g = f.create_group("matrix")
        g["data"], g["indices"], g["indptr"], g["shape"] = m.data.astype("i4"), m.indices, m.indptr.astype("i8"), m.shape
        g["barcodes"] = [s.encode() for s in a.obs_names]
    a.obs.rename_axis("bc").reset_index().sample(frac=1, random_state=0).to_csv(tmp_path / "m.csv.gz", index=False)
    args = [str(tmp_path / "c.h5"), "--metadata", str(tmp_path / "m.csv.gz"), "--cell", "bc", "--sample", "sample",
            "--study", "study", "-o", str(tmp_path / "out"), "--quiet"]
    assert main(args) == 0 and main(args + ["--fail-on-flag"]) == 2
    assert "two: identical_within_study" in capsys.readouterr().out
    cells = pd.read_csv(tmp_path / "out" / "cells.tsv.gz", sep="\t")
    assert cells["extra_copy"].sum() == 300 and cells["cell"].tolist() == a.obs_names.tolist()
    assert {"studies.tsv", "sample_pairs.tsv", "study_pairs.tsv", "merged_samples.tsv", "run.json", "report.md"} <= {
        q.name for q in (tmp_path / "out").iterdir()}


def test_clear_errors(sim, tmp_path, capsys):
    a = sim.adata()
    a.write_h5ad(tmp_path / "a.h5ad")
    assert main([str(tmp_path / "a.h5ad"), "--sample", "donor"]) == 1
    assert "'donor' not found" in capsys.readouterr().err
    assert main([str(tmp_path / "a.h5ad"), "--sample", "sample", "--matrix", "raw/X"]) == 1
    assert "it has X" in capsys.readouterr().err
    assert main([str(tmp_path / "none.h5ad"), "--sample", "sample"]) == 1


@pytest.fixture
def copied(sim):
    x, b = sim.cells(300), sim.barcodes(300)
    sim.add("two", "a", x, b)
    sim.add("two", "b", x, b)
    return sim.adata()


@pytest.mark.parametrize("change", ["csr", "csc", "dense"])
def test_storage_formats(copied, tmp_path, change):
    copied.X = {"csr": copied.X, "csc": sp.csc_matrix(copied.X), "dense": copied.X.toarray()}[change]
    copied.write_h5ad(tmp_path / "a.h5ad")
    res = atlasdup.scan(tmp_path / "a.h5ad", "sample", "study")
    assert flags(res, "two") == {"identical_within_study"} and res.summary["extra_copies"] == 300


def test_raw_counts_next_to_normalised_x(copied, tmp_path, capsys):
    copied.raw = copied.copy()
    copied.layers["counts"] = copied.X.copy()
    x = copied.X.copy()
    x.data = np.log1p(x.data)
    copied.X = x
    f = str(tmp_path / "a.h5ad")
    copied.write_h5ad(f)
    res = atlasdup.scan(f, "sample", "study")
    assert any("--matrix raw/X" in w for w in res.summary["warnings"])
    for place in ("raw/X", "layers/counts"):
        res = atlasdup.scan(f, "sample", "study", matrix=place)
        assert flags(res, "two") == {"identical_within_study"} and res.summary["warnings"] == []
    assert main([f, "--inspect"]) == 0
    text = capsys.readouterr().out
    assert "raw/X: csr, whole numbers" in text and "NOT raw counts" in text and "study: 2 values" in text


def test_barcode_in_a_column(sim, tmp_path):
    x, b = sim.cells(300), sim.barcodes(300)
    sim.add("one", "s", x, b)
    sim.add("two", "t", sim.r.binomial(x.astype(int), 0.85).astype(np.float32), b)
    a = sim.adata()
    a.obs["bc"] = [n.split("_")[-1] for n in a.obs_names]
    a.obs_names = [f"cell_{i}" for i in range(a.n_obs)]
    a.write_h5ad(tmp_path / "a.h5ad")
    res = atlasdup.scan(tmp_path / "a.h5ad", "sample", "study")
    assert flags(res, "one") == set() and "--barcode" in res.summary["warnings"][0]
    res = atlasdup.scan(tmp_path / "a.h5ad", "sample", "study", barcode_key="bc")
    assert flags(res, "one") == {"same_cells_between_studies"} and res.summary["warnings"] == []


def test_small_gene_panel_is_not_reported_as_clean(copied, tmp_path):
    copied[:, :150].copy().write_h5ad(tmp_path / "a.h5ad")
    res = atlasdup.scan(tmp_path / "a.h5ad", "sample", "study")
    assert res.summary["too_few_genes_fraction"] == 1 and "not tested" in res.summary["warnings"][0]
    assert "Read this first" in res.report()
