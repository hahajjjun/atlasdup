"""The scan: fingerprints, barcode overlap, sample names, and the report tables."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from ._io import Counts, looks_raw, matrices, open_counts, read_table

SEP = " | "
UNKNOWN = "(unknown)"
BARCODE = r"([ACGT]{14,})(?!.*[ACGT]{14,})"  # the last long stretch of bases in the cell name
CHECKS = {
    "identical_within_study": "identical cells repeated inside the study",
    "identical_between_studies": "identical cells also present in another study",
    "same_cells_between_studies": "same cells as another study, processed differently",
    "shared_barcodes_within_study": "samples of the study share cell barcodes beyond chance",
    "merged_sample_names": "one sample holds several original sample names",
    "not_raw_counts": "decimal, negative or non-finite values",
}


@dataclass(frozen=True)
class Params:
    """Thresholds. The defaults were set on one human tumour atlas and are not a published standard."""

    min_genes: int = 200              # cells with fewer genes can be identical by chance
    min_shared: int = 50              # shared barcodes needed to look at a pair of samples
    min_enrichment: float = 10.0      # shared barcodes / number expected by chance
    min_depth_correlation: float = 0.8
    min_overlap: float = 0.3          # share of the smaller sample; used when depth does not agree
    whitelist_size: int = 737_280     # 10x v2 barcodes
    min_name_fraction: float = 0.01   # an original name must cover this share of the sample
    min_cell_fraction: float = 0.01   # share of a study's cells needed to flag the study
    barcode_regex: str = BARCODE
    block_size: int = 40_000_000


@dataclass
class ScanResult:
    studies: pd.DataFrame
    sample_pairs: pd.DataFrame
    study_pairs: pd.DataFrame
    merged_samples: pd.DataFrame
    cells: pd.DataFrame
    params: Params
    source: str = ""
    summary: dict = field(default_factory=dict)

    @property
    def flagged(self) -> pd.DataFrame:
        return self.studies[self.studies["issues"] != ""]

    def save(self, folder) -> Path:
        out = Path(folder)
        out.mkdir(parents=True, exist_ok=True)
        self.studies.to_csv(out / "studies.tsv", sep="\t")
        self.sample_pairs.to_csv(out / "sample_pairs.tsv", sep="\t", index=False)
        self.study_pairs.to_csv(out / "study_pairs.tsv", sep="\t", index=False)
        self.merged_samples.to_csv(out / "merged_samples.tsv", sep="\t", index=False)
        self.cells.to_csv(out / "cells.tsv.gz", sep="\t", index=False)
        (out / "run.json").write_text(json.dumps(
            {"source": self.source, "summary": self.summary, "params": asdict(self.params)}, indent=2))
        (out / "report.md").write_text(self.report(), encoding="utf-8")
        return out

    def report(self) -> str:
        s = self.summary
        lines = ["# atlasdup report", "", f"Source: `{self.source}`", "",
                 f"- Cells: {s['cells']:,}", f"- Studies: {s['studies']:,}; flagged: {s['flagged_studies']:,}",
                 f"- Extra identical copies: {s['extra_copies']:,} ({s['extra_copies'] / max(s['cells'], 1):.1%})",
                 f"- Cells without a readable barcode (barcode checks not possible): {s['no_barcode_fraction']:.1%}",
                 f"- Cells with too few genes for the identity check: {s['too_few_genes_fraction']:.1%}", ""]
        if s["warnings"]:
            lines += ["## Read this first", ""] + [f"- {w}" for w in s["warnings"]] + [""]
        for key, text in CHECKS.items():
            hit = self.studies[self.studies["issues"].str.split(";").map(lambda v, k=key: k in v)]
            lines += [f"## {key}", "", f"{text[0].upper()}{text[1:]}.", ""]
            if hit.empty:
                lines += ["None found.", ""]
                continue
            lines += ["| study | cells | samples | identical within | identical elsewhere | extra copies |",
                      "|---|---:|---:|---:|---:|---:|"]
            for name, r in hit.iterrows():
                name = str(name).replace("|", "\\|")
                lines.append(f"| {name} | {r['cells']:,} | {r['samples']:,} | {r['identical_within']:.1%} | "
                             f"{r['identical_between']:.1%} | {r['extra_copies']:,} |")
            lines.append("")
        lines += ["A flag is a reason to look, not a verdict. Nothing was removed from the data.", ""]
        return "\n".join(lines)


def _mix(x: np.ndarray) -> np.ndarray:
    """64-bit hash of each value (splitmix64)."""
    with np.errstate(over="ignore"):
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return x ^ (x >> np.uint64(31))


def fingerprint(counts: Counts, block_size: int = 40_000_000, progress=None):
    """One pass over the matrix: a hash of all genes and values of each cell, and simple totals.

    The hash does not depend on the order of genes inside a cell, nor on stored zeros.
    """
    golden = np.uint64(0x9E3779B97F4A7C15)
    n = counts.n_cells
    fp, total = np.zeros(n, np.uint64), np.zeros(n)
    genes, odd = np.zeros(n, np.int64), np.zeros(n, bool)
    with np.errstate(over="ignore"):
        key = _mix(np.arange(1, counts.n_genes + 1, dtype=np.uint64) * golden)
    size = np.diff(counts.indptr)
    for start, stop, gene, value in counts.blocks(block_size):
        full = np.flatnonzero(size[start:stop] > 0)
        if len(full):
            at = counts.indptr[start:stop][full] - counts.indptr[start]
            v = value.astype(np.float64)
            with np.errstate(over="ignore", invalid="ignore"):
                h = np.where(v == 0, np.uint64(0), _mix(key[gene] + v.view(np.uint64) * golden))
                fp[start + full] = np.add.reduceat(h, at)
                total[start + full] = np.add.reduceat(v, at)
                genes[start + full] = np.add.reduceat((v != 0).astype(np.int64), at)
                bad = ~np.isfinite(v) | (v < 0) | (v != np.floor(v))
            odd[start + full] = np.add.reduceat(bad.astype(np.int64), at) > 0
        if progress:
            progress(stop, n)
    return fp, total, genes, odd


def scan_arrays(counts: Counts, study, sample, label=None, barcode=None, params: Params | None = None,
                source: str = "", progress=None) -> ScanResult:
    """Scan an open matrix. `study`, `sample`, `label` and `barcode` hold one value per cell.

    Without `barcode`, the barcode is taken from the cell name.
    """
    p = params or Params()
    n = counts.n_cells

    def column(v):
        v = pd.Series(np.asarray(v, dtype=object))
        if len(v) != n:
            raise ValueError(f"expected {n:,} values, one per cell, got {len(v):,}")
        return v.where(v.notna(), UNKNOWN).astype(str)

    fp, total, genes, odd = fingerprint(counts, p.block_size, progress)
    d = pd.DataFrame({"cell": counts.barcodes.astype(str), "study": column(study), "sample": column(sample)})
    d["label"] = column(label) if label is not None else ""
    d["n_genes"], d["total"], d["odd"], d["fp"] = genes, total, odd, fp
    d["ss"] = d["study"] + SEP + d["sample"]
    source_name = d["cell"] if barcode is None else column(barcode)
    d["barcode"] = source_name.str.extract(p.barcode_regex, expand=False)
    usable = d["usable"] = d["n_genes"] >= p.min_genes

    # identical cells
    dup = d[usable]
    dup = dup[dup["fp"].duplicated(keep=False)]
    d["identical_within"] = False
    d.loc[dup.index[dup.duplicated(["study", "fp"], keep=False)], "identical_within"] = True
    n_study = dup.groupby("fp")["study"].transform("nunique")
    d["identical_between"] = False
    d.loc[dup.index[n_study > 1], "identical_between"] = True
    d["duplicate_group"] = pd.Series(pd.NA, index=d.index, dtype="Int64")
    d.loc[dup.index, "duplicate_group"] = dup.groupby("fp", sort=False).ngroup().to_numpy()
    d["extra_copy"] = False
    d.loc[dup.index[dup["fp"].duplicated()], "extra_copy"] = True

    study_pairs = _study_pairs(dup[n_study > 1])
    pairs = _sample_pairs(d[usable & d["barcode"].notna()], p)
    merged = _merged_names(d, p)

    s = d.groupby("study").agg(
        cells=("fp", "size"), samples=("sample", "nunique"), identical_within=("identical_within", "mean"),
        identical_between=("identical_between", "mean"), extra_copies=("extra_copy", "sum"), not_raw=("odd", "mean"),
        too_few_genes=("usable", "mean"), no_barcode=("barcode", lambda v: v.isna().mean()))
    s["too_few_genes"] = 1 - s["too_few_genes"]
    w = d[d["identical_within"]].groupby(["study", "duplicate_group"])
    s["median_copies"] = w.size().groupby("study").median()
    if label is not None:
        s["copies_with_different_label"] = (w["label"].nunique() > 1).groupby("study").mean()
    real = pairs[pairs["beyond_chance"] & (pairs["identical"] < 0.5)]
    st1, st2 = real["study_1"], real["study_2"]
    inside = real[st1 == st2]
    across = real[st1 != st2]
    names = pd.concat([inside[["study_1", "sample_1"]].set_axis(["study", "sample"], axis=1),
                       inside[["study_2", "sample_2"]].set_axis(["study", "sample"], axis=1)]).drop_duplicates()
    s["samples_sharing_barcodes"] = names.groupby("study").size()
    s["pairs_with_other_studies"] = pd.concat([across["study_1"], across["study_2"]]).value_counts()
    s["samples_with_merged_names"] = merged.groupby("study").size()
    fill = ["samples_sharing_barcodes", "pairs_with_other_studies", "samples_with_merged_names"]
    s[fill] = s[fill].fillna(0).astype(int)
    s["median_copies"] = s["median_copies"].fillna(1)
    tests = {
        "identical_within_study": s["identical_within"] > p.min_cell_fraction,
        "identical_between_studies": s["identical_between"] > p.min_cell_fraction,
        "same_cells_between_studies": s["pairs_with_other_studies"] > 0,
        "shared_barcodes_within_study": s["samples_sharing_barcodes"] > 0,
        "merged_sample_names": s["samples_with_merged_names"] > 0,
        "not_raw_counts": s["not_raw"] > p.min_cell_fraction,
    }
    s["issues"] = [";".join(k for k in tests if tests[k][i]) for i in s.index]
    s = s.sort_values(["extra_copies", "cells"], ascending=False)
    cells = d[["cell", "study", "sample", "n_genes", "total", "duplicate_group", "identical_within",
               "identical_between", "extra_copy"]]
    summary = {"cells": n, "studies": len(s), "flagged_studies": int((s["issues"] != "").sum()),
               "extra_copies": int(d["extra_copy"].sum()), "no_barcode_fraction": float(d["barcode"].isna().mean()),
               "too_few_genes_fraction": float((~usable).mean())}
    summary["warnings"] = _warnings(d, summary, counts.n_genes, p)
    return ScanResult(s, pairs, study_pairs, merged, cells, p, source, summary)


def _warnings(d: pd.DataFrame, s: dict, n_genes: int, p: Params) -> list[str]:
    """Reasons why "nothing found" may only mean "not tested"."""
    out = []
    if s["too_few_genes_fraction"] > 0.2:
        out.append(f"{s['too_few_genes_fraction']:.0%} of cells have fewer than {p.min_genes} detected genes and were "
                   f"not tested for identical counts (the matrix has {n_genes:,} genes). Lower --min-genes with care.")
    if s["no_barcode_fraction"] > 0.2:
        out.append(f"{s['no_barcode_fraction']:.0%} of cells have no readable barcode and were not tested for shared "
                   "barcodes. If a column holds the barcode, name it with --barcode.")
    if d["odd"].mean() > 0.5:
        out.append(f"{d['odd'].mean():.0%} of cells do not hold raw counts. Copies normalised in different ways are "
                   "missed. Point --matrix to the raw counts (see --inspect).")
    for k in ("study", "sample"):
        lost = (d[k] == UNKNOWN).mean()
        if lost > 0:
            out.append(f"{lost:.1%} of cells have no {k} name; they are grouped as {UNKNOWN}.")
    if d["sample"].nunique() == 1:
        out.append("There is only one sample name, so samples cannot be compared.")
    return out


def _study_pairs(x: pd.DataFrame) -> pd.DataFrame:
    x = x.drop_duplicates(["fp", "study"])[["fp", "study"]]
    m = x.merge(x, on="fp", suffixes=("_1", "_2"))
    m = m[m["study_1"] < m["study_2"]]
    return (m.groupby(["study_1", "study_2"]).size().rename("identical_cells").reset_index()
            .sort_values("identical_cells", ascending=False, ignore_index=True))


def _sample_pairs(k: pd.DataFrame, p: Params) -> pd.DataFrame:
    columns = ["study_1", "sample_1", "study_2", "sample_2", "shared_barcodes", "overlap", "enrichment",
               "depth_correlation", "identical", "beyond_chance"]
    k = k.drop_duplicates(["ss", "barcode"])
    if k.empty:
        return pd.DataFrame(columns=columns).astype({"beyond_chance": bool, "identical": float})
    si, _ = pd.factorize(k["ss"])
    bi, _ = pd.factorize(k["barcode"])
    m = sp.csr_matrix((np.ones(len(k), np.int64), (si, bi)))
    size = np.asarray(m.sum(axis=1)).ravel().astype(float)
    c = sp.triu(m @ m.T, k=1).tocoo()
    chance = size[c.row] * size[c.col] / p.whitelist_size
    hit = (c.data >= p.min_shared) & (c.data >= p.min_enrichment * chance)
    k = k.reset_index(drop=True)
    rows_of = pd.Series(np.arange(len(k))).groupby(si).indices
    first = {s: rows_of[s][0] for s in set(c.row[hit]) | set(c.col[hit])}
    out = []
    for i, j, shared, expect in zip(c.row[hit], c.col[hit], c.data[hit], chance[hit]):
        a, b = (k.iloc[rows_of[x]].set_index("barcode") for x in (i, j))
        common = a.index.intersection(b.index)
        a, b = a.loc[common], b.loc[common]
        x, y = np.log1p(a["total"].to_numpy()), np.log1p(b["total"].to_numpy())
        r = float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 and y.std() > 0 else np.nan
        same = float((a["fp"].to_numpy() == b["fp"].to_numpy()).mean())
        overlap = shared / min(size[i], size[j])
        fa, fb = k.iloc[first[i]], k.iloc[first[j]]
        beyond = bool(same >= 0.5 or r > p.min_depth_correlation or overlap >= p.min_overlap)
        out.append((fa["study"], fa["sample"], fb["study"], fb["sample"], int(shared), overlap, shared / expect,
                    r, same, beyond))
    df = pd.DataFrame(out, columns=columns).astype({"beyond_chance": bool, "identical": float})
    return df.sort_values(["beyond_chance", "overlap"], ascending=False, ignore_index=True)


def _merged_names(d: pd.DataFrame, p: Params) -> pd.DataFrame:
    q = d[d["barcode"].notna()]
    name = q["cell"].str.replace(p.barcode_regex, "*", regex=True)
    g = pd.DataFrame({"study": q["study"], "sample": q["sample"], "name": name}).value_counts().rename("n").reset_index()
    g["share"] = g["n"] / g.groupby(["study", "sample"])["n"].transform("sum")
    g = g[(g["share"] >= p.min_name_fraction) & (g["n"] >= 2)].sort_values(["study", "sample", "name"])
    m = g.groupby(["study", "sample"])["name"].agg(names="size", examples=lambda v: ", ".join(v.iloc[:4])).reset_index()
    return m[m["names"] > 1].sort_values("names", ascending=False, ignore_index=True)


def scan(path, sample_key: str, study_key: str | None = None, label_key: str | None = None, metadata=None,
         cell_key: str | None = None, barcode_key: str | None = None, matrix: str = "X",
         params: Params | None = None, progress=None) -> ScanResult:
    """Scan an .h5ad or a 10x-style .h5 file.

    The study, sample and label columns come from `metadata` (a table or its path, with cell names in
    `cell_key`) or, without it, from `obs` of the .h5ad file. Without `study_key` all cells are one study.
    `matrix` is the place of the raw counts in an .h5ad: "X", "raw/X" or "layers/<name>".
    """
    counts, obs, handle = open_counts(path, matrix)
    try:
        if metadata is not None:
            table = metadata if isinstance(metadata, pd.DataFrame) else read_table(metadata)
            if cell_key is None:
                raise ValueError("cell_key (--cell) is needed with a metadata table")
            if cell_key not in table:
                raise KeyError(f"column {cell_key!r} is not in the metadata; it has {list(table.columns)}")
            table = table.assign(**{cell_key: table[cell_key].astype(str)}).set_index(cell_key)
            if table.index.has_duplicates:
                raise ValueError(f"{int(table.index.duplicated().sum()):,} cell names appear more than once in the "
                                 f"metadata, e.g. {table.index[table.index.duplicated()][0]!r}")
            if counts.barcodes.has_duplicates:
                raise ValueError(f"{int(counts.barcodes.duplicated().sum()):,} cell names appear more than once in "
                                 "the count file, so metadata cannot be matched by name")
            found = counts.barcodes.isin(table.index)
            if not found.any():
                raise ValueError(f"no cell name of the count file is in the metadata: {counts.barcodes[0]!r} "
                                 f"vs {table.index[0]!r}")
            obs = table.reindex(counts.barcodes)
        if obs is None:
            raise ValueError("a 10x-style .h5 file has no sample names; give a metadata table (--metadata)")
        for key in (sample_key, study_key, label_key, barcode_key):
            if key is not None and key not in obs:
                raise KeyError(f"column {key!r} not found; available: {list(obs.columns)}")
        study = obs[study_key].astype(object) if study_key else np.repeat("all", counts.n_cells)
        result = scan_arrays(counts, study, obs[sample_key].astype(object),
                             obs[label_key].astype(object) if label_key else None,
                             obs[barcode_key].astype(object) if barcode_key else None, params, str(path), progress)
        result.summary["matrix"] = matrix
        if (result.cells["study"].size and (result.studies["not_raw"] > 0.5).any() and "obs" in handle):
            other = [k for k in matrices(handle) if k != matrix and looks_raw(handle[k])]
            if other:
                result.summary["warnings"].append(f"Raw counts seem to be in {', '.join(other)}: use --matrix {other[0]}")
        return result
    finally:
        handle.close()
