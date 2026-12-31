"""Read cell-compressed count matrices block by block, without loading them whole."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp


@dataclass
class Counts:
    """A sparse matrix stored one cell after another. `indices` and `data` may be on disk."""

    indptr: np.ndarray
    indices: object
    data: object
    n_genes: int
    barcodes: pd.Index

    @property
    def n_cells(self) -> int:
        return len(self.indptr) - 1

    def blocks(self, size: int):
        """Yield (first cell, last cell + 1, gene index, value), about `size` values at a time."""
        start = 0
        while start < self.n_cells:
            stop = int(np.searchsorted(self.indptr, self.indptr[start] + size, side="right")) - 1
            stop = min(max(start + 1, stop), self.n_cells)
            p, q = int(self.indptr[start]), int(self.indptr[stop])
            yield start, stop, np.asarray(self.indices[p:q]), np.asarray(self.data[p:q])
            start = stop


def _text(values) -> list[str]:
    return [v.decode() if isinstance(v, bytes) else str(v) for v in values]


def read_table(path) -> pd.DataFrame:
    path = Path(path)
    name = path.name.removesuffix(".gz")
    if name.endswith(".parquet"):
        return pd.read_parquet(path)
    return pd.read_csv(path, sep="\t" if name.endswith((".tsv", ".txt")) else ",", low_memory=False)


def open_counts(path, matrix: str = "X"):
    """Open an .h5ad or a 10x-style .h5 file. Returns (Counts, cell table or None, open file).

    `matrix` is the place of the raw counts in an .h5ad: "X", "raw/X" or "layers/<name>".
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    handle = h5py.File(path, "r")
    try:
        if "obs" in handle:
            return (*_h5ad(handle, matrix), handle)
        if "matrix" in handle and "barcodes" in handle["matrix"]:
            if matrix != "X":
                raise ValueError("--matrix only applies to .h5ad files")
            return _tenx(handle), None, handle
        raise ValueError(f"{path} is neither an .h5ad file nor a 10x-style .h5 file")
    except Exception:
        handle.close()
        raise


def _obs(handle):
    try:
        from anndata.io import read_elem
    except ImportError:  # anndata before 0.11
        from anndata.experimental import read_elem
    return read_elem(handle["obs"])


def matrices(handle) -> dict[str, str]:
    """Places in an .h5ad that can hold counts, with their storage format."""
    places = [k for k in ("X", "raw/X") if k in handle]
    places += [f"layers/{k}" for k in handle.get("layers", {})]
    return {k: _format(handle[k]) for k in places}


def _format(x) -> str:
    kind = x.attrs.get("encoding-type", x.attrs.get("h5sparse_format", ""))
    if isinstance(x, h5py.Dataset):
        return "dense"
    return {"csr_matrix": "csr", "csc_matrix": "csc"}.get(kind, str(kind))


def looks_raw(x) -> bool:
    """Whether the first values are non-negative whole numbers."""
    v = x["data"][:200_000] if isinstance(x, h5py.Group) else x[:200]
    v = np.asarray(v, dtype=np.float64)
    return bool(np.isfinite(v).all() and (v >= 0).all() and (v == np.floor(v)).all())


def _h5ad(handle, matrix):
    known = matrices(handle)
    if matrix not in known:
        raise KeyError(f"{matrix!r} is not in the file; it has {', '.join(known)}")
    obs = _obs(handle)
    x, kind = handle[matrix], known[matrix]
    names = pd.Index(obs.index.astype(str))
    if kind == "csr":
        shape = x.attrs.get("shape", x.attrs.get("h5sparse_shape"))
        counts = Counts(x["indptr"][:].astype(np.int64), x["indices"], x["data"], int(shape[1]), names)
    elif kind in ("csc", "dense"):  # needs the whole matrix in memory
        if kind == "csc":
            shape = x.attrs.get("shape", x.attrs.get("h5sparse_shape"))
            m = sp.csc_matrix((x["data"][:], x["indices"][:], x["indptr"][:]), shape=tuple(int(v) for v in shape)).tocsr()
        else:
            m = sp.vstack([sp.csr_matrix(x[i:i + 5000]) for i in range(0, x.shape[0], 5000)], format="csr")
        counts = Counts(m.indptr.astype(np.int64), m.indices, m.data, m.shape[1], names)
    else:
        raise ValueError(f"{matrix} is stored as {kind!r}, which atlasdup cannot read")
    if counts.n_cells != len(obs):
        raise ValueError(f"{matrix} has {counts.n_cells:,} cells but obs has {len(obs):,}")
    return counts, obs


def inspect(path) -> str:
    """Describe a file: where counts may be, and which columns could name samples and studies."""
    with h5py.File(path, "r") as f:
        if "obs" not in f:
            if "matrix" not in f:
                raise ValueError(f"{path} is neither an .h5ad file nor a 10x-style .h5 file")
            c = _tenx(f)
            return (f"10x-style .h5: {c.n_cells:,} cells, {c.n_genes:,} genes\n"
                    f"cell names, e.g.: {', '.join(c.barcodes[:3])}\n"
                    "sample and study names must come from --metadata")
        lines = ["matrices (use with --matrix):"]
        for k, kind in matrices(f).items():
            note = "whole numbers" if looks_raw(f[k]) else "decimals or negatives, NOT raw counts"
            lines.append(f"  {k}: {kind}, {note}" + ("" if kind == "csr" else ", read into memory"))
        obs = _obs(f)
        lines += [f"cells: {len(obs):,}", f"cell names, e.g.: {', '.join(map(str, obs.index[:3]))}",
                  "columns (use with --study, --sample, --label, --barcode):"]
        for c in obs.columns:
            v = obs[c].dropna()
            if v.dtype.kind == "f":
                continue
            lines.append(f"  {c}: {v.nunique():,} values, e.g. {', '.join(map(str, v.unique()[:3]))}")
        return "\n".join(lines)


def _tenx(handle):
    m = handle["matrix"]
    genes, cells = (int(v) for v in m["shape"][:])
    if len(m["indptr"]) != cells + 1:
        raise ValueError("matrix/indptr does not have one entry per cell; the matrix is not stored by cell")
    return Counts(m["indptr"][:].astype(np.int64), m["indices"], m["data"], genes, pd.Index(_text(m["barcodes"][:])))
