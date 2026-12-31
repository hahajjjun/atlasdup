"""Command line: atlasdup atlas.h5ad --sample sample --study study -o out"""
from __future__ import annotations

import argparse
import sys
import time
from dataclasses import fields

from . import __version__
from ._core import Params, scan
from ._io import inspect


def parser() -> argparse.ArgumentParser:
    a = argparse.ArgumentParser(prog="atlasdup", description=__import__("atlasdup").__doc__)
    a.add_argument("counts", help=".h5ad or 10x-style .h5 with raw counts")
    a.add_argument("--inspect", action="store_true", help="only show the matrices and columns of the file")
    a.add_argument("--sample", help="column with the sample name")
    a.add_argument("--study", help="column with the study or dataset name")
    a.add_argument("--label", help="column with the cell type, to see whether copies agree")
    a.add_argument("--metadata", help="csv, tsv or parquet table (.gz allowed); default: obs of the .h5ad")
    a.add_argument("--cell", help="column of --metadata with the cell names")
    a.add_argument("--barcode", help="column with the cell barcode, if the cell name does not hold it")
    a.add_argument("--matrix", default="X", help="raw counts in the .h5ad: X, raw/X or layers/NAME (default: X)")
    a.add_argument("-o", "--out", default="atlasdup_out", help="output folder (default: %(default)s)")
    a.add_argument("--quiet", action="store_true", help="no progress lines")
    a.add_argument("--fail-on-flag", action="store_true", help="exit with status 2 if any study is flagged")
    a.add_argument("--version", action="version", version=f"atlasdup {__version__}")
    g = a.add_argument_group("thresholds")
    for f in fields(Params):
        g.add_argument("--" + f.name.replace("_", "-"), type=type(f.default), default=f.default,
                       help="default: " + str(f.default).replace("%", "%%"))
    return a


def main(argv=None) -> int:
    p = parser()
    args = p.parse_args(argv)
    if args.inspect:
        try:
            print(inspect(args.counts))
        except (OSError, ValueError) as e:
            print("atlasdup: error:", e, file=sys.stderr)
            return 1
        return 0
    if not args.sample:
        p.error("--sample is required (use --inspect to see the columns)")
    params = Params(**{f.name: getattr(args, f.name) for f in fields(Params)})
    start = time.time()

    def progress(done, n):
        if not args.quiet:
            t = time.time() - start
            print(f"  {done:,}/{n:,} cells; {t / 60:.1f} min, about {t * (n - done) / done / 60:.0f} min left",
                  file=sys.stderr, flush=True)

    try:
        result = scan(args.counts, args.sample, args.study, args.label, args.metadata, args.cell,
                      args.barcode, args.matrix, params, progress)
    except (OSError, KeyError, ValueError) as e:
        print("atlasdup: error:", e.args[0] if isinstance(e, KeyError) else e, file=sys.stderr)
        return 1
    out = result.save(args.out)
    s = result.summary
    print(f"{s['cells']:,} cells, {s['studies']:,} studies, {s['flagged_studies']:,} flagged; "
          f"{s['extra_copies']:,} extra identical copies")
    for w in s["warnings"]:
        print(f"  WARNING: {w}")
    for name, flags in result.flagged["issues"].items():
        print(f"  {name}: {flags.replace(';', ', ')}")
    print(f"Report: {out / 'report.md'}")
    return 2 if args.fail_on_flag and s["flagged_studies"] else 0


if __name__ == "__main__":
    sys.exit(main())
