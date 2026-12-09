"""Regenerate the Altair figures of one or more experiments from their saved CSVs (no recomputation).

    python experiments/make_figures.py            # all experiments
    python experiments/make_figures.py 1 4        # only exp 1 and exp 4
"""

from __future__ import annotations

import argparse

from gradlab import figures, utils


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("exps", type=int, nargs="*", default=sorted(figures.ALL))
    p.add_argument("--results", default=str(utils.ROOT / "results"))
    a = p.parse_args()
    for e in a.exps:
        out = utils.Path(a.results) / f"exp{e:02d}"
        if not out.exists():
            print(f"exp {e}: no results at {out}, skipped")
            continue
        with utils.Timer(f"figures exp {e}"):
            figures.ALL[e](out)


if __name__ == "__main__":
    main()
