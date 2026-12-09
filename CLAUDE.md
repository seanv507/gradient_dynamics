read EXPERIMENTS.md and docs/gradients_notes.md first.

## Layout

- `docs/gradients_notes.md`: the theory under test, with checked sources.
- `EXPERIMENTS.md`: the plan. Each claim stays as originally written; where a result changed it, a "Finding" sub-note sits under it.
- `src/gradlab/`: the library. `products.py` computes Lyapunov spectra by repeated QR (its docstring gives the conventions), `nets.py` holds the architectures and Jacobians, `init.py` the weight inits, `saxe.py` the mode equation, `figures.py` one `plot_expNN(out)` per experiment, and `utils.py` seeding, devices and CSV writing.
- `experiments/expNN_*.py`: one script per experiment. Each writes to `results/expNN/` and calls its plot function at the end. `make_figures.py [N ...]` redraws figures from the saved CSVs without recomputing.
- `results/expNN/`: CSVs, `meta.json` (the run's arguments) and each figure as `.png` plus interactive `.html`. Run logs go in `results/logs/`. Results are committed.
- `notebooks/gradient_dynamics_walkthrough.ipynb`: the long-form write-up. Every table in it is read from `results/`, and figures are linked from there.
- `README.md`: results per experiment, and departures from the plan.

## Working here

- Use `.venv/bin/python`. The venv was made with uv; the package is installed editable (`uv pip install -e '.[test,notebook]'`).
- Use Altair for plots, Polars for tables and numpy for the numerics. Experiments return long series as `utils.table(...)` DataFrames and one-row summaries as dicts; `utils.write_csv` accepts either.
- Every figure is drawn from saved CSVs only, so a figure change needs `make_figures.py`, not a rerun. Look at the PNG after redrawing.
- Test with `--quick --out <scratch dir>` so the committed results stay untouched. Full runs are slow: exp 1 about 1.5 h, exp 5 about 35 min.
- Seeds depend on depth, sample and layer, not on which architectures are run, so a full rerun reproduces earlier rows. BN plain at L = 200 is the known exception: its 10^16 explosion amplifies float summation order (about 0.06 in log10).
- Spectra run on the CPU in float64; the GPU (float32) only speeds up norm sampling in exps 1–3.
- After editing the notebook, re-execute it from `notebooks/` with nbclient and check for zero errors.
- A result that changes a claim touches four places together: the notes, an EXPERIMENTS.md "Finding" note, the README, and the notebook text and scorecard (section 6).
