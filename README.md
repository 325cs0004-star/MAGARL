# MAGARL code and results for review (build v4, 19 Nov 2026)

This package holds what is needed to set up the code, run its tests, rerun the experiment, and check the reported
results. It holds no manuscript text.

## 1. Contents

| Path | What it is |
|---|---|
| `models/`, `env/`, `baselines/`, `data/`, `evaluation/`, `config.py` | the simulator, the policies, the episode dataset and the evaluation |
| `configs/default.yaml` | every setting of a run (the comparison set is `experiment.policy_set: own9`, 42 seeds, 42 to 83) |
| `scripts/` | `build_dataset.py`, `check_dataset.py`, `run_experiment.py`, `replay_checkpoints.py`, `make_plots.py`, `compare_results.py` and the sweeps |
| `tests/` | 95 unit tests |
| `SRS.md`, `SRS.html` | the requirements specification of the benchmark (requirement identifiers, limitations) |
| `RELATED_WORK.md`, `SMOKE_PATHLOSS_REPORT.md` | the literature notes behind the failure model, and a short path-loss smoke report |
| `setup.sh`, `run_all.sh`, `Makefile`, `requirements.txt` | install and run |
| `results_15seeds/` | the saved results of the 15-seed run (seeds 42 to 56) that the manuscript reports |

## 2. Set up

Python 3.9 or newer. CPU is enough for the tests and the smoke run; use a GPU for the full experiment.

```bash
./setup.sh --cpu
```

## 3. Verify the code

```bash
.venv/bin/python -m unittest discover -s tests
```

Expect `Ran 95 tests ... OK` (about 2 minutes on a laptop CPU). The tests cover:
- the reward and environment rules;
- each baseline in its own published form (NodeRank, greedy node mapping, the two policy-gradient attribute sets);
- the served-ratio counters, the handoff lifecycle and the radio model;
- checkpoint saving and replay: a loaded policy scores exactly as the in-memory one, and a replay may change only
  evaluation-only settings;
- the map recorder and plots: recording changes no metric, and every figure is written or skipped without failing a run.

Build the episode dataset, check it, and run the wiring check over all nine policies (about a minute):

```bash
make dataset
make check
make smoke
```

## 4. Rerun the experiment

```bash
.venv/bin/python scripts/run_experiment.py --workers 2 --device cuda --out-dir results_rerun
```

It trains and evaluates the nine policies on the same stored episodes for 42 seeds and writes `summary.csv`,
`per_seed_results.csv`, `significance_vs_proposed.csv` and `timeseries.csv`. Use `--seeds 42 43 44` for a short check.
It also saves every trained policy to `results_rerun/checkpoints/` (about 575 MB for 42 seeds).

When the results are written, the run also draws four map types (topology, allocation per policy, path loss and
SNR, mobility trace) into `results_rerun/maps/` and the six result figures into `results_rerun/figures/`, from
`results_rerun/map_data/` (about 130 MB for 42 seeds). Recording changes no result; `--no-plots` turns it off and
`scripts/make_plots.py results_rerun` redraws everything from the saved files. The plots need matplotlib, which
`setup.sh` installs; without it the run prints one line and still writes all CSV files.

To rescore saved policies under another evaluation setting without retraining, for example the corrected handoff
lifecycle:

```bash
make replay CKPT=results_rerun/checkpoints OUT=results_replay SET='env.fix_handoff_lifecycle=true'
```

## 5. Check the reported results

`results_15seeds/` is the run behind the reported tables and figures: 15 seeds (42 to 56), 30 test episodes per seed,
10,000 training steps.
- `summary.csv`: one row per policy; columns `test_*` are the main view (baselines in their own published
  configuration), columns `prov_*` the second view (every trained policy re-evaluated with the energy-saving sleep
  mode, failover and mobility relief on); `_mean` and `_std` are over seeds.
- `per_seed_results.csv` and `timeseries.csv`: the per-seed values and the running series behind the means and figures.
- `significance_vs_proposed.csv`: paired comparisons of each policy with MAGARL on the per-seed reward.
- `resolved_config.yaml`: the exact configuration of that run.

Three points that matter when comparing the files with the manuscript:
1. **The file holds eleven policies; the manuscript reports nine.** The run was made with the eleven-policy set
   (`experiment.policy_set=own11`), which also contains the migration references AlwaysMigrate and NeverMigrate. They
   are excluded from the manuscript's tables, figures and statistics. Their rows are in the files unchanged.
2. **Multiple-comparison correction.** The `p_holm` column in `significance_vs_proposed.csv` was computed with all ten
   comparisons of the eleven-policy run. The manuscript applies the Holm correction over its eight comparators (the nine
   policies without MAGARL itself). `p_raw` and `wins_over_target` are the same in both.
3. **The default set of this code is `own9`.** Each policy is trained and evaluated independently of the others (a
   unit test checks that a policy's result does not depend on which other policies are in the set), so a rerun with
   `own9` and the same seeds is expected to give the same rows for the nine policies as the saved run. The saved run
   itself is not a checkpoint replay: it was made before checkpoint saving existed, so no trained weights exist for it.

## 6. What a rerun is expected to reproduce

A rerun on other hardware may differ in the last digits (GPU nondeterminism); compare the means and the ranking, not
the 10th decimal. Training uses 10,000 steps per seed; the saved run took roughly 40 minutes per seed on a GPU server (an estimate, not a benchmark).
