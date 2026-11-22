# Convenience wrapper. Everything here just calls setup.sh / run_all.sh.
VPY := .venv/bin/python

.PHONY: help setup dataset check smoke run replay plots pathloss clean distclean

help:
	@echo "make setup      install virtualenv + dependencies (auto-detects CUDA)"
	@echo "make dataset    build train/val/test episode splits"
	@echo "make check      validate the benchmark (gate — must pass before running)"
	@echo "make smoke      1-minute wiring check across all 9 models (own9 set)"
	@echo "make run        full experiment, 42 seeds from the config (SEEDS='42 43' to override, WORKERS=8)"
	@echo "make replay     re-score saved checkpoints: CKPT=results/checkpoints OUT=results_replay SET='env.fix_handoff_lifecycle=true'"
	@echo "make plots      redraw maps and result figures of a finished run: RES=results"
	@echo "make threshold  stress sweep: where each model breaks (AXIS=failure)"
	@echo "make pathloss   paired path-loss sweep (EXPONENTS='2.2 3.0 3.8' SHADOWING='0 4 8')"
	@echo "make clean      remove results and caches"
	@echo "make distclean  also remove the virtualenv and datasets"

setup:
	@./setup.sh

dataset:
	@$(VPY) scripts/build_dataset.py

check:
	@$(VPY) scripts/check_dataset.py

smoke:
	@$(VPY) scripts/run_experiment.py --smoke --out-dir results_smoke

# Empty: the 42 seeds (42-83) of configs/default.yaml (researcher's standard, 28 Oct 2026).
SEEDS ?=
SEEDS_ARG = $(if $(strip $(SEEDS)),--seeds $(SEEDS),)
WORKERS ?= 4
run:
	@./run_all.sh $(if $(strip $(SEEDS)),--seeds "$(SEEDS)",) --workers $(WORKERS) --skip-build

# Redraw the map plots and result figures from saved files (v4; a run draws them itself).
RES ?= results
plots:
	@$(VPY) scripts/make_plots.py $(RES)

# Replay of saved checkpoints under evaluation-only switches (v3; no retraining).
CKPT ?= results/checkpoints
OUT ?= results_replay
SET ?=
replay:
	@$(VPY) scripts/replay_checkpoints.py --checkpoints $(CKPT) --out-dir $(OUT) $(if $(strip $(SET)),--set $(SET),)

AXIS ?= failure
threshold:
	@$(VPY) scripts/threshold_test.py --axis $(AXIS) $(SEEDS_ARG)

EXPONENTS ?= 2.2 3.0 3.8
SHADOWING ?= 0 4 8
pathloss:
	@$(VPY) scripts/run_path_loss_sweep.py --exponents $(EXPONENTS) \
		--shadowing $(SHADOWING) $(SEEDS_ARG) --workers $(WORKERS)

clean:
	@rm -rf results results_smoke results_threshold run.log
	@find . -name __pycache__ -type d -exec rm -rf {} + 2>/dev/null || true
	@echo "cleaned results and caches"

distclean: clean
	@rm -rf .venv datasets
	@echo "removed virtualenv and datasets"
