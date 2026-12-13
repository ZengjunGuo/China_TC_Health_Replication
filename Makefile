PYTHON ?= python3
PAPER_DATA ?= release/paper_data
HISTORICAL_ANALYSIS ?= build/historical_analysis
FIGURE_BUILD ?= build/historical_figures
FIGURE7_DATA ?= release/figure7_data
FIGURE3_DATA ?= release/figure3_data
PIPELINE := 05_src/paper_pipeline

.PHONY: help smoke test-light test-health test-launchers audit-public-boundary audit-public-release ci-public-boundary validate-release compare-release test-release build-historical build-release build-release-direct validate-figure3 validate-figure7 build-figure7 ci-release ci-figure3 ci-figure7 ci ci-review

help:
	@echo "make validate-supply   Rebuild Table 3 and check Figures 3, 5, 6 and 7"
	@echo "make check-supply-inputs   Also verify the 520 local city-years"
	@echo "make smoke             Check registry paths, wrapper targets and Python syntax"
	@echo "make test-light        Run tests that need no raw data or model environment"
	@echo "make ci-public-boundary Check paths, secrets, links and public file sizes"
	@echo "make audit-public-release Also require licenses and data-rights closure"
	@echo "make validate-release  Validate PAPER_DATA (default: release/paper_data)"
	@echo "make compare-release   Compare PAPER_DATA with CANDIDATE table by table"
	@echo "make test-release      Run validator mutation tests against release/paper_data"
	@echo "make test-health       Run H10-H13 health-chain unit tests; requires the geospatial model environment"
	@echo "make test-launchers    Import all model backends; requires the model environment"
	@echo "make Compare the active model runtime and historical CLIMADA trees with the recorded snapshot"
	@echo "make build-historical  Build historical analyses from formal city-year model tables"
	@echo "make build-release     Build PAPER_DATA from registered local intermediate outputs"
	@echo "make build-release-direct Build PAPER_DATA using HISTORICAL_ANALYSIS"
	@echo "make validate-figure3  Validate release/figure3_data"
	@echo "make validate-figure7  Validate release/figure7_data"
	@echo "make build-figure7     Build release/figure7_data from registered intermediates"
	@echo "make ci                Run the same lightweight checks as GitHub Actions"
	@echo "make ci-review         Run lightweight CI plus portable H10-H13 health tests"

smoke:
	$(PYTHON) $(PIPELINE)/smoke_registry.py

test-light:
	$(PYTHON) -m unittest discover -s $(PIPELINE)/tests -p 'test_registry_smoke.py' -v
	$(PYTHON) -m unittest discover -s $(PIPELINE)/tests -p 'test_release_safety.py' -v
	$(PYTHON) -m unittest discover -s $(PIPELINE)/tests -p 'test_variable_schema.py' -v
	$(PYTHON) -m unittest discover -s $(PIPELINE)/tests -p 'test_public_repository_boundary.py' -v
	$(PYTHON) -m unittest discover -s $(PIPELINE)/tests -p 'test_make_ci.py' -v
	$(PYTHON) -m unittest discover -s $(PIPELINE)/tests -p 'test_scientific_kernels.py' -v

test-health:
	$(PYTHON) -m unittest discover -s 05_src/health/tests -p 'test_*.py' -v

test-launchers:
	$(PYTHON) -m unittest discover -s $(PIPELINE)/tests -p 'test_launch_backend.py' -v
	$(PYTHON) -m unittest discover -s $(PIPELINE)/tests -p 'test_backend_path_portability.py' -v

audit-public-boundary:
	$(PYTHON) 05_src/tools/audit_public_repository.py --root . --no-report

audit-public-release:
	$(PYTHON) 05_src/tools/audit_public_repository.py --root . --no-report --require-release-ready

ci-public-boundary: audit-public-boundary

validate-release:
	@test -d "$(PAPER_DATA)" || { echo "Missing paper-data package: $(PAPER_DATA)" >&2; exit 2; }
	$(PYTHON) $(PIPELINE)/release/validate_paper_data.py --root "$(PAPER_DATA)"

compare-release:
	@test -n "$(CANDIDATE)" || { echo "Set CANDIDATE=/path/to/rebuilt/paper_data" >&2; exit 2; }
	$(PYTHON) $(PIPELINE)/release/compare_paper_data.py "$(PAPER_DATA)" "$(CANDIDATE)"

test-release:
	@test -d "release/paper_data" || { echo "Missing tracked release/paper_data" >&2; exit 2; }
	$(PYTHON) -m unittest discover -s $(PIPELINE)/tests -p 'test_validate_paper_data.py' -v
	$(PYTHON) -m unittest discover -s $(PIPELINE)/tests -p 'test_compare_paper_data.py' -v

build-historical:
	$(PYTHON) $(PIPELINE)/historical/build_historical_analysis.py --output-dir "$(HISTORICAL_ANALYSIS)"

build-release:
	$(PYTHON) $(PIPELINE)/release/build_paper_data.py --output "$(PAPER_DATA)"

build-release-direct:
	@test -d "$(HISTORICAL_ANALYSIS)" || { echo "Missing historical analysis: $(HISTORICAL_ANALYSIS); run make build-historical first." >&2; exit 2; }
	$(PYTHON) $(PIPELINE)/release/build_paper_data.py --historical-analysis-dir "$(HISTORICAL_ANALYSIS)" --output "$(PAPER_DATA)"

validate-figure3:
	@test -d "$(FIGURE3_DATA)" || { echo "Missing Figure 3 data package: $(FIGURE3_DATA)" >&2; exit 2; }
	$(PYTHON) $(PIPELINE)/figures/validate_figure3_data.py --root "$(FIGURE3_DATA)"

validate-figure7:
	@test -d "$(FIGURE7_DATA)" || { echo "Missing Figure 7 data package: $(FIGURE7_DATA)" >&2; exit 2; }
	$(PYTHON) $(PIPELINE)/figures/validate_figure7_data.py --root "$(FIGURE7_DATA)"

build-figure7:
	$(PYTHON) $(PIPELINE)/figures/build_figure7_data.py --output "$(FIGURE7_DATA)"

ci-release:
	@set -e; \
	if [ -d "$(PAPER_DATA)" ]; then \
		$(PYTHON) $(PIPELINE)/release/validate_paper_data.py --root "$(PAPER_DATA)"; \
		$(PYTHON) -m unittest discover -s $(PIPELINE)/tests -p 'test_validate_paper_data.py' -v; \
		$(PYTHON) -m unittest discover -s $(PIPELINE)/tests -p 'test_compare_paper_data.py' -v; \
	else \
		echo "No $(PAPER_DATA) directory: release-package validation skipped."; \
	fi

ci-figure3:
	@set -e; \
	if [ -d "$(FIGURE3_DATA)" ]; then \
		$(PYTHON) $(PIPELINE)/figures/validate_figure3_data.py --root "$(FIGURE3_DATA)"; \
	else \
		echo "No $(FIGURE3_DATA) directory: Figure 3 validation skipped."; \
	fi

ci-figure7:
	@set -e; \
	if [ -d "$(FIGURE7_DATA)" ]; then \
		$(PYTHON) $(PIPELINE)/figures/validate_figure7_data.py --root "$(FIGURE7_DATA)"; \
	else \
		echo "No $(FIGURE7_DATA) directory: Figure 7 validation skipped."; \
	fi

ci: ci-public-boundary smoke test-light ci-release ci-figure3 ci-figure7 validate-supply

ci-review: ci test-health

.PHONY: validate-supply check-supply-inputs
validate-supply:
	$(PYTHON) $(PIPELINE)/release/check_supply.py --package
	$(PYTHON) -m unittest discover -s $(PIPELINE)/tests -p 'test_supply_release.py' -v

check-supply-inputs:
	$(PYTHON) $(PIPELINE)/release/check_supply.py --package --model-root .

.PHONY: build-history-figures check-resolution
build-history-figures:
	$(PYTHON) $(PIPELINE)/figures/build_historical_figures.py --output "$(FIGURE_BUILD)"
	$(PYTHON) 05_src/visualization/export_fig05_period_loss_rate_data.py --output "$(FIGURE_BUILD)/figure5_data"

check-resolution:
	$(PYTHON) $(PIPELINE)/historical/check_resolution.py
