#!/usr/bin/env bash
# Run the exposome pipeline.
#
#   ./run_pipeline.sh --test   simulated case-control study, then check the results -> results/test/
#   ./run_pipeline.sh          HELIX pregnancy exposures and birth weight            -> results/helix/
#
set -euo pipefail

SETTINGS=config/settings.yaml

if [[ "${1:-}" == "--test" ]]; then
    DATA=data/test
    OUT=results/test
    SEED=${SEED:-2026}

    echo "== 0. Check the mass calculations against published values"
    python scripts/chem.py

    echo "== 1. Simulate a nested case-control study with a known answer (seed $SEED)"
    python scripts/simulate_study.py "$DATA" "$SEED"

    echo "== 2. Drift correction, QC filter, values below the detection limit"
    python scripts/01_preprocess.py "$SETTINGS" "$DATA" "$OUT"

    echo "== 3. Annotate features by accurate mass and group ions of one molecule"
    python scripts/02_annotate.py "$SETTINGS" config/chemicals.tsv "$OUT"

    echo "== 4. Association scan: conditional logistic regression on every feature"
    python scripts/03_association.py "$SETTINGS" "$DATA" "$OUT"

    echo "== 5. Mixtures: quantile g-computation per chemical class"
    python scripts/04_mixtures.py "$SETTINGS" "$DATA" "$OUT"

    echo "== 6. Check the results against the planted truth"
    python scripts/check_test_results.py "$DATA" "$OUT"
else
    DATA=data/helix
    OUT=results/helix

    echo "== 1. Download the HELIX exposome data challenge files"
    python scripts/05_fetch_helix.py "$DATA"

    echo "== 2. Pregnancy chemicals and birth weight: one at a time, then as mixtures"
    python scripts/06_helix_analysis.py "$SETTINGS" "$DATA" "$OUT"
fi
echo "Done. Results are in $OUT/"
