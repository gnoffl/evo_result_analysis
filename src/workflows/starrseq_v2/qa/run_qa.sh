#!/usr/bin/env bash
# The QA run of 2026-10-22: pools the three contributor sheets with Gernot's own
# selection output and writes candidates.fa / metadata_kept.csv / removed_<sheet>.csv into qa/output/.
#
# Sheet order matters: the first occurrence of a duplicated sequence becomes the
# ordered representative, so selection_gernot.csv comes first to keep our own ids.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
QA_DIR="$REPO_ROOT/src/workflows/starrseq_v2/qa"

INPUT_DIR="$QA_DIR/input/autoTRAIT"
SEQUENCE_DIR="$INPUT_DIR/sequence_selection"

cd "$REPO_ROOT"
conda run -n deepCREshap python -m src.workflows.starrseq_v2.qa.check_upload_sheets \
    "$INPUT_DIR/configs" \
    "$QA_DIR/output" \
    "$SEQUENCE_DIR/gernot/selection_gernot.csv" \
    "$SEQUENCE_DIR/ankur/all_constructs.csv" \
    "$SEQUENCE_DIR/julian/autoTRAIT_batch_constructs_phase_Sep26.ods" \
    "$SEQUENCE_DIR/julian/top500_selection.ods"
