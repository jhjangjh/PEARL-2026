#!/usr/bin/env bash
# Training data from the simulator logs of the train splits (CPU only; data environment, requirements/data.txt).
#   bash scripts/1_build_data.sh
set -euo pipefail
source "$(dirname "$0")/config.sh"
python tools/build_items.py dynsuperclevr --root "$DYN_ROOT" --out "$WORK/items/dynsuperclevr"
python tools/build_items.py comphy --root "$COMPHY_ROOT" --out "$WORK/items/comphy"
python tools/build_datasets.py --items "$WORK/items/dynsuperclevr" "$WORK/items/comphy" --out "$WORK/datasets"
