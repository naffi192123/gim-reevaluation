#!/usr/bin/env bash
# Run the whole pipeline in order. Each step skips work that is already done, so the script can be
# interrupted and started again. Logs go to logs/.
set -uo pipefail
cd "$(dirname "$0")"
mkdir -p logs
export PYTHONUNBUFFERED=1
PY=${PY:-python}

step() {  # step <name> <command...>
  local name=$1; shift
  echo "[$(date +%H:%M:%S)] $name"
  "$@" >> "logs/$name.log" 2>&1 || echo "    failed, see logs/$name.log"
}

step 00_metadata          $PY scripts/00_metadata.py
step 01_shortcut_audit    $PY scripts/01_shortcut_audit.py
step download_data        $PY scripts/download_data.py
step 03_extract_features  $PY scripts/03_extract_features.py
step 02_leakage_audit     $PY scripts/02_leakage_audit.py
step 04_benchmark         $PY scripts/04_benchmark.py
step 05_cnxtgem           $PY scripts/05_cnxtgem_finetune.py
step 05_cnxtgem_colouraug $PY scripts/05_cnxtgem_finetune.py --colour-aug
step 07_external_raw      $PY scripts/07_external_validation.py
step 07_external_macenko  $PY scripts/07_external_validation.py --variant macenko
step 08_stats_figures     $PY scripts/08_stats_figures.py
step paper_figures        $PY paper/figures/make_all.py
step paper_tables         $PY paper/tables/build_tables.py

echo "[$(date +%H:%M:%S)] finished. Tables: results/tables  Figures: results/figures, results/paper"
