@echo off
:: Run the whole pipeline in order (Windows). Activate the conda environment first:
::     conda activate gimre
:: Each step skips work that is already done, so the script can be stopped and started again.
setlocal
cd /d "%~dp0"
if not exist logs mkdir logs
set PYTHONUNBUFFERED=1
if not defined PY set PY=python

call :step 00_metadata          scripts\00_metadata.py
call :step 01_shortcut_audit    scripts\01_shortcut_audit.py
call :step download_data        scripts\download_data.py
call :step 03_extract_features  scripts\03_extract_features.py
call :step 02_leakage_audit     scripts\02_leakage_audit.py
call :step 04_benchmark         scripts\04_benchmark.py
call :step 05_cnxtgem           scripts\05_cnxtgem_finetune.py
call :step 05_cnxtgem_colouraug scripts\05_cnxtgem_finetune.py --colour-aug
call :step 07_external_raw      scripts\07_external_validation.py
call :step 07_external_macenko  scripts\07_external_validation.py --variant macenko
call :step 08_stats_figures     scripts\08_stats_figures.py
call :step paper_figures        paper\figures\make_all.py
call :step paper_tables         paper\tables\build_tables.py

echo [%time%] finished. Tables: results\tables  Figures: results\figures, results\paper
endlocal
exit /b 0

:step
echo [%time%] %1
%PY% %2 %3 %4 >> logs\%1.log 2>&1 || echo     failed, see logs\%1.log
exit /b 0
