@echo off
REM ============================================================
REM sweep_recall_d64.bat - search depth ablation on distilled 64d.
REM
REM Goal: prove 0.6499 is not search-limited. Test 6 configs across
REM nprobe / tok-topk / max-cand grid.
REM
REM Step 1: rebuild 64d index (encode + IVFPQ build, ~40 min)
REM Step 2: run 6 retrieval configs (~10 min each)
REM Step 3: clean up big files
REM ============================================================
setlocal
set "ROOT=%~dp0"
set "MODEL=%ROOT%bge-base-en-v1.5"
set "HF_HUB_OFFLINE=1"
set "TRANSFORMERS_OFFLINE=1"
set "PATH=C:\Users\vipuser\miniconda3;C:\Users\vipuser\miniconda3\Scripts;%PATH%"
set "CORPUS=%ROOT%hotpotqa\corpus.jsonl"
set "QUERIES=%ROOT%hotpotqa\queries.jsonl"
set "QRELS=%ROOT%hotpotqa\qrels\test.tsv"
set "PROJ=%ROOT%distilled_proj_64.npz"
set "IDX=%ROOT%index_distill_64"
set "RES=%ROOT%results\results.jsonl"
set "LOGS=%ROOT%logs"
if not exist "%LOGS%"        mkdir "%LOGS%"
if not exist "%ROOT%results" mkdir "%ROOT%results"
if not exist "%ROOT%runs"    mkdir "%ROOT%runs"

set "STAMP=%DATE:/=-%_%TIME::=-%"
set "STAMP=%STAMP: =0%"

echo ============================================================
echo [d64-sweep] START %DATE% %TIME%
echo ============================================================

REM -------- Step 1: rebuild 64d index --------
echo [d64-sweep] Step 1/3 encoding corpus with distilled 64d ...
python "%ROOT%encode_l10.py" --corpus "%CORPUS%" --out-dir "%IDX%" --model "%MODEL%" --layer 10 --proj-dim 64 --proj-from "%PROJ%" --doc-maxlen 180 --enc-batch 384 > "%LOGS%\d64_sweep_encode_%STAMP%.log" 2>&1
if errorlevel 1 goto :failed
if not exist "%IDX%\embeddings.f16.mmap" ( echo [d64-sweep] ERROR: embeddings missing & goto :failed )
echo [d64-sweep] Step 1 done.

REM -------- Step 2: depth ablation (6 configs) --------
echo [d64-sweep] Step 2/3 search depth ablation (6 configs) ...

REM A: current setting (baseline)
call :run d64_A_np256_tk192_mc1024   256  192  1024
if errorlevel 1 goto :failed

REM B: lower nprobe (search fewer clusters)
call :run d64_B_np128_tk192_mc1024   128  192  1024
if errorlevel 1 goto :failed

REM C: lower tok-topk (shallower per-token retrieval)
call :run d64_C_np256_tk128_mc1024   256  128  1024
if errorlevel 1 goto :failed

REM D: deeper candidate generation
call :run d64_D_np512_tk256_mc1024   512  256  1024
if errorlevel 1 goto :failed

REM E: larger candidate pool
call :run d64_E_np256_tk192_mc2048   256  192  2048
if errorlevel 1 goto :failed

REM F: maximum depth (search ceiling)
call :run d64_F_np512_tk256_mc2048   512  256  2048
if errorlevel 1 goto :failed

echo ============================================================
echo [d64-sweep] ALL DONE %DATE% %TIME%
echo [d64-sweep] results in %RES%
echo ============================================================

REM -------- Step 3: clean up big files --------
echo [d64-sweep] Step 3/3 cleaning up big files ...
del "%IDX%\embeddings.f16.mmap" "%IDX%\ivfpq.faiss" 2>nul
goto :eof

:run
set "TAG=%~1"
set "NP=%~2"
set "TK=%~3"
set "MC=%~4"
echo [d64-sweep] %TAG% (nprobe=%NP% tok-topk=%TK% max-cand=%MC%) ...
python "%ROOT%retrieve_l10.py" --index-dir "%IDX%" --queries "%QUERIES%" --qrels "%QRELS%" --model "%MODEL%" --pq-m 32 --nprobe %NP% --tok-topk %TK% --max-cand %MC% --run-out "%ROOT%runs\%TAG%.run.json" --tag %TAG% --results "%RES%" > "%LOGS%\d64_sweep_%TAG%_%STAMP%.log" 2>&1
if errorlevel 1 ( echo [d64-sweep] %TAG% FAILED & exit /b 1 )
powershell -NoProfile -Command "Get-Content -Path '%LOGS%\d64_sweep_%TAG%_%STAMP%.log' -Tail 6"
echo [d64-sweep] %TAG% done.
exit /b 0

:failed
echo [d64-sweep] *** FAILED at %DATE% %TIME% ***
exit /b 1
