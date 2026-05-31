@echo off
REM ============================================================================
REM run_overnight_e3.bat - E3 distillation, full chain, unattended overnight run.
REM
REM   train linear 768->128 head (teacher = full-768 L10 MaxSim)
REM     -> free old big index files to make disk room
REM     -> encode full corpus with the DISTILLED projection
REM     -> retrieve + eval at the depth that worked (tok-topk 192, nprobe 256)
REM     -> append metrics to results\results.jsonl
REM
REM Lessons baked in:
REM   * all params hard-coded (PowerShell `set` does NOT pass env vars to bat)
REM   * fail-fast: any step error stops the chain
REM   * per-step timestamped logs under logs\
REM   * deletes old 128-PCA big files first (E3 needs ~104 GiB; disk is tight)
REM   * larger --enc-batch to cut disk write/IO rounds on the slow disk
REM   * tok-topk 192 / nprobe 256 (the setting that actually lifted recall)
REM ============================================================================
setlocal enabledelayedexpansion

set "ROOT=%~dp0"
set "MODEL=%ROOT%bge-base-en-v1.5"
set "HF_HUB_OFFLINE=1"
set "TRANSFORMERS_OFFLINE=1"

set "DATA=%ROOT%hotpotqa"
set "CORPUS=%DATA%\corpus.jsonl"
set "QUERIES=%DATA%\queries.jsonl"
set "QTRAIN=%DATA%\qrels\train.tsv"
set "QTEST=%DATA%\qrels\test.tsv"

set "PROJ=%ROOT%distilled_proj_128.npz"
set "IDX=%ROOT%index_distill"
set "RES=%ROOT%results\results.jsonl"
set "LOGS=%ROOT%logs"

if not exist "%LOGS%"        mkdir "%LOGS%"
if not exist "%ROOT%results" mkdir "%ROOT%results"
if not exist "%ROOT%runs"    mkdir "%ROOT%runs"
if not exist "%IDX%"         mkdir "%IDX%"

REM timestamp for log filenames (locale-independent enough for most setups)
set "STAMP=%DATE:/=-%_%TIME::=-%"
set "STAMP=%STAMP: =0%"

echo ============================================================
echo [overnight] START  %DATE% %TIME%
echo [overnight] root=%ROOT%
echo ============================================================

REM -------- STEP 1: train the distilled projection head --------
echo [overnight] STEP 1/4 train projection head ...
python "%ROOT%train_proj.py" --corpus "%CORPUS%" --queries "%QUERIES%" --qrels "%QTRAIN%" --model "%MODEL%" --layer 10 --proj-dim 128 --out "%PROJ%" --epochs 3 --batch 32 --lr 1e-3 --temp 1.0 --infonce-weight 1.0 --doc-maxlen 180 --query-maxlen 32 > "%LOGS%\e3_1_train_%STAMP%.log" 2>&1
if errorlevel 1 goto :failed
if not exist "%PROJ%" ( echo [overnight] ERROR: projection not produced & goto :failed )
echo [overnight] STEP 1 done. projection at %PROJ%

REM -------- STEP 2: free disk (old 128-PCA big files) --------
echo [overnight] STEP 2/4 freeing old big index files ...
if exist "%ROOT%index\embeddings.f16.mmap" del "%ROOT%index\embeddings.f16.mmap"
if exist "%ROOT%index\ivfpq.faiss"         del "%ROOT%index\ivfpq.faiss"
echo [overnight] STEP 2 done.

REM -------- STEP 3: encode full corpus with the distilled projection --------
echo [overnight] STEP 3/4 encoding corpus with distilled projection ...
python "%ROOT%encode_l10.py" --corpus "%CORPUS%" --out-dir "%IDX%" --model "%MODEL%" --layer 10 --proj-dim 128 --proj-from "%PROJ%" --doc-maxlen 180 --enc-batch 384 > "%LOGS%\e3_2_encode_%STAMP%.log" 2>&1
if errorlevel 1 goto :failed
if not exist "%IDX%\embeddings.f16.mmap" ( echo [overnight] ERROR: embeddings not produced & goto :failed )
echo [overnight] STEP 3 done. index at %IDX%

REM -------- STEP 4: retrieve + eval (the depth that lifted recall) --------
echo [overnight] STEP 4/4 retrieving + evaluating ...
python "%ROOT%retrieve_l10.py" --index-dir "%IDX%" --queries "%QUERIES%" --qrels "%QTEST%" --run-out "%ROOT%runs\e3_distill_128.run.json" --model "%MODEL%" --nprobe 256 --tok-topk 192 --max-cand 1024 --query-batch 64 --tag e3_distill_d128_np256_tk192 --results "%RES%" > "%LOGS%\e3_3_retrieve_%STAMP%.log" 2>&1
if errorlevel 1 goto :failed
echo [overnight] STEP 4 done.

echo ============================================================
echo [overnight] ALL DONE  %DATE% %TIME%
echo [overnight] metrics appended to %RES%
echo [overnight] tail of retrieval log:
powershell -NoProfile -Command "Get-Content -Path '%LOGS%\e3_3_retrieve_%STAMP%.log' -Tail 8"
echo ============================================================
goto :eof

:failed
echo ============================================================
echo [overnight] FAILED at %DATE% %TIME% - see newest log in %LOGS%
echo ============================================================
exit /b 1
