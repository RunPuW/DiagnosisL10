@echo off
REM ============================================================================
REM run_e2_dimsweep.bat - E2: distilled-head dimension sweep (64 and 192).
REM
REM For each DIM: train distilled head -> encode full corpus -> retrieve+eval
REM   -> append metrics -> DELETE big files (keep only meta/proj/metrics).
REM
REM Lessons baked in (same as overnight E3):
REM   * all params hard-coded (PowerShell `set` does NOT pass env to bat)
REM   * fail-fast: any error stops the chain
REM   * per-step timestamped logs under logs\
REM   * pq-m chosen per dim so it divides proj_dim (64->m32, 192->m64)
REM   * retrieval at the proven depth: tok-topk 192 / nprobe 256 / max-cand 1024
REM
REM DISK: STEP 0 deletes the existing 128-distill big files (metrics already saved
REM in results.jsonl) so the two new dims have room. C: ~280 GiB.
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
set "RES=%ROOT%results\results.jsonl"
set "LOGS=%ROOT%logs"

if not exist "%LOGS%"        mkdir "%LOGS%"
if not exist "%ROOT%results" mkdir "%ROOT%results"
if not exist "%ROOT%runs"    mkdir "%ROOT%runs"

set "STAMP=%DATE:/=-%_%TIME::=-%"
set "STAMP=%STAMP: =0%"

echo ============================================================
echo [e2] START  %DATE% %TIME%
echo ============================================================

REM -------- STEP 0: free the existing 128-distill big files --------
echo [e2] STEP 0 freeing existing 128-distill big files (metrics already saved) ...
if exist "%ROOT%index_distill\embeddings.f16.mmap" del "%ROOT%index_distill\embeddings.f16.mmap"
if exist "%ROOT%index_distill\ivfpq.faiss"         del "%ROOT%index_distill\ivfpq.faiss"
echo [e2] STEP 0 done.

REM -------- run each dimension; args: DIM  PQ_M --------
call :do_dim 64  32
if errorlevel 1 goto :failed
call :do_dim 192 64
if errorlevel 1 goto :failed

echo ============================================================
echo [e2] ALL DONE  %DATE% %TIME%
echo [e2] metrics in %RES% (compare e2_distill_d64 / e2_distill_d192 vs e3_distill_d128 0.6574 / PCA 0.4614)
echo ============================================================
goto :eof

REM ===================== subroutine: one dimension =====================
:do_dim
set "DIM=%~1"
set "PQM=%~2"
set "PROJ=%ROOT%distilled_proj_%DIM%.npz"
set "IDX=%ROOT%index_distill_%DIM%"
if not exist "%IDX%" mkdir "%IDX%"

echo [e2][d%DIM%] train distilled head (pq-m=%PQM%) ...
python "%ROOT%train_proj.py" --corpus "%CORPUS%" --queries "%QUERIES%" --qrels "%QTRAIN%" --model "%MODEL%" --layer 10 --proj-dim %DIM% --out "%PROJ%" --epochs 3 --batch 32 --lr 1e-3 --temp 1.0 --infonce-weight 1.0 --doc-maxlen 180 --query-maxlen 32 > "%LOGS%\e2_d%DIM%_1train_%STAMP%.log" 2>&1
if errorlevel 1 ( echo [e2][d%DIM%] train FAILED & exit /b 1 )
if not exist "%PROJ%" ( echo [e2][d%DIM%] projection missing & exit /b 1 )

echo [e2][d%DIM%] encode corpus ...
python "%ROOT%encode_l10.py" --corpus "%CORPUS%" --out-dir "%IDX%" --model "%MODEL%" --layer 10 --proj-dim %DIM% --proj-from "%PROJ%" --doc-maxlen 180 --enc-batch 384 > "%LOGS%\e2_d%DIM%_2encode_%STAMP%.log" 2>&1
if errorlevel 1 ( echo [e2][d%DIM%] encode FAILED & exit /b 1 )
if not exist "%IDX%\embeddings.f16.mmap" ( echo [e2][d%DIM%] embeddings missing & exit /b 1 )

echo [e2][d%DIM%] retrieve + eval ...
python "%ROOT%retrieve_l10.py" --index-dir "%IDX%" --queries "%QUERIES%" --qrels "%QTEST%" --run-out "%ROOT%runs\e2_distill_d%DIM%.run.json" --model "%MODEL%" --pq-m %PQM% --nprobe 256 --tok-topk 192 --max-cand 1024 --query-batch 64 --tag e2_distill_d%DIM%_np256_tk192 --results "%RES%" > "%LOGS%\e2_d%DIM%_3retrieve_%STAMP%.log" 2>&1
if errorlevel 1 ( echo [e2][d%DIM%] retrieve FAILED & exit /b 1 )

echo [e2][d%DIM%] freeing big files (metrics logged) ...
del "%IDX%\embeddings.f16.mmap" "%IDX%\ivfpq.faiss" 2>nul
powershell -NoProfile -Command "Get-Content -Path '%LOGS%\e2_d%DIM%_3retrieve_%STAMP%.log' -Tail 6"
echo [e2][d%DIM%] DONE.
exit /b 0

:failed
echo ============================================================
echo [e2] FAILED at %DATE% %TIME% - see newest log in %LOGS%
echo ============================================================
exit /b 1
