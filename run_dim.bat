@echo off
REM ============================================================
REM run_dim.bat DIM  - E2: encode + retrieve at a given projection dim, log metrics.
REM   run_dim.bat 192
REM   run_dim.bat 256
REM Builds a SEPARATE index_d{DIM}\ so it never collides with the 128 baseline.
REM After eval it deletes the big files (embeddings + faiss) but keeps meta/proj/metrics.
REM
REM DISK: C: has ~280 GiB free. 128 index ~104 GiB already exists.
REM   192 needs ~145 GiB -> fits alongside 128.
REM   256 needs ~187 GiB -> does NOT fit alongside 128. Before running 256, free space:
REM     del index\embeddings.f16.mmap  index\ivfpq.faiss
REM   (128 metrics are already saved; you only lose the ability to re-retrieve 128 without re-encoding.)
REM ============================================================
setlocal
set "DIM=%~1"
if "%DIM%"=="" ( echo usage: run_dim.bat DIM   ^(e.g. 192 or 256^) & exit /b 1 )

set "ROOT=%~dp0"
set "MODEL=%ROOT%bge-base-en-v1.5"
set "HF_HUB_OFFLINE=1"
set "TRANSFORMERS_OFFLINE=1"
set "DATA=%ROOT%hotpotqa"
set "IDX=%ROOT%index_d%DIM%"
set "RES=%ROOT%results\results.jsonl"
if not exist "%ROOT%results" mkdir "%ROOT%results"
if not exist "%ROOT%runs" mkdir "%ROOT%runs"
if not exist "%IDX%" mkdir "%IDX%"

REM pq-m must divide DIM. 64 divides 128/192/256. Keep 64.
python "%ROOT%encode_l10.py" --corpus "%DATA%\corpus.jsonl" --out-dir "%IDX%" --model "%MODEL%" --layer 10 --proj-dim %DIM% --doc-maxlen 180 --enc-batch 256
if errorlevel 1 goto :error

python "%ROOT%retrieve_l10.py" --index-dir "%IDX%" --queries "%DATA%\queries.jsonl" --qrels "%DATA%\qrels\test.tsv" ^
  --run-out "%ROOT%runs\hotpotqa_l10_%DIM%.run.json" --model "%MODEL%" ^
  --pq-m 64 --tag e2_pca_d%DIM% --results "%RES%"
if errorlevel 1 goto :error

echo [run_dim] freeing big files for dim %DIM% (metrics already logged) ...
del "%IDX%\embeddings.f16.mmap" "%IDX%\ivfpq.faiss" 2>nul
echo [run_dim] done dim=%DIM%. See %RES%
goto :eof

:error
echo [run_dim] FAILED for dim %DIM% - see output above
exit /b 1
