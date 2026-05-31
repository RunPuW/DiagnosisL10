@echo off
REM ============================================================
REM sweep_recall.bat - E1: recall ablation (reuses index\, no rebuild).
REM
REM Purpose: hold the refinement budget modest (max-cand small, so disk reads on a
REM 32 GiB box stay bounded) and vary ONLY the candidate-generation depth (nprobe,
REM tok-topk). If R@1000 climbs with depth -> bottleneck is approximate recall.
REM If it plateaus -> bottleneck is the L10 representation.
REM
REM Baseline already in your logs: nprobe64 topk128 maxcand1024 -> nDCG 0.4614, R@1k 0.729.
REM ============================================================
setlocal
set "ROOT=%~dp0"
set "MODEL=%ROOT%bge-base-en-v1.5"
set "HF_HUB_OFFLINE=1"
set "TRANSFORMERS_OFFLINE=1"
set "Q=%ROOT%hotpotqa\queries.jsonl"
set "QR=%ROOT%hotpotqa\qrels\test.tsv"
set "IDX=%ROOT%index"
set "RES=%ROOT%results\results.jsonl"
if not exist "%ROOT%results" mkdir "%ROOT%results"
if not exist "%ROOT%runs" mkdir "%ROOT%runs"

REM only nprobe + tok-topk change; max-cand stays 1024 to keep per-query disk reads bounded
call :run e1_np128_tk128  128 128 1024
call :run e1_np256_tk192  256 192 1024
call :run e1_np512_tk256  512 256 1024
echo [sweep] done. See %RES%
goto :eof

:run
set "TAG=%~1"
python "%ROOT%retrieve_l10.py" --index-dir "%IDX%" --queries "%Q%" --qrels "%QR%" ^
  --run-out "%ROOT%runs\%TAG%.run.json" --model "%MODEL%" ^
  --nprobe %~2 --tok-topk %~3 --max-cand %~4 --tag %TAG% --results "%RES%"
goto :eof
