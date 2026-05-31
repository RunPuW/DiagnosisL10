@echo off
REM ============================================================
REM run.bat - L10/128 ColBERT-style HotpotQA full-corpus retrieval (Windows)
REM   run.bat                  full run        -> index\
REM   set SMOKE=1 && run.bat   subset smoke    -> index_smoke\   (isolated)
REM   set SMOKE=               turn smoke off again
REM Paths are relative to this .bat. ASCII-only.
REM ============================================================
setlocal

set "ROOT=%~dp0"

REM ---- locally downloaded model + offline mode (do not touch HF hub) ----
set "MODEL=%ROOT%bge-base-en-v1.5"
set "HF_HUB_OFFLINE=1"
set "TRANSFORMERS_OFFLINE=1"

REM ---- config ----
set "LAYER=10"
set "PROJ_DIM=128"
set "DOC_MAXLEN=180"
set "ENC_BATCH=256"

REM ---- data: standard BEIR hotpotqa folder ----
set "DATA=%ROOT%hotpotqa"
set "CORPUS=%DATA%\corpus.jsonl"
set "QUERIES=%DATA%\queries.jsonl"
set "QRELS=%DATA%\qrels\test.tsv"

set "RUNS=%ROOT%runs"

REM ---- full vs smoke (smoke is fully isolated in its own index dir) ----
set "INDEX=%ROOT%index"
set "RUN_OUT=%RUNS%\hotpotqa_l10_128.run.json"
set "EXTRA_ENC="
set "EXTRA_RET="
if "%SMOKE%"=="1" (
  echo [run] SMOKE mode: 100k docs / 500 queries -^> index_smoke\
  set "INDEX=%ROOT%index_smoke"
  set "RUN_OUT=%RUNS%\hotpotqa_l10_128_smoke.run.json"
  set "EXTRA_ENC=--max-docs 100000"
  set "EXTRA_RET=--max-queries 500"
)

if not exist "%INDEX%" mkdir "%INDEX%"
if not exist "%RUNS%"  mkdir "%RUNS%"

echo [run] root=%ROOT%
echo [run] model=%MODEL%
echo [run] index=%INDEX%

REM ---- stage 1: encode corpus -> L10/128 index ----
python "%ROOT%encode_l10.py" --corpus "%CORPUS%" --out-dir "%INDEX%" --model "%MODEL%" --layer %LAYER% --proj-dim %PROJ_DIM% --doc-maxlen %DOC_MAXLEN% --enc-batch %ENC_BATCH% %EXTRA_ENC%
if errorlevel 1 goto :error

REM ---- stage 2: full-corpus MaxSim retrieval + eval ----
python "%ROOT%retrieve_l10.py" --index-dir "%INDEX%" --queries "%QUERIES%" --qrels "%QRELS%" --run-out "%RUN_OUT%" --model "%MODEL%" %EXTRA_RET%
if errorlevel 1 goto :error

echo [run] done. run=%RUN_OUT%
goto :eof

:error
echo [run] FAILED - see the output above
exit /b 1
