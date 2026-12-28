@echo off
setlocal EnableExtensions DisableDelayedExpansion
chcp 65001 >nul

set "ROOT=%~dp0"
for %%I in ("%ROOT%.") do set "ROOT=%%~fI"
set "PY=%ROOT%\.venv-hel311\Scripts\python.exe"

rem Keep the DG4 document queue as an INPUT SOURCE only.
rem Do not delete the JSONL queue, its metadata, or the source corpora.
set "QUEUE_DIR=%ROOT%\experiments\hel_dynamic_growth_04"
set "QUEUE=%QUEUE_DIR%\training_queue.jsonl"
set "QUEUE_META=%QUEUE_DIR%\training_queue.meta.json"

rem Completely separate fresh native RFS2 graph family.
set "FRESH_STORE=%ROOT%\experiments\hel_dynamic_growth_05\rfs2_native"

rem Separate RFS2-native generative model checkpoint directory.
set "GEN_DATA=%ROOT%\experiments\hel_fractal_01\data"
set "GEN_CONFIG=%ROOT%\experiments\HEL_FRACTAL_02_200M_GTX1650.json"
set "GEN_OUT=%ROOT%\experiments\hel_fractal_02\checkpoints_rfs2_native"

pushd "%ROOT%" >nul

if not exist "%PY%" (
    echo [ERROR] Python environment not found:
    echo %PY%
    echo Check this batch file is in the RFS2_AI project root.
    popd
    pause
    exit /b 1
)

:MENU
echo.
echo ============================================================
echo        HEL - CLEAN START / RFS2-NATIVE PIPELINE
echo ============================================================
echo.
echo 1. Start HEL graph learning FROM ZERO (RFS2 only, no SQLite)
echo 2. Resume clean RFS2 graph learning from latest revision
echo 3. Train / resume HEL Fractal 0.2 generator (~200M FP32)
echo 4. Generate using the clean RFS2 graph and trained generator
echo 0. Exit
echo.
set "ACTION="
set /p "ACTION=Select action: "

if "%ACTION%"=="1" (
    call :START_FRESH_GRAPH
    if errorlevel 1 goto STEP_FAILED
    goto STEP_DONE
)
if "%ACTION%"=="2" (
    call :RESUME_GRAPH
    if errorlevel 1 goto STEP_FAILED
    goto STEP_DONE
)
if "%ACTION%"=="3" (
    call :TRAIN_GENERATOR
    if errorlevel 1 goto STEP_FAILED
    goto STEP_DONE
)
if "%ACTION%"=="4" (
    call :GENERATE
    if errorlevel 1 goto STEP_FAILED
    goto STEP_DONE
)
if "%ACTION%"=="0" goto EXIT_OK

echo Invalid selection.
goto MENU

:START_FRESH_GRAPH
echo.
echo [FRESH] Starting new HEL Dynamic Growth graph family in RFS2.
echo No DG4 SQLite database or checkpoint will be opened.
echo.
if not exist "%QUEUE%" (
    echo [ERROR] Missing document queue:
    echo %QUEUE%
    echo Keep this JSONL file when removing old SQLite graph files.
    exit /b 1
)
if not exist "%QUEUE_META%" (
    echo [ERROR] Missing queue metadata:
    echo %QUEUE_META%
    echo Keep this JSON file when removing old SQLite graph files.
    exit /b 1
)
if exist "%FRESH_STORE%\*.rfs2" (
    echo [ERROR] The fresh RFS2 store already contains revision archives:
    echo %FRESH_STORE%
    echo Refusing to overwrite or fork existing model state.
    echo Choose resume option 2 or configure a new empty output directory.
    exit /b 1
)

if not exist "%FRESH_STORE%" mkdir "%FRESH_STORE%"

set "EPOCHS=3"
set /p "EPOCHS=Number of graph-learning epochs [3]: "
if not defined EPOCHS set "EPOCHS=3"

echo.
echo Starting from an empty HEL graph.
echo Storage: RFS2 immutable revisions only.
echo Workers: 1; documents per batch: 1 (conservative SSD I/O).
echo.
"%PY%" -u -m experiments.HEL_DG_05_TRAIN_RFS2 --queue "%QUEUE%" --queue-meta "%QUEUE_META%" --output-dir "%FRESH_STORE%" --epochs "%EPOCHS%" --batch-documents 1 --workers 1 --legacy-cache-mib 32
if errorlevel 1 exit /b 1
exit /b 0

:RESUME_GRAPH
echo.
if not exist "%QUEUE%" (
    echo [ERROR] Missing document queue: %QUEUE%
    exit /b 1
)
if not exist "%QUEUE_META%" (
    echo [ERROR] Missing queue metadata: %QUEUE_META%
    exit /b 1
)
if not exist "%FRESH_STORE%\*.rfs2" (
    echo [ERROR] No native RFS2 revisions found.
    echo Start from zero using option 1 first.
    exit /b 1
)

set "EPOCHS=5"
set /p "EPOCHS=Target total graph epochs [5]: "
if not defined EPOCHS set "EPOCHS=5"

echo Continuing from the sole latest RFS2 leaf.
"%PY%" -u -m experiments.HEL_DG_05_TRAIN_RFS2 --queue "%QUEUE%" --queue-meta "%QUEUE_META%" --output-dir "%FRESH_STORE%" --resume-revision latest --epochs "%EPOCHS%" --batch-documents 1 --workers 1 --legacy-cache-mib 32
if errorlevel 1 exit /b 1
exit /b 0

:TRAIN_GENERATOR
echo.
if not exist "%GEN_CONFIG%" (
    echo [ERROR] Missing Fractal config: %GEN_CONFIG%
    exit /b 1
)
if not exist "%GEN_DATA%\metadata.json" (
    echo [ERROR] Missing byte dataset: %GEN_DATA%\metadata.json
    exit /b 1
)

set "STEPS=50000"
echo This trains approximately 200M FP32 parameters.
echo GTX 1650 4 GiB compatibility and final quality are not confirmed.
set /p "STEPS=Target total training steps [50000]: "
if not defined STEPS set "STEPS=50000"

if not exist "%GEN_OUT%" mkdir "%GEN_OUT%"
if exist "%GEN_OUT%\latest.rfs2" (
    echo Existing native Fractal checkpoint found: resuming.
    "%PY%" -u -m experiments.HEL_FRACTAL_02_200M_TRAIN_RFS2 --config "%GEN_CONFIG%" --data-dir "%GEN_DATA%" --output-dir "%GEN_OUT%" --resume "%GEN_OUT%\latest.rfs2" --steps "%STEPS%"
) else (
    echo Starting a new Fractal checkpoint family from random initialization.
    "%PY%" -u -m experiments.HEL_FRACTAL_02_200M_TRAIN_RFS2 --config "%GEN_CONFIG%" --data-dir "%GEN_DATA%" --output-dir "%GEN_OUT%" --steps "%STEPS%"
)
if errorlevel 1 exit /b 1
exit /b 0

:GENERATE
echo.
if not exist "%FRESH_STORE%\*.rfs2" (
    echo [ERROR] Clean RFS2 graph is missing. Run option 1 first.
    exit /b 1
)
if not exist "%GEN_OUT%\best.rfs2" (
    echo [ERROR] Trained Fractal best.rfs2 is missing:
    echo %GEN_OUT%\best.rfs2
    echo Train the generator using option 3.
    exit /b 1
)

"%PY%" -u -m experiments.HEL_DG_05_GENERATE --generator-checkpoint "%GEN_OUT%\best.rfs2" --graph-dir "%FRESH_STORE%" --prompt "Объясни связь между понятиями из памяти HEL." --language ru --max-new-bytes 256 --device auto
if errorlevel 1 exit /b 1
exit /b 0

:STEP_DONE
echo.
echo [OK] Selected stage completed.
pause
goto MENU

:STEP_FAILED
echo.
echo [STOP] Stage failed. No later stages were started.
echo No SQLite migration was started by this menu.
pause
goto MENU

:EXIT_OK
popd
echo Exiting.
exit /b 0
