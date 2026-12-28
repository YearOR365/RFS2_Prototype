@echo off
setlocal EnableExtensions DisableDelayedExpansion
chcp 65001 >nul

set "ROOT=%~dp0"
for %%I in ("%ROOT%.") do set "ROOT=%%~fI"
set "PY=%ROOT%\.venv-hel311\Scripts\python.exe"
set "DG4=%ROOT%\experiments\hel_dynamic_growth_04"
set "LEGACY_DB=%DG4%\domain_graph.sqlite3"
set "CHECKPOINT=%DG4%\latest.rfs2"
set "STORE=%DG4%\rfs2_native"
set "QUEUE=%DG4%\training_queue.jsonl"
set "QUEUE_META=%DG4%\training_queue.meta.json"
set "SPOOL=%TEMP%\hel-rfs2-dg4-migration-spool"
set "GEN_DATA=%ROOT%\experiments\hel_fractal_01\data"
set "GEN_CONFIG=%ROOT%\experiments\HEL_FRACTAL_02_200M_GTX1650.json"
set "GEN_OUT=%ROOT%\experiments\hel_fractal_02\checkpoints"
set "IMPORT_REV=dg04-import-2026-12-28"
set "RAW_BASE=https://raw.githubusercontent.com/YearOR365/RFS2_Prototype/feature/hel-dynamic-rfs2-native-integration-2026-12-28"

if not exist "%PY%" (
    echo [ERROR] Python environment not found:
    echo         %PY%
    echo Check that this BAT file is in the RFS2_AI project root.
    pause
    exit /b 1
)

pushd "%ROOT%" >nul
call :UPDATE_MIGRATOR
if errorlevel 1 (
    echo [ERROR] Could not update hel\rfs2_columns.py.
    popd
    pause
    exit /b 1
)

:MENU
echo.
echo ============================================================
echo            HEL / RFS2 pipeline
echo ============================================================
echo Project: %ROOT%
echo.
echo 1. Migrate DG4 checkpoint to RFS2 and inspect the import
echo 2. Continue HEL DG05 graph learning from latest RFS2 revision
echo 3. Train / resume HEL Fractal 0.2 (about 200M parameters)
echo 4. Generate a response using the RFS2 graph
echo 5. Run all stages in sequence (includes long model training)
echo 0. Exit
echo.
set "ACTION="
set /p "ACTION=Select action: "

if "%ACTION%"=="1" (
    call :DO_MIGRATION
    if errorlevel 1 goto STEP_FAILED
    goto STEP_DONE
)
if "%ACTION%"=="2" (
    call :DO_GRAPH_TRAINING
    if errorlevel 1 goto STEP_FAILED
    goto STEP_DONE
)
if "%ACTION%"=="3" (
    call :DO_GENERATOR_TRAINING
    if errorlevel 1 goto STEP_FAILED
    goto STEP_DONE
)
if "%ACTION%"=="4" (
    call :DO_GENERATION
    if errorlevel 1 goto STEP_FAILED
    goto STEP_DONE
)
if "%ACTION%"=="5" (
    call :DO_MIGRATION
    if errorlevel 1 goto STEP_FAILED
    call :DO_GRAPH_TRAINING
    if errorlevel 1 goto STEP_FAILED
    call :DO_GENERATOR_TRAINING
    if errorlevel 1 goto STEP_FAILED
    call :DO_GENERATION
    if errorlevel 1 goto STEP_FAILED
    goto STEP_DONE
)
if "%ACTION%"=="0" goto EXIT_OK

echo Invalid selection.
goto MENU

:STEP_DONE
echo.
echo [OK] Selected stage completed.
pause
goto MENU

:STEP_FAILED
echo.
echo [STOP] Stage failed. No later stages were started.
echo Review the error above. Source SQLite and the DG4 checkpoint are not deleted.
pause
goto MENU

:DO_MIGRATION
echo.
echo [1/2] DG4 read-only snapshot parity check and RFS2 import
if not exist "%LEGACY_DB%" (
    echo [ERROR] Missing legacy database: %LEGACY_DB%
    exit /b 1
)
if not exist "%CHECKPOINT%" (
    echo [ERROR] Missing DG4 checkpoint: %CHECKPOINT%
    exit /b 1
)

call :GET_IMPORT_ARCHIVE
if errorlevel 1 exit /b 1

if exist "%STORE%\%IMPORT_ARCHIVE%" (
    echo [INFO] Import revision already exists. Skipping duplicate migration.
) else (
    if exist "%STORE%\*.rfs2" (
        echo [ERROR] RFS2 store already contains other revisions, but the
        echo         expected DG4 import revision is absent.
        echo         Refusing to create a second root or overwrite anything.
        exit /b 1
    )
    if not exist "%STORE%" mkdir "%STORE%"
    if not exist "%SPOOL%" mkdir "%SPOOL%"

    "%PY%" -m experiments.HEL_DG_04_MIGRATE_TO_RFS2 --legacy-sqlite "%LEGACY_DB%" --checkpoint "%CHECKPOINT%" --output-dir "%STORE%" --revision "%IMPORT_REV%" --temp-dir "%SPOOL%"
    if errorlevel 1 exit /b 1
)

echo.
echo [2/2] Read-only inspection of imported RFS2 graph
"%PY%" -m experiments.HEL_DG_05_INSPECT_RFS2 --store-dir "%STORE%" --revision "%IMPORT_REV%" --cache-mib 32
if errorlevel 1 exit /b 1
exit /b 0

:DO_GRAPH_TRAINING
echo.
if not exist "%QUEUE%" (
    echo [ERROR] Missing DG4 training queue: %QUEUE%
    exit /b 1
)
if not exist "%QUEUE_META%" (
    echo [ERROR] Missing DG4 queue metadata: %QUEUE_META%
    exit /b 1
)
if not exist "%STORE%\*.rfs2" (
    echo [ERROR] No RFS2 import found. Run option 1 first.
    exit /b 1
)

set "GRAPH_EPOCHS=3"
set /p "GRAPH_EPOCHS=Target graph epochs [3]: "
if not defined GRAPH_EPOCHS set "GRAPH_EPOCHS=3"

echo Continuing from the sole latest RFS2 leaf revision.
"%PY%" -m experiments.HEL_DG_05_TRAIN_RFS2 --queue "%QUEUE%" --queue-meta "%QUEUE_META%" --output-dir "%STORE%" --resume-revision latest --epochs "%GRAPH_EPOCHS%" --batch-documents 2 --workers 2 --legacy-cache-mib 32
if errorlevel 1 exit /b 1
exit /b 0

:DO_GENERATOR_TRAINING
echo.
if not exist "%GEN_CONFIG%" (
    echo [ERROR] Missing model config: %GEN_CONFIG%
    exit /b 1
)
if not exist "%GEN_DATA%\metadata.json" (
    echo [ERROR] Missing byte dataset: %GEN_DATA%\metadata.json
    exit /b 1
)

set "GEN_STEPS=50000"
echo This stage trains approximately 200M FP32 parameters.
echo GTX 1650 has 4 GiB VRAM; full training compatibility is not guaranteed.
set /p "GEN_STEPS=Target total training steps [50000]: "
if not defined GEN_STEPS set "GEN_STEPS=50000"

if not exist "%GEN_OUT%" mkdir "%GEN_OUT%"
if exist "%GEN_OUT%\latest.rfs2" (
    echo Existing latest.rfs2 found: resuming from that RFS2 checkpoint.
    "%PY%" -m experiments.HEL_FRACTAL_02_200M_TRAIN_RFS2 --config "%GEN_CONFIG%" --data-dir "%GEN_DATA%" --output-dir "%GEN_OUT%" --resume "%GEN_OUT%\latest.rfs2" --steps "%GEN_STEPS%"
) else (
    echo No generator checkpoint found: starting a new RFS2 training run.
    "%PY%" -m experiments.HEL_FRACTAL_02_200M_TRAIN_RFS2 --config "%GEN_CONFIG%" --data-dir "%GEN_DATA%" --output-dir "%GEN_OUT%" --steps "%GEN_STEPS%"
)
if errorlevel 1 exit /b 1
exit /b 0

:DO_GENERATION
echo.
if not exist "%GEN_OUT%\best.rfs2" (
    echo [ERROR] Missing trained best.rfs2: %GEN_OUT%\best.rfs2
    echo Train the generator first using option 3.
    exit /b 1
)
if not exist "%STORE%\*.rfs2" (
    echo [ERROR] No HEL RFS2 graph store found. Run option 1 first.
    exit /b 1
)

"%PY%" -m experiments.HEL_DG_05_GENERATE --generator-checkpoint "%GEN_OUT%\best.rfs2" --graph-dir "%STORE%" --prompt "Объясни связь между понятиями из памяти HEL." --language ru --max-new-bytes 256 --device auto
if errorlevel 1 exit /b 1
exit /b 0

:GET_IMPORT_ARCHIVE
set "IMPORT_ARCHIVE="
set "ARCHIVE_NAME_FILE=%TEMP%\hel-rfs2-import-archive-name.txt"
"%PY%" -c "import hashlib; p='hel-'+hashlib.sha256(b'hel.dynamic-growth').hexdigest()[:32]+'__rev-'+hashlib.sha256(b'dg04-import-2026-12-28').hexdigest()[:32]+'.rfs2'; open(r'%ARCHIVE_NAME_FILE%','w',encoding='utf-8').write(p)"
if errorlevel 1 exit /b 1
if not exist "%ARCHIVE_NAME_FILE%" exit /b 1
set /p "IMPORT_ARCHIVE="<"%ARCHIVE_NAME_FILE%"
del "%ARCHIVE_NAME_FILE%" >nul 2>nul
if not defined IMPORT_ARCHIVE (
    echo [ERROR] Could not determine immutable import archive name.
    exit /b 1
)
exit /b 0

:UPDATE_MIGRATOR
echo Checking DG4 checkpoint migration fix...
powershell -NoProfile -ExecutionPolicy Bypass -Command "$ErrorActionPreference='Stop'; $p='%ROOT%\hel\rfs2_columns.py'; $u='%RAW_BASE%/hel/rfs2_columns.py'; if (!(Test-Path -LiteralPath $p)) { throw 'hel/rfs2_columns.py is missing' }; $old=Get-Content -Raw -LiteralPath $p; if ($old.Contains('[DG4->RFS2]') -and $old.Contains('checkpoint extraction:')) { Write-Host 'Migration fix and progress reporting are already installed.'; exit 0 }; $tmp=$p+'.download.tmp'; try { Invoke-WebRequest -UseBasicParsing -Uri $u -OutFile $tmp; $new=Get-Content -Raw -LiteralPath $tmp; if (!$new.Contains('def _assert_logical_database_match')) { throw 'Downloaded migration file did not contain the expected fix' }; $b=$p+'.pre-checkpoint-hash-fix.bak'; if (Test-Path -LiteralPath $b) { $stamp=Get-Date -Format 'yyyyMMddTHHmmssfff'; $b=$p+'.pre-checkpoint-hash-fix.'+$stamp+'.bak' }; Copy-Item -LiteralPath $p -Destination $b; Move-Item -LiteralPath $tmp -Destination $p -Force; Write-Host ('Installed migration fix. Backup: '+$b) } finally { if (Test-Path -LiteralPath $tmp) { Remove-Item -LiteralPath $tmp -Force } }"
if errorlevel 1 exit /b 1
exit /b 0

:EXIT_OK
popd
echo Exiting.
exit /b 0
