@echo off
setlocal
cd /d "%~dp0"
echo === HEL Fractal Text RSD starter ===
py -c "import torch; print('PyTorch:', torch.__version__); print('CUDA:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
if errorlevel 1 goto failed
py -m pip install -r requirements.txt
if errorlevel 1 goto failed
echo.
echo Continue from step 20000 to step 40000.
py -m experiments.HEL_FRACTAL_01_TRAIN --config config.json --data-dir dataset --resume checkpoints\latest.rfs2 --steps 40000 --output-dir continued_run\checkpoints
if errorlevel 1 goto failed
echo.
echo Training completed. New checkpoints: continued_run\checkpoints
pause
exit /b 0
:failed
echo.
echo HEL training command failed. Read the Python error above.
pause
exit /b 1
