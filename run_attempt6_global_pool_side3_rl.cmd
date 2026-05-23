@echo off
setlocal

set "ROOT=%~dp0"
cd /d "%ROOT%"

set "CONFIG=python\rl\configs\attempt6_global_pool_side3_cpu_i5_12500h.json"
set "PYTHON_EXE=%ROOT%.conda\trilibgo-rl\python.exe"

if not exist "%PYTHON_EXE%" (
    set "PYTHON_EXE=python"
)

echo [TriLibGo] Attempt-6 Global-Pool Side-3 RL training
echo [TriLibGo] Config: %CONFIG%
echo [TriLibGo] Checkpoints: keep latest iteration checkpoint plus best checkpoint

if "%~1"=="" (
    echo [TriLibGo] Starting fresh run
    "%PYTHON_EXE%" -m python.rl.train --config "%CONFIG%"
) else (
    echo [TriLibGo] Resuming from: %~1
    "%PYTHON_EXE%" -m python.rl.train --config "%CONFIG%" --resume "%~1"
)

endlocal
