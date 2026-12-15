@echo off
setlocal
cd /d "%~dp0"
if not exist logs mkdir logs
if not exist results\data_audit.csv (
    echo Run scripts\audit_data.py first in this project.
    pause
    exit /b 1
)
if not exist data\split.json (
    echo Restore the frozen split from your local Git repository.
    pause
    exit /b 1
)
set "SOURCE=D:\Datasets\BraTS2021\BraTS2021_Training_Data.tar"
set "TARGET=D:\Datasets\BraTS2021\HERA-cache"
if not exist "%SOURCE%" (
    echo Check the path of the training archive.
    pause
    exit /b 1
)
if exist "%TARGET%\" (
    echo Checking existing cache. No files will be overwritten.
    python scripts\cache_check.py "%TARGET%"
    if errorlevel 1 goto incomplete
    goto success
)
echo Starting background cache on D:. Progress is in logs\cache.log
start "BraTS cache" /min "%ComSpec%" /d /c call scripts\cache-worker.cmd
exit /b 0
:incomplete
echo The cache folder exists but is incomplete. Check logs\cache.log for a running job or a failure.
pause
exit /b 1
:success
echo Verified all 1,251 pairs. See reports\cache-receipt.json
pause
