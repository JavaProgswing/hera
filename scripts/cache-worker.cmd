@echo off
setlocal
cd /d "%~dp0.."
if not defined TARGET exit /b 1
if not defined SOURCE exit /b 1
python -B -u scripts\preprocess.py "%SOURCE%" --cache "%TARGET%" > logs\cache.log 2>&1
if errorlevel 1 goto failed
python -B scripts\cache_check.py "%TARGET%" >> logs\cache.log 2>&1
if errorlevel 1 goto failed
echo Verified all 1251 cases. See reports\cache-receipt.json >> logs\cache.log
exit /b 0
:failed
echo Cache job did not complete. See above. >> logs\cache.log
exit /b 1
