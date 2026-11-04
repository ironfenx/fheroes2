@echo off
setlocal EnableExtensions
chcp 65001 >nul
set "PYTHONUTF8=1"
pushd "%~dp0"
"%CD%\.venv\Scripts\python.exe" -X utf8 training_control.py %*
set "TRAIN_CONTROL_EXIT=%ERRORLEVEL%"
popd
pause
exit /b %TRAIN_CONTROL_EXIT%
