@echo off
setlocal EnableExtensions
chcp 65001 >nul
set "PYTHONUTF8=1"
pushd "%~dp0"
set "MELEE_ROOT=%CD%\..\.."
set "MELEE_PYTHON=%CD%\.venv\Scripts\python.exe"
if not exist "%MELEE_PYTHON%" (
    echo Python virtual environment is missing.
    popd
    pause
    exit /b 1
)
echo Building the Release game...
"C:\Program Files\Microsoft Visual Studio\2022\Community\MSBuild\Current\Bin\MSBuild.exe" "%MELEE_ROOT%\build\fheroes2.sln" /t:fheroes2 /p:Configuration=Release /m /v:minimal /nologo
if errorlevel 1 (
    popd
    pause
    exit /b 1
)
echo Training peasants and swordsmen, with independent validation at every stage.
echo Models and logs are saved in a new runs directory. Existing models are preserved.
"%MELEE_PYTHON%" -X utf8 -u train_curriculum.py %*
set "MELEE_EXIT=%ERRORLEVEL%"
popd
echo Training exited with code %MELEE_EXIT%.
pause
exit /b %MELEE_EXIT%
