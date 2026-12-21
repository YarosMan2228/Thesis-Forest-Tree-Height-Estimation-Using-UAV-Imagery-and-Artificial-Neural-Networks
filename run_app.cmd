@echo off
rem Launch "Two Views of a Tree" web app from this repository root.
setlocal
set "REPO_ROOT=%~dp0"
if "%REPO_ROOT:~-1%"=="\" set "REPO_ROOT=%REPO_ROOT:~0,-1%"

set "PY="
if exist "%REPO_ROOT%\.venv\Scripts\python.exe" set "PY=%REPO_ROOT%\.venv\Scripts\python.exe"
if not defined PY (
    where python >nul 2>nul && set "PY=python"
)
if not defined PY (
    echo Python not found. Create a virtual environment first:
    echo   py -3.12 -m venv .venv
    echo   .venv\Scripts\pip install -e ".[app,detect]"
    pause
    exit /b 1
)

if not exist "%REPO_ROOT%\runs\ft_own_riga_616\FINAL4_all_sites\model\best.pt" (
    echo Model checkpoints are not downloaded yet.
    echo Run once: "%PY%" download_weights.py
    echo.
)

cd /d "%REPO_ROOT%\site"
"%PY%" -m server --repo "%REPO_ROOT%" --open
pause
