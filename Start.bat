@echo off
setlocal
cd /d "%~dp0"
title Transparentize

rem The Python environment lives locally (not in the app folder), so that Google Drive /
rem OneDrive / Dropbox don't sync it or drop desktop.ini files into it.
set "VENV=%LOCALAPPDATA%\Transparentize\venv"

if exist "%VENV%\Scripts\pythonw.exe" goto update

rem Reuse an environment from the earlier "Freistellen" version if present
if exist "%LOCALAPPDATA%\Freistellen\venv\Scripts\pythonw.exe" (
    if not exist "%LOCALAPPDATA%\Transparentize" mkdir "%LOCALAPPDATA%\Transparentize"
    move "%LOCALAPPDATA%\Freistellen\venv" "%VENV%" >nul
    if exist "%VENV%\Scripts\pythonw.exe" goto update
)

echo First start: setting up the app (takes a few minutes, only once) ...
echo Target: %VENV%
echo.

set "PY="
for %%V in (3.13 3.12 3.11 3.10) do (
    if not defined PY (
        py -%%V -c "pass" >nul 2>nul && set "PY=py -%%V"
    )
)
if not defined PY (
    where python >nul 2>nul && set "PY=python"
)
if not defined PY (
    echo Python was not found.
    echo Please install Python 3.10 to 3.13 from https://www.python.org/downloads/
    echo and tick "Add python.exe to PATH". Then run Start.bat again.
    pause
    exit /b 1
)

%PY% -c "import sys; sys.exit(0 if (3,10) <= sys.version_info[:2] <= (3,13) else 1)"
if errorlevel 1 (
    echo The Python version found does not fit - Python 3.10 to 3.13 is required:
    %PY% --version
    pause
    exit /b 1
)

if not exist "%LOCALAPPDATA%\Transparentize" mkdir "%LOCALAPPDATA%\Transparentize"
%PY% -m venv "%VENV%"
if errorlevel 1 (
    echo Could not create the Python environment.
    pause
    exit /b 1
)

"%VENV%\Scripts\python.exe" -m pip install --upgrade pip
"%VENV%\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo Installing the packages failed.
    rmdir /s /q "%VENV%"
    pause
    exit /b 1
)
copy /y requirements.txt "%VENV%\requirements.txt" >nul
echo.
echo Setup complete.
goto run

:update
rem New version of the app needs more packages -> install them once
fc /b requirements.txt "%VENV%\requirements.txt" >nul 2>nul
if not errorlevel 1 goto run
echo Updating the app (new packages, only once) ...
"%VENV%\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo Installing the packages failed.
    pause
    exit /b 1
)
copy /y requirements.txt "%VENV%\requirements.txt" >nul

:run
start "" "%VENV%\Scripts\pythonw.exe" "%~dp0Transparentize.pyw"
endlocal
