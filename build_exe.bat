@echo off
REM Builds two variants:
REM   dist\DataGraph\DataGraph.exe  - folder version, fast start (daily use)
REM   dist\DataGraph.exe            - single file, slower start (easy to pass on)
REM Uses the conda env "datagraph" if present.
setlocal
set PY=python
if exist "%LOCALAPPDATA%\miniconda3\envs\datagraph\python.exe" set PY="%LOCALAPPDATA%\miniconda3\envs\datagraph\python.exe"
set OPTS=--noconfirm --clean --windowed --name DataGraph --specpath build ^
  --exclude-module matplotlib --exclude-module tkinter --exclude-module pytest ^
  --exclude-module PySide6.QtWebEngineCore --exclude-module PySide6.QtWebEngineWidgets ^
  --exclude-module PySide6.Qt3DCore --exclude-module PySide6.QtQuick --exclude-module PySide6.QtQml ^
  --exclude-module PySide6.QtMultimedia --exclude-module PySide6.QtCharts

echo === Folder version ===
%PY% -m PyInstaller %OPTS% --onedir --workpath build\onedir "%~dp0main.py" || goto :error
echo === Single file version ===
%PY% -m PyInstaller %OPTS% --onefile --workpath build\onefile "%~dp0main.py" || goto :error

echo.
echo Done:
echo   dist\DataGraph\DataGraph.exe  (fast start - keep the whole folder together)
echo   dist\DataGraph.exe            (single file)
endlocal
exit /b 0

:error
echo Build failed.
endlocal
exit /b 1
