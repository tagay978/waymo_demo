@echo off
chcp 65001 >nul
cd /d "%~dp0"
setlocal
rem keep the folder clean: no __pycache__ folders
set "PYTHONDONTWRITEBYTECODE=1"
rem ============================================================================
rem  Demo launcher. Works on a fresh Windows PC:
rem   1) uses gpu_env (live GPU inference, made by the setup .bat) if it really works,
rem   2) otherwise a private .venv in this folder (saved-results mode), rebuilt if broken
rem      (e.g. copied from another PC), with Python 3.10 installed automatically if missing.
rem  Never touches conda base / system Python packages.
rem ============================================================================
set "TEST=import numpy,cv2,PyQt5.QtWidgets,pyqtgraph,matplotlib; assert int(numpy.__version__.split('.')[0])>=2"

rem --- 1) environments that already work as they are
set "PY="
call :tryenv "%~dp0gpu_env\Scripts\python.exe"
call :tryenv "%USERPROFILE%\miniconda3\envs\data_env\python.exe"
call :tryenv "%USERPROFILE%\anaconda3\envs\data_env\python.exe"
call :tryenv "C:\ProgramData\miniconda3\envs\data_env\python.exe"
if defined PY goto run
if exist "%~dp0gpu_env\Scripts\python.exe" echo [INFO] gpu_env is broken or incomplete - run setup_live_gpu.bat again for live mode.

rem --- 2) private .venv: drop it if it was copied from another PC / is broken
set "VPY=%~dp0.venv\Scripts\python.exe"
if exist "%VPY%" (
  "%VPY%" -c "import sys" >nul 2>&1
  if errorlevel 1 (
    echo Existing .venv does not work on this PC ^(copied from elsewhere?^) - rebuilding it...
    rmdir /s /q "%~dp0.venv"
  )
)
if exist "%VPY%" goto check

call :findbase
if not defined BASEPY call :installpy
if not defined BASEPY (
  echo [ERROR] Could not find or install Python 3.10+ 64-bit.
  echo         Install it from python.org ^(check "Add python.exe to PATH"^) and run this file again.
  pause & exit /b 1
)
echo Creating virtual environment with %BASEPY% ...
"%BASEPY%" -m venv "%~dp0.venv"
if not exist "%VPY%" ( echo [ERROR] venv creation failed. & pause & exit /b 1 )

:check
set "PY=%VPY%"
"%PY%" -c "%TEST%" >nul 2>&1
if not errorlevel 1 goto run
echo Installing required packages into .venv ^(first run only, needs internet^)...
"%PY%" -m pip install --upgrade pip >nul
"%PY%" -m pip install -r requirements.txt
if errorlevel 1 ( echo [ERROR] pip install failed - check the internet connection and run again. & pause & exit /b 1 )
"%PY%" -c "%TEST%"
if errorlevel 1 ( echo [ERROR] packages installed but cannot be imported - send the message above. & pause & exit /b 1 )

:run
echo Python: %PY%
"%PY%" demo_app.py
if errorlevel 1 ( echo. & echo [ERROR] demo_app.py exited with an error. See message above. & pause )
exit /b 0


rem ---------------------------------------------------------------------------
:tryenv
if defined PY exit /b 0
if not exist "%~1" exit /b 0
"%~1" -c "%TEST%" >nul 2>&1
if not errorlevel 1 set "PY=%~1"
exit /b 0

:trybase
rem accept only a working 64-bit Python 3.10 or newer
if defined BASEPY exit /b 0
if not exist "%~1" exit /b 0
"%~1" -c "import sys,struct; assert sys.version_info>=(3,10) and struct.calcsize('P')==8" >nul 2>&1
if not errorlevel 1 set "BASEPY=%~1"
exit /b 0

:findbase
set "BASEPY="
for %%V in (310 311 312 313 314) do call :trybase "%LOCALAPPDATA%\Programs\Python\Python%%V\python.exe"
for %%V in (310 311 312 313 314) do call :trybase "C:\Program Files\Python%%V\python.exe"
for /f "delims=" %%i in ('py -3 -c "import sys;print(sys.executable)" 2^>nul') do call :trybase "%%i"
for /f "delims=" %%i in ('where python 2^>nul ^| findstr /v /i "WindowsApps"') do call :trybase "%%i"
for %%P in ("%USERPROFILE%\anaconda3\python.exe" "%USERPROFILE%\miniconda3\python.exe" "C:\ProgramData\anaconda3\python.exe" "C:\ProgramData\miniconda3\python.exe") do call :trybase "%%~P"
exit /b 0

:installpy
echo Python 3.10+ not found - downloading and installing Python 3.10 for this user ^(about 30 MB^)...
curl -L -o "%TEMP%\python-3.10.11-amd64.exe" https://www.python.org/ftp/python/3.10.11/python-3.10.11-amd64.exe
if errorlevel 1 ( echo [ERROR] download failed. & exit /b 0 )
"%TEMP%\python-3.10.11-amd64.exe" /quiet InstallAllUsers=0 Include_launcher=0 PrependPath=0 Include_test=0
call :trybase "%LOCALAPPDATA%\Programs\Python\Python310\python.exe"
exit /b 0
