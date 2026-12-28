@echo off
chcp 65001 >nul
cd /d "%~dp0"
setlocal
rem keep the folder clean: no __pycache__ folders
set "PYTHONDONTWRITEBYTECODE=1"
echo ============================================================
echo  Live GPU inference setup (run once, needs internet, ~3 GB)
echo  Requires: NVIDIA GPU RTX 20/30/40 series + recent driver
echo ============================================================

rem --- NVIDIA driver check
nvidia-smi >nul 2>&1
if errorlevel 1 (
  echo [ERROR] nvidia-smi not found. Install the NVIDIA driver first.
  pause & exit /b 1
)
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader

rem --- Python 3.10 64-bit (the bundled CUDA ops are built for 3.10 only)
set "PY310="
call :try310 "%LOCALAPPDATA%\Programs\Python\Python310\python.exe"
call :try310 "C:\Program Files\Python310\python.exe"
call :try310 "C:\Python310\python.exe"
for /f "delims=" %%i in ('py -3.10 -c "import sys;print(sys.executable)" 2^>nul') do call :try310 "%%i"
if not defined PY310 (
  echo Python 3.10 not found - downloading and installing it for this user...
  curl -L -o "%TEMP%\python-3.10.11-amd64.exe" https://www.python.org/ftp/python/3.10.11/python-3.10.11-amd64.exe
  if errorlevel 1 ( echo [ERROR] download failed. & pause & exit /b 1 )
  "%TEMP%\python-3.10.11-amd64.exe" /quiet InstallAllUsers=0 Include_launcher=0 PrependPath=0 Include_test=0
  call :try310 "%LOCALAPPDATA%\Programs\Python\Python310\python.exe"
)
if not defined PY310 ( echo [ERROR] Python 3.10 install failed. & pause & exit /b 1 )
echo Python 3.10: %PY310%

rem --- private environment inside this folder (does not touch other Python installs).
rem     A gpu_env copied from another PC (or half-built) does not run here -> rebuild it.
set "GPY=%~dp0gpu_env\Scripts\python.exe"
if exist "%GPY%" (
  "%GPY%" -c "import sys; assert sys.version_info[:2]==(3,10)" >nul 2>&1
  if errorlevel 1 (
    echo Existing gpu_env does not work on this PC - rebuilding it...
    rmdir /s /q "%~dp0gpu_env"
  )
)
if not exist "%GPY%" "%PY310%" -m venv "%~dp0gpu_env"
if not exist "%GPY%" ( echo [ERROR] venv creation failed. & pause & exit /b 1 )
"%GPY%" -m pip install --upgrade pip
"%GPY%" -m pip install -r requirements_gpu.txt
if errorlevel 1 ( echo [ERROR] package install failed - check the internet connection and run again. & pause & exit /b 1 )

rem --- self test: CUDA + bundled model on demo frames
"%GPY%" tools\live_selftest.py
if errorlevel 1 ( echo [ERROR] self test failed - send the message above. & pause & exit /b 1 )
echo.
echo Done. Start the demo with run_demo.bat and choose live inference mode.
pause
exit /b 0


:try310
if defined PY310 exit /b 0
if not exist "%~1" exit /b 0
"%~1" -c "import sys,struct; assert sys.version_info[:2]==(3,10) and struct.calcsize('P')==8" >nul 2>&1
if not errorlevel 1 set "PY310=%~1"
exit /b 0
