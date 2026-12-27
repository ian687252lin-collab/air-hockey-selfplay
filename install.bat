@echo off
cd /d "%~dp0"
echo 只想玩的話不用安裝，直接雙擊「開始玩.bat」。
echo 這裡裝的是訓練和測試要用的東西，會下載大約 3 GB，裝好約佔 5 GB，請先接上網路。
pause
if exist ".venv\Scripts\python.exe" goto packages
rem 找 Python 3.11：先試 py，再試 python，最後看預設的安裝位置（有些電腦裝 Python 時沒有附 py）
set "PY="
py -3.11 --version >nul 2>nul
if not errorlevel 1 set "PY=py -3.11"
for %%P in (python.exe "%LOCALAPPDATA%\Programs\Python\Python311\python.exe" "%ProgramFiles%\Python311\python.exe") do (
  if not defined PY %%P -c "import sys; sys.exit(sys.version_info[:2] != (3, 11))" >nul 2>nul && set "PY=%%P"
)
if not defined PY goto nopython
%PY% -m venv .venv
if errorlevel 1 goto failed
:packages
".venv\Scripts\python.exe" -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
if errorlevel 1 goto failed
echo.
echo 裝好了，可以雙擊「run_tests.bat」檢查。
pause
exit /b 0
:nopython
echo 找不到 Python 3.11。請到 python.org 安裝 3.11.9（64 位元），再執行一次。
pause
exit /b 1
:failed
echo 沒有裝成功，請看上面的錯誤訊息。常見原因是網路中斷或硬碟空間不夠，可以再執行一次。
pause
exit /b 1
