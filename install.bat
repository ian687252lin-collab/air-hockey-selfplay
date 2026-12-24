@echo off
cd /d "%~dp0"
echo 第一次使用（或換電腦）才需要執行，會下載大約 3 GB，請先接上網路。
pause
if not exist .venv py -3.11 -m venv .venv
".venv\Scripts\python.exe" -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
echo.
echo 裝好了，可以雙擊「開始玩.bat」。
pause
