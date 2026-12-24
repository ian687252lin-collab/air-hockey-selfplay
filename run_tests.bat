@echo off
cd /d "%~dp0"
echo 正在檢查規則和程式，大約一分鐘。
".venv\Scripts\python.exe" -X utf8 -m pytest tests -q
echo.
echo 看到 passed 而且沒有 failed 就是正常。
pause
