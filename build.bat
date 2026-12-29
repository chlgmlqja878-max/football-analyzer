@echo off
chcp 65001 >nul
cd /d "%~dp0"
set "TOOLS=%USERPROFILE%\Desktop\AI 작업물\스킬 및 플러그인\축구분석-도구"
set "FA_MODELS=%TOOLS%\models"
"%TOOLS%\venv\Scripts\python.exe" -X utf8 build.py
set "RESULT=%ERRORLEVEL%"
if not "%1"=="auto" pause
exit /b %RESULT%
