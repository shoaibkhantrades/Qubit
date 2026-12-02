@echo off
cd /d "%~dp0"
set "PATH=%USERPROFILE%\.local\bin;%USERPROFILE%\.cargo\bin;%PATH%"
where uv >nul 2>nul || (echo uv not found. Run install.ps1 first. & pause & exit /b 1)
uv run python -m qubit start %*
if errorlevel 1 pause
