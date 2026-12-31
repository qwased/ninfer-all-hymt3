@echo off
@rem Production launcher wrapper. Server/model/parameters live in start-ninfer-apex-i-compact.ps1.
setlocal
set "SCRIPT=%~dp0start-ninfer-apex-i-compact.ps1"
where pwsh >nul 2>nul
if not errorlevel 1 (
  pwsh -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%SCRIPT%" %*
) else (
  powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%SCRIPT%" %*
)
exit /b %ERRORLEVEL%
