@echo off
setlocal
if not "%~2"=="" goto usage
set "orion_job=report_plots.py"
if "%~1"=="" goto launch
if /i not "%~1"=="full" goto usage
set "orion_job=ksp_graphics.py"

:launch
set "orion_python=%USERPROFILE%\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
if not exist "%orion_python%" set "orion_python=python"
"%orion_python%" -B "%~dp0%orion_job%"
exit /b %errorlevel%

:usage
echo Usage: run.cmd [full]
exit /b 2
