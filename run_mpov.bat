@echo off
cd /d "%~dp0"
if exist "..\.gitmodules" (
    uv run --project .. --extra mpov python mpov_view.py %*
) else (
    uv run --python 3.10 --extra mpov python mpov_view.py %*
)
if errorlevel 1 pause
