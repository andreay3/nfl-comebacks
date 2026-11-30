@echo off
rem One-time setup: link this folder to github.com/andreay3/nfl-comebacks
cd /d "%~dp0"

where git >nul 2>nul
if errorlevel 1 (
    echo Git is not installed. Install it from https://git-scm.com/download/win
    echo then double-click this file again.
    pause
    exit /b 1
)

if exist ".git" (
    echo This folder is already a git repository. Nothing to do.
    pause
    exit /b 0
)

git init -b main
git remote add origin https://github.com/andreay3/nfl-comebacks.git
git fetch origin
rem Point at the GitHub version without touching your local files
git reset origin/main
git branch --set-upstream-to=origin/main main
rem Pull down the README and .gitignore that only exist on GitHub
git checkout -- README.md .gitignore

echo.
echo Done. Current status:
git status
pause
