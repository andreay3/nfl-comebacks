@echo off
rem Run from the folder this file is in
cd /d "%~dp0"

rem Activate the virtual environment if it exists
if exist "nflenv\Scripts\activate.bat" call "nflenv\Scripts\activate.bat"

jupyter notebook NFL_Comebacks_slim.ipynb

rem Keep the window open if something goes wrong
pause
