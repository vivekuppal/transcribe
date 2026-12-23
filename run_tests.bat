@echo off
REM Runs all tests. The options of unittest work too, such as: run_tests.bat -k settings
setlocal
cd /d "%~dp0"
set "PYTHONPATH=src"
python -m unittest discover -s tests -t . %*
