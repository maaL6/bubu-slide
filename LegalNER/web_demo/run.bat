@echo off
rem Windows: bam dup vao tep nay
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  py -3 -c "import sys; sys.exit(sys.version_info < (3, 11))" || (echo Can Python 3.11 tro len. & pause & exit /b 1)
  py -3 -m venv .venv || (pause & exit /b 1)
)
.venv\Scripts\python -c "import torch, gliner, transformers, pypdf, google.protobuf" 2>nul || .venv\Scripts\python -m pip install -r requirements.txt || (pause & exit /b 1)
.venv\Scripts\python -X utf8 app.py %*
pause
