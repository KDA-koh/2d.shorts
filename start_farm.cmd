@echo off
cd /d "%~dp0"
set "PATH=%~dp0.venv\tools\ffmpeg-9.1-essentials_build\bin;%~dp0.venv\Lib\site-packages\nvidia\cublas\bin;%~dp0.venv\Lib\site-packages\nvidia\cudnn\bin;%PATH%"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "HF_HOME=%~dp0shorts_output\hf_cache"
set "SHORTS_DATA_DIR=%~dp0shorts_output\farm"
set "HOST=127.0.0.1"
set "PORT=18765"
echo Reels Farm: http://127.0.0.1:18765
"%~dp0.venv\Scripts\python.exe" -u "%~dp0webui.py"
pause
