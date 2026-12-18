@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    python -m venv .venv
    if errorlevel 1 goto fail
)
".venv\Scripts\python.exe" -c "import streamlit,streamlit_webrtc,onnxruntime,cv2,av,pandas,PIL" >nul 2>&1
if errorlevel 1 (
    echo Installing RoomSense. Internet is needed for the first installation.
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 goto fail
)
".venv\Scripts\python.exe" -m streamlit run app.py --server.address=127.0.0.1 --server.port=8526 --browser.gatherUsageStats=false
if errorlevel 1 goto fail
exit /b 0
:fail
echo Check Python, requirements.txt and port 8526. See README.md.
pause
exit /b 1
