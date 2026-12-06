@echo off
rem Chay app mo phong PSO/WOA tren Windows: nhap dup file nay hoac go run_app.bat
rem Lan dau: tu tao moi truong ao .venv va cai thu vien trong requirements.txt.
rem Tham so them (neu co) duoc chuyen cho streamlit, vd: run_app.bat --server.port 8600
setlocal
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
rem In duoc tieng Viet / ky tu Unicode ra console
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"

if not exist "%PY%" (
    echo [1/2] Tao moi truong ao .venv ...
    python -m venv .venv || goto :error
)

"%PY%" -c "import streamlit, scipy, pandas, matplotlib" >nul 2>&1
if errorlevel 1 (
    echo [2/2] Cai thu vien tu requirements.txt ...
    "%PY%" -m pip install -r requirements.txt || goto :error
)

echo Dang khoi dong app, dia chi se hien ben duoi (Ctrl+C de dung)
"%PY%" -m streamlit run app.py %*
exit /b %errorlevel%

:error
echo.
echo Loi: khong tao duoc moi truong hoac cai thu vien. Can Python 3.10+ trong PATH.
pause
exit /b 1
