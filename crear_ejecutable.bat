@echo off
REM Construye el ejecutable para Windows. Requiere Python 3.11, modelo\pesos.npz y modelo\clases.json.
cd /d "%~dp0"
if not exist modelo\pesos.npz (echo Falta modelo\pesos.npz & exit /b 1)
if not exist modelo\clases.json (echo Falta modelo\clases.json & exit /b 1)
py -3.11 -m venv venv_ligero
call venv_ligero\Scripts\activate
pip install -r requirements_ligero.txt
pyinstaller --noconfirm --onedir --name LSC_Reconocer --collect-all mediapipe --add-data "modelo\pesos.npz;modelo" --add-data "modelo\clases.json;modelo" reconocer_ligero.py
echo.
echo Listo. Comprima y comparta la carpeta dist\LSC_Reconocer ; se ejecuta con LSC_Reconocer.exe
