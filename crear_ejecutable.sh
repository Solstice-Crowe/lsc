#!/usr/bin/env bash
# Construye el ejecutable para ESTE sistema (Linux/Mac). Requiere modelo/pesos.npz y modelo/clases.json.
set -e
cd "$(dirname "$0")"
[ -f modelo/pesos.npz ] || { echo "Falta modelo/pesos.npz (ejecute python exportar_numpy.py en el equipo donde entrenó)"; exit 1; }
[ -f modelo/clases.json ] || { echo "Falta modelo/clases.json"; exit 1; }
pip install -r requirements_ligero.txt
pyinstaller --noconfirm --onedir --name LSC_Reconocer --collect-all mediapipe \
  --add-data "modelo/pesos.npz:modelo" --add-data "modelo/clases.json:modelo" reconocer_ligero.py
echo
echo "Listo. Comprima y comparta la carpeta dist/LSC_Reconocer ; se ejecuta con dist/LSC_Reconocer/LSC_Reconocer"
