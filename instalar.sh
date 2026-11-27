#!/usr/bin/env bash
# Crea el entorno virtual con Python 3.11 e instala todo. Uso:  bash instalar.sh
set -e
cd "$(dirname "$0")"

if command -v python3.11 >/dev/null 2>&1; then
    echo ">> Usando $(python3.11 --version)"
    python3.11 -m venv venv
    SEMBRAR=""
elif command -v uv >/dev/null 2>&1; then
    echo ">> python3.11 no está instalado; uv lo descargará"
    uv venv --seed --python 3.11 venv
else
    cat <<'MSG'
No encontré Python 3.11. Opciones (elija una y vuelva a ejecutar bash instalar.sh):

  A) Con uv (sirve en cualquier distribución, no necesita sudo):
       pip install --user uv      (o: curl -LsSf https://astral.sh/uv/install.sh | sh)

  B) Ubuntu / Debian:
       sudo add-apt-repository ppa:deadsnakes/ppa
       sudo apt update && sudo apt install python3.11 python3.11-venv

  C) Fedora:   sudo dnf install python3.11
     Arch:     use pyenv o la opción A.
MSG
    exit 1
fi

source venv/bin/activate
python --version
pip install --upgrade pip
pip install -r requirements.txt
python crear_estructura.py
echo
echo "Listo. En cada terminal nueva ejecute:  source venv/bin/activate"
