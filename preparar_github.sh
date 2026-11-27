#!/usr/bin/env bash
# Prepara la carpeta ../lsc_github con lo mínimo para construir el ejecutable de Windows con GitHub Actions.
# Uso (desde la carpeta del proyecto):   bash preparar_github.sh
set -e
cd "$(dirname "$0")"
DEST="../lsc_github"

for f in modelo/pesos.npz modelo/clases.json reconocer_ligero.py modelo_numpy.py utils.py config.py requirements_ligero.txt; do
    [ -f "$f" ] || { echo "Falta $f"; echo "(pesos.npz se crea con: python exportar_numpy.py ; clases.json con: python entrenar.py)"; exit 1; }
done

mkdir -p "$DEST/modelo" "$DEST/.github/workflows"
cp reconocer_ligero.py modelo_numpy.py utils.py config.py requirements_ligero.txt "$DEST/"
cp modelo/pesos.npz modelo/clases.json "$DEST/modelo/"

cat > "$DEST/.github/workflows/windows.yml" <<'YAML'
name: Ejecutable Windows
on: workflow_dispatch
jobs:
  construir:
    runs-on: windows-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.11"
      - run: pip install -r requirements_ligero.txt
      - name: Construir
        run: pyinstaller --noconfirm --onedir --name LSC_Reconocer --collect-all mediapipe --add-data "modelo/pesos.npz;modelo" --add-data "modelo/clases.json;modelo" reconocer_ligero.py
      - uses: actions/upload-artifact@v4
        with:
          name: LSC_Reconocer_Windows
          path: dist/LSC_Reconocer
YAML

echo "Listo. Carpeta preparada: $(cd "$DEST" && pwd)"
(cd "$DEST" && find . -type f | sort)
echo
echo "Súbala a un repositorio PRIVADO de GitHub. Con git:"
echo "  cd $(cd "$DEST" && pwd)"
echo "  git init -b main && git add -A && git commit -m 'ejecutable'"
echo "  git remote add origin <URL_DEL_REPO> && git push -u origin main"
echo "(Si sube por la web, recuerde incluir la carpeta oculta .github)"
