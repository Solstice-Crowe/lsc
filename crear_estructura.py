"""Crea la estructura de carpetas de la base de datos y el CSV de metadatos (vacío).
Es seguro ejecutarlo varias veces: no borra nada existente."""
import csv
from config import SEQ_DIR, META_CSV, CLASES, CARPETA, META_COLS, MODEL_DIR, RAW_LSC70


def main():
    for c in CLASES:
        d = SEQ_DIR / CARPETA[c]
        d.mkdir(parents=True, exist_ok=True)
        (d / ".gitkeep").touch()
    MODEL_DIR.mkdir(exist_ok=True)
    RAW_LSC70.mkdir(parents=True, exist_ok=True)
    leeme = RAW_LSC70 / "LEEME.txt"
    if not leeme.exists():
        leeme.write_text("Descomprima aquí el dataset LSC70AN (las carpetas Per01 ... Per70).\n"
                         "Da igual si queda un nivel extra, p. ej. LSC70/LSC70AN/Per01/...\n"
                         "Luego ejecute:  python importar_lsc70.py\n", encoding="utf-8")
    if not META_CSV.exists():
        with open(META_CSV, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(META_COLS)
    print(f"Estructura lista en {SEQ_DIR.parent}  ({len(CLASES)} clases)")


if __name__ == "__main__":
    main()
