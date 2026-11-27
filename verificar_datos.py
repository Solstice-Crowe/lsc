"""Resumen del avance: ejemplos por clase y por participante/sesión. Detecta archivos faltantes."""
import pandas as pd
from config import *


def main():
    if not META_CSV.exists():
        print("Ejecuta primero crear_estructura.py"); return
    df = pd.read_csv(META_CSV)
    if df.empty:
        print("La base de datos está vacía. Usa capturar_datos.py."); return
    faltan = [r for r in df["archivo"] if not (SEQ_DIR / r).exists()]
    print(f"Total de ejemplos: {len(df)} | participantes: {df.participante.nunique()} | "
          f"sesiones: {df.groupby(['participante', 'sesion']).ngroups}")
    if faltan:
        print(f"ATENCIÓN: {len(faltan)} archivos del CSV no existen en disco")
    cuenta = df.groupby("letra").size().reindex(CLASES, fill_value=0)
    print("\nEjemplos por clase:")
    for c, n in cuenta.items():
        print(f"  {PANTALLA[c]:>7}: {n:4d} {'#' * min(n, 50)}")
    print("\nPor participante y sesión:")
    print(df.groupby(["participante", "sesion"]).size().to_string())
    print("\nClases sin ejemplos:", [PANTALLA[c] for c, n in cuenta.items() if n == 0] or "ninguna")


if __name__ == "__main__":
    main()
