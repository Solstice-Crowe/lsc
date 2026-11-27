"""Convierte videos (p. ej. de celular) en secuencias de la base de datos. Pensado para la clase REPOSO,
grabada por personas remotas que no pueden ejecutar el código.

Preparación: copie los videos a data/VIDEOS/ nombrándolos con el ID de la persona: P03.mp4, P04.mov, ...
(si una persona manda varios: P03_a.mp4, P03_b.mp4; el ID es lo que va antes del primer guion bajo).
Uso:
  python importar_videos.py --simulacro        # solo lista videos y cuenta ventanas válidas
  python importar_videos.py                    # importa (clase REPOSO por defecto)

Cada video se muestrea a ~30 fps, se corta en ventanas de 30 fotogramas y se guardan como máximo --max
ventanas repartidas por todo el video (con mano detectada en al menos 70% de los fotogramas).
Los videos no se modifican ni se borran; bórrelos usted después si prometió no conservarlos.
"""
import argparse, csv
from datetime import datetime
from pathlib import Path
import numpy as np
from config import *

RAW_VIDEOS = DATA_DIR / "VIDEOS"
EXT_V = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v", ".3gp"}
MAX_SIN_MANO = 0.30


def ventanas(feats, hay, paso, maximo):
    """-> lista de matrices (SEQ_LEN, N_FEATURES) válidas, repartidas de forma pareja (máx. `maximo`)."""
    validas = []
    for ini in range(0, len(feats) - SEQ_LEN + 1, paso):
        sin = int((~hay[ini:ini + SEQ_LEN]).sum())
        if sin / SEQ_LEN <= MAX_SIN_MANO:
            validas.append((ini, sin))
    if len(validas) > maximo:
        sel = np.linspace(0, len(validas) - 1, maximo).round().astype(int)
        validas = [validas[i] for i in sorted(set(sel))]
    return [(feats[i:i + SEQ_LEN].copy(), sin) for i, sin in validas]


def extraer_video(ruta, espejo_modo):
    import cv2
    from utils import crear_detector, extraer_features
    cap = cv2.VideoCapture(str(ruta))
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if 1 <= (fps or 0) <= 240 else 30.0

    espejo = espejo_modo == "si"
    if espejo_modo == "auto":   # la mayoría de la gente usa mano derecha: si MediaPipe dice "Left", la imagen está sin espejo
        det0, izq, der, n = crear_detector(estatico=True), 0, 0, 0
        while n < 90:
            ok, fr = cap.read()
            if not ok: break
            n += 1
            r = det0.process(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
            for h in (r.multi_handedness or []):
                if h.classification[0].label == "Left": izq += 1
                else: der += 1
        espejo = izq > der
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    det = crear_detector()
    feats, hay, i, siguiente = [], [], 0, 0.0
    paso_fr = fps / 30.0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if i + 1e-6 >= siguiente:
            if espejo: fr = cv2.flip(fr, 1)
            v, h = extraer_features(det.process(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)))
            feats.append(v); hay.append(h)
            siguiente += paso_fr
        i += 1
    cap.release()
    return np.array(feats, np.float32).reshape(-1, N_FEATURES), np.array(hay, bool), fps, espejo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--carpeta", default=str(RAW_VIDEOS))
    ap.add_argument("--clase", default=REPOSO, choices=CLASES)
    ap.add_argument("--sesion", type=int, default=1)
    ap.add_argument("--max", type=int, default=15, help="ventanas máximas por video")
    ap.add_argument("--paso", type=int, default=15, help="avance entre ventanas (fotogramas)")
    ap.add_argument("--espejo", choices=["auto", "si", "no"], default="auto")
    ap.add_argument("--condiciones", default="video de celular")
    ap.add_argument("--simulacro", action="store_true")
    a = ap.parse_args()

    carpeta = Path(a.carpeta); carpeta.mkdir(parents=True, exist_ok=True)
    videos = sorted(p for p in carpeta.rglob("*") if p.suffix.lower() in EXT_V)
    if not videos:
        raise SystemExit(f"No hay videos en {carpeta}. Copie ahí los videos (P03.mp4, P04.mov, ...).")
    if not a.simulacro:
        import crear_estructura; crear_estructura.main()
    existentes = set()
    if META_CSV.exists():
        with open(META_CSV, encoding="utf-8") as f:
            existentes = {r["archivo"] for r in csv.DictReader(f)}

    filas, total = [], 0
    for v in videos:
        pid = v.stem.split("_")[0].upper()
        feats, hay, fps, espejo = extraer_video(v, a.espejo)
        ws = ventanas(feats, hay, a.paso, a.max)
        print(f"{v.name}: {len(feats)} fotogramas a 30 fps (original {fps:.0f}), espejo={'sí' if espejo else 'no'}, "
              f"con mano {hay.mean():.0%} → {len(ws)} ventanas válidas")
        if a.simulacro:
            continue
        for k, (seq, sin) in enumerate(ws, 1):
            rel = f"{CARPETA[a.clase]}/{v.stem}_{k:04d}.npy"
            if rel in existentes or (SEQ_DIR / rel).exists():
                continue
            np.save(SEQ_DIR / rel, seq)
            filas.append([rel, a.clase, pid, a.sesion, "video", datetime.now().isoformat(timespec="seconds"), sin, a.condiciones])
            total += 1
    if not a.simulacro:
        with open(META_CSV, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows(filas)
        print(f"Listo: {total} secuencias nuevas de clase {a.clase}. Ejecute python verificar_datos.py")


if __name__ == "__main__":
    main()
