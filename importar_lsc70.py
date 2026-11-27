"""Importa letras de LSC70 (Muñoz Galindez et al., 2025) a la base de datos del proyecto.

LSC70 (Mendeley Data, DOI 10.17632/9ssyn8tff5.2): imágenes JPG, transiciones de 6 fotogramas,
organizadas por subconjunto / voluntario / seña / fotograma, con nombre tipo
"Per + Número + Etiqueta + Número de fotograma.jpg". Use la parte LSC70AN (640x480, cuerpo completo).

Uso (descomprima LSC70AN dentro de data/LSC70/ ; estructura PerXX/<seña>/imágenes):
  python importar_lsc70.py --simulacro     # solo revisa cómo se interpreta la estructura
  python importar_lsc70.py                 # importa   (otra ubicación: --ruta /ruta/LSC70AN)

Cada transición (6 fotogramas) se convierte en una secuencia (30, 130) por interpolación lineal.
Solo se importan las 27 letras; números y palabras se ignoran. El script es idempotente.
"""
import argparse, csv, re
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import numpy as np
from config import *
from utils import remuestrear

EXT = {".jpg", ".jpeg", ".png"}
ALIAS = {"Ñ": "Ñ", "ñ": "Ñ", "NN": "Ñ", "NY": "Ñ", "ENIE": "Ñ", "EÑE": "Ñ", "N~": "Ñ", "N_TILDE": "Ñ"}
RE_NOMBRE = re.compile(r"^per\s*(\d+)\s*(.+?)\s*(\d+)$", re.IGNORECASE)
MAX_SIN_MANO = 0.30


def a_clase(txt):
    t = txt.strip()
    t = ALIAS.get(t, ALIAS.get(t.upper(), t.upper()))
    return t if t in LETRAS else None


def interpretar(path):
    """-> (voluntario:int, clase:str|None, fotograma:int) o None si no se entiende el nombre.
    Estructura esperada: .../PerXX/<seña>/<imagen>.jpg  (la seña se toma de la carpeta; si no sirve,
    del nombre del archivo tipo 'Per01A3'). El número de fotograma es el número final del nombre."""
    vol = None
    for p in reversed(path.parts[:-1]):
        m = re.fullmatch(r"per\s*[_-]?\s*(\d+)", p, re.IGNORECASE)
        if m:
            vol = int(m.group(1)); break
    m = RE_NOMBRE.match(path.stem)
    clase = a_clase(path.parent.name)
    if clase is None and m:
        clase = a_clase(re.sub(r"[^A-Za-zÑñ]", "", m.group(2)))
    if vol is None and m:
        vol = int(m.group(1))
    num = re.search(r"(\d+)$", path.stem)
    if vol is None or num is None:
        return None
    return vol, clase, int(num.group(1))


def agrupar(ruta, frames):
    grupos, ignoradas, ilegibles = defaultdict(list), 0, []
    for p in sorted(Path(ruta).rglob("*")):
        if p.suffix.lower() not in EXT:
            continue
        r = interpretar(p)
        if r is None:
            ilegibles.append(p); continue
        vol, clase, fr = r
        if clase is None:
            ignoradas += 1; continue
        grupos[(vol, clase, p.parent)].append((fr, p))
    transiciones = []
    for (vol, clase, _), lst in grupos.items():
        lst.sort(key=lambda t: (t[0], t[1].name))
        trozos = [lst[i:i + frames] for i in range(0, len(lst), frames)]
        if len(trozos) > 1 and len(trozos[-1]) < max(1, frames // 2):
            trozos.pop()
        for k, t in enumerate(trozos):
            transiciones.append((vol, clase, k, [p for _, p in t]))
    return transiciones, ignoradas, ilegibles


def procesar_imagen(detector, path, espejo):
    import cv2
    from utils import extraer_features
    img = cv2.imread(str(path))
    if img is None:
        return np.zeros(N_FEATURES, np.float32), False, None
    if espejo:
        img = cv2.flip(img, 1)
    res = detector.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    v, hay = extraer_features(res)
    return v, hay, res


def decidir_espejo(modo, transiciones, n=60):
    if modo != "auto":
        return modo == "si"
    import cv2, random
    from utils import crear_detector
    det = crear_detector(estatico=True)
    rutas = [p for t in transiciones for p in t[3][:1]]
    random.Random(SEMILLA).shuffle(rutas)
    izq = der = 0
    for p in rutas[:n]:
        img = cv2.imread(str(p))
        if img is None: continue
        r = det.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        for h in (r.multi_handedness or []):
            if h.classification[0].label == "Left": izq += 1
            else: der += 1
    flip = izq > der
    print(f"Lateralidad (muestra): Left={izq} Right={der} -> espejo={'sí' if flip else 'no'} "
          "(la mayoría de voluntarios usa mano dominante derecha; fuerce con --espejo si/no)")
    return flip


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ruta", default=str(RAW_LSC70), help="carpeta con LSC70AN (por defecto data/LSC70)")
    ap.add_argument("--frames", type=int, default=6, help="fotogramas por transición en LSC70")
    ap.add_argument("--espejo", choices=["auto", "si", "no"], default="auto")
    ap.add_argument("--simulacro", action="store_true")
    a = ap.parse_args()

    if not Path(a.ruta).exists() or not any(Path(a.ruta).rglob("*.jp*g")):
        raise SystemExit(f"No encontré imágenes en {a.ruta}.\nDescomprima LSC70AN (carpetas Per01...Per70) dentro de data/LSC70/ y vuelva a ejecutar.")
    trans, ign, ileg = agrupar(a.ruta, a.frames)
    por_clase = defaultdict(int)
    for _, c, _, _ in trans: por_clase[c] += 1
    vols = {t[0] for t in trans}
    print(f"Transiciones de letras: {len(trans)} | voluntarios: {len(vols)} | "
          f"imágenes de números/palabras ignoradas: {ign} | nombres ilegibles: {len(ileg)}")
    print("Por letra:", {PANTALLA[c]: por_clase.get(c, 0) for c in LETRAS})
    if ileg: print("Ejemplos ilegibles:", [str(p) for p in ileg[:3]])
    faltan = [PANTALLA[c] for c in LETRAS if por_clase.get(c, 0) == 0]
    if faltan: print("Letras sin ejemplos (revise nombres/alias):", faltan)
    if a.simulacro or not trans:
        return

    import crear_estructura; crear_estructura.main()
    from utils import crear_detector
    existentes = set()
    if META_CSV.exists():
        with open(META_CSV, encoding="utf-8") as f:
            existentes = {r["archivo"] for r in csv.DictReader(f)}
    espejo = decidir_espejo(a.espejo, trans)
    det = crear_detector(estatico=True)
    fuente = Path(a.ruta).name
    cond = "LSC70: celular, fondo claro, iluminación y vestimenta no controladas"
    filas, nuevas, descartadas = [], 0, 0
    for i, (vol, clase, k, rutas) in enumerate(trans, 1):
        nombre = f"LSC70_P{vol:03d}_s1_{k + 1:04d}.npy"
        rel = f"{CARPETA[clase]}/{nombre}"
        if rel in existentes or (SEQ_DIR / rel).exists():
            continue
        feats, validas = zip(*[procesar_imagen(det, p, espejo)[:2] for p in rutas])
        sin = validas.count(False)
        if sin / len(rutas) > MAX_SIN_MANO or sin == len(rutas):
            descartadas += 1; continue
        seq = remuestrear([f for f, v in zip(feats, validas) if v], SEQ_LEN)
        np.save(SEQ_DIR / rel, seq)
        filas.append([rel, clase, f"LSC70_P{vol:03d}", 1, fuente,
                      datetime.now().isoformat(timespec="seconds"), sin, cond])
        nuevas += 1
        if i % 200 == 0: print(f"  {i}/{len(trans)} procesadas")
    with open(META_CSV, "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(filas)
    print(f"Listo: {nuevas} secuencias nuevas, {descartadas} descartadas por mano no detectada.")


if __name__ == "__main__":
    main()
