"""Reconocimiento en vivo sin TensorFlow (para el ejecutable). Teclas: c (limpiar historial), q (salir)."""
import json, sys, time
from collections import deque
from pathlib import Path
import cv2
import numpy as np
from config import SEQ_LEN, REPOSO, PANTALLA, UMBRAL_CONFIANZA, PREDICCIONES_CONSECUTIVAS, PREDECIR_CADA_N_FRAMES
from utils import crear_detector, extraer_features, dibujo
from modelo_numpy import cargar_pesos, predecir

BASE = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))   # _MEIPASS = carpeta del ejecutable
MODELO = BASE / "modelo"


def salir_con_mensaje(msg):
    print(msg)
    try: input("Presione Enter para cerrar...")
    except EOFError: pass
    sys.exit(1)


def main():
    if not (MODELO / "pesos.npz").exists():
        salir_con_mensaje("No encuentro modelo/pesos.npz. Ejecute exportar_numpy.py y reconstruya el ejecutable.")
    capas = cargar_pesos(MODELO / "pesos.npz")
    clases = json.loads((MODELO / "clases.json").read_text(encoding="utf-8"))

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        salir_con_mensaje("No pude abrir la cámara. Cierre otras aplicaciones que la usen y revise los permisos de cámara.")
    detector = crear_detector()
    mp_draw, CONEXIONES = dibujo()
    buf = deque(maxlen=SEQ_LEN)
    frames, ultimo_visto = 0, time.time()
    candidata, repeticiones, bloqueada = None, 0, False
    mostrada, historial, ms = "", "", 0.0

    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        res = detector.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        feats, hay = extraer_features(res)
        if hay:
            ultimo_visto = time.time()
            for h in res.multi_hand_landmarks:
                mp_draw.draw_landmarks(frame, h, CONEXIONES)
        if time.time() - ultimo_visto > 0.7:
            buf.clear(); candidata, repeticiones, bloqueada, mostrada = None, 0, False, ""
            cv2.putText(frame, "Sin deteccion suficiente de manos", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        else:
            buf.append(feats); frames += 1
            if len(buf) == SEQ_LEN and frames % PREDECIR_CADA_N_FRAMES == 0:
                t = time.perf_counter()
                p = predecir(capas, np.array(buf))
                ms = (time.perf_counter() - t) * 1000
                i = int(p.argmax()); c, conf = clases[i], float(p[i])
                if c == REPOSO or conf < UMBRAL_CONFIANZA:
                    candidata, repeticiones, mostrada = None, 0, ""
                    if c == REPOSO:
                        bloqueada = False
                else:
                    repeticiones = repeticiones + 1 if c == candidata else 1
                    candidata = c
                    mostrada = f"{PANTALLA[c]} ({conf:.0%})"
                    if repeticiones >= PREDICCIONES_CONSECUTIVAS and not bloqueada:
                        historial = (historial + PANTALLA[c])[-30:]
                        bloqueada = True
        cv2.putText(frame, mostrada, (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 255, 0), 5)
        cv2.putText(frame, f"Historial: {historial}", (10, 440), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(frame, f"{ms:.0f} ms", (540, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        cv2.imshow("Reconocimiento LSC (q para salir)", frame)
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"): break
        if k == ord("c"): historial = ""
    cap.release(); cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
