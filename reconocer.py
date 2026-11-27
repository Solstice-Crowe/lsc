"""Reconocimiento en tiempo real con la cámara. Teclas: c (limpiar historial), q (salir)."""
import json, time
from collections import deque
import cv2
import numpy as np
from config import *
from utils import crear_detector, extraer_features, dibujo


def main():
    from tensorflow.keras.models import load_model
    modelo = load_model(MODEL_DIR / "lsc_lstm.keras")
    clases = json.loads((MODEL_DIR / "clases.json").read_text(encoding="utf-8"))

    cap, detector = cv2.VideoCapture(0), crear_detector()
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
        sin_deteccion = time.time() - ultimo_visto > 0.7

        if sin_deteccion:
            buf.clear(); candidata, repeticiones, bloqueada, mostrada = None, 0, False, ""
            cv2.putText(frame, "Sin deteccion suficiente de manos", (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        else:
            buf.append(feats); frames += 1
            if len(buf) == SEQ_LEN and frames % PREDECIR_CADA_N_FRAMES == 0:
                t = time.perf_counter()
                p = modelo(np.array(buf)[None], training=False).numpy()[0]
                ms = (time.perf_counter() - t) * 1000
                i = int(p.argmax()); c, conf = clases[i], float(p[i])
                if c == REPOSO or conf < UMBRAL_CONFIANZA:
                    candidata, repeticiones, mostrada = None, 0, ""
                    if c == REPOSO:
                        bloqueada = False   # permite registrar de nuevo la misma letra
                else:
                    repeticiones = repeticiones + 1 if c == candidata else 1
                    candidata = c
                    mostrada = f"{PANTALLA[c]} ({conf:.0%})"
                    if repeticiones >= PREDICCIONES_CONSECUTIVAS and not bloqueada:
                        historial = (historial + PANTALLA[c])[-30:]
                        bloqueada = True    # evita repetir una letra mantenida frente a la cámara

        cv2.putText(frame, mostrada, (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 255, 0), 5)
        cv2.putText(frame, f"Historial: {historial}", (10, 440), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(frame, f"{ms:.0f} ms", (540, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        cv2.imshow("Reconocimiento LSC", frame)
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"): break
        if k == ord("c"): historial = ""
    cap.release(); cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
