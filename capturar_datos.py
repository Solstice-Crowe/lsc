"""Captura de ejemplos etiquetados con la cámara.

Uso:  python capturar_datos.py --participante P01 --sesion 1 --condiciones "luz natural, fondo blanco"

Teclas:  . (siguiente clase)   , (clase anterior)   ESPACIO (grabar)   q (salir)
Cada grabación = 3 s de cuenta regresiva + SEQ_LEN fotogramas -> un archivo .npy (SEQ_LEN, N_FEATURES).
"""
import argparse, csv, time
from datetime import datetime
import cv2
import numpy as np
from config import *
from utils import crear_detector, extraer_features, dibujo

MAX_SIN_MANO = 0.30  # se descarta la grabación si >30% de los fotogramas no tienen mano


def siguiente_indice(carpeta, prefijo):
    return len(list(carpeta.glob(f"{prefijo}_*.npy"))) + 1


def contar(clase):
    return len(list((SEQ_DIR / CARPETA[clase]).glob("*.npy")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--participante", required=True, help="Identificador anónimo, ej. P01")
    ap.add_argument("--sesion", type=int, default=1)
    ap.add_argument("--condiciones", default="")
    ap.add_argument("--camara", type=int, default=0)
    a = ap.parse_args()

    if not META_CSV.exists():
        import crear_estructura; crear_estructura.main()

    cap = cv2.VideoCapture(a.camara)
    detector = crear_detector()
    mp_draw, CONEXIONES = dibujo()
    idx, estado, t0, buffer, sin_mano, aviso = 0, "espera", 0, [], 0, ""

    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        res = detector.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        feats, hay = extraer_features(res)
        if res.multi_hand_landmarks:
            for h in res.multi_hand_landmarks:
                mp_draw.draw_landmarks(frame, h, CONEXIONES)

        clase = CLASES[idx]
        if estado == "cuenta":
            resto = 3 - (time.time() - t0)
            if resto <= 0:
                estado, buffer, sin_mano = "grabando", [], 0
            else:
                cv2.putText(frame, str(int(resto) + 1), (280, 260), cv2.FONT_HERSHEY_SIMPLEX, 6, (0, 200, 255), 8)
        elif estado == "grabando":
            buffer.append(feats)
            sin_mano += 0 if hay else 1
            cv2.circle(frame, (30, 100), 12, (0, 0, 255), -1)
            if len(buffer) == SEQ_LEN:
                estado = "espera"
                if sin_mano / SEQ_LEN > MAX_SIN_MANO:
                    aviso = f"Descartada: mano no detectada en {sin_mano}/{SEQ_LEN} fotogramas"
                else:
                    carpeta = SEQ_DIR / CARPETA[clase]
                    prefijo = f"{a.participante}_s{a.sesion}"
                    nombre = f"{prefijo}_{siguiente_indice(carpeta, prefijo):04d}.npy"
                    np.save(carpeta / nombre, np.array(buffer, dtype=np.float32))
                    with open(META_CSV, "a", newline="", encoding="utf-8") as f:
                        csv.writer(f).writerow([f"{CARPETA[clase]}/{nombre}", clase, a.participante, a.sesion, FUENTE_PROPIA,
                                                datetime.now().isoformat(timespec="seconds"), sin_mano, a.condiciones])
                    aviso = f"Guardada: {nombre}"

        cv2.putText(frame, f"Clase: {PANTALLA[clase]}  (total: {contar(clase)})", (10, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(frame, aviso, (10, 460), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.imshow("Captura LSC", frame)

        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        elif k == ord(".") and estado == "espera":
            idx = (idx + 1) % len(CLASES); aviso = ""
        elif k == ord(",") and estado == "espera":
            idx = (idx - 1) % len(CLASES); aviso = ""
        elif k == 32 and estado == "espera":
            estado, t0, aviso = "cuenta", time.time(), ""

    cap.release(); cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
