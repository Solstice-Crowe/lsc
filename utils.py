"""Funciones compartidas: detector MediaPipe y extracción de características."""
import numpy as np
from config import N_FEATURES


def crear_detector(estatico=False):
    """estatico=True para imágenes sueltas (p. ej. LSC70); False para video de cámara."""
    import mediapipe as mp
    return mp.solutions.hands.Hands(
        static_image_mode=estatico,
        max_num_hands=2,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.5,
    )


def dibujo():
    import mediapipe as mp
    return mp.solutions.drawing_utils, mp.solutions.hands.HAND_CONNECTIONS


def extraer_features(results):
    """Convierte el resultado de MediaPipe en un vector de N_FEATURES (130).

    Por mano (65 valores):
      - 21 puntos (x, y, z) relativos a la muñeca y escalados por el tamaño de la mano (63)
      - posición absoluta (x, y) de la muñeca (2): necesaria para el movimiento de J, Z, Ñ...
    Control de lateralidad: toda mano etiquetada "Left" se refleja horizontalmente (x -> 1-x)
    para que quede en el mismo marco que una mano derecha. Con una sola mano, siempre va a la
    ranura 0; con dos manos, ranura 0 = derecha y ranura 1 = izquierda (reflejada).
    Si no hay mano, el vector queda en ceros. Devuelve (vector, hay_mano).
    """
    vec = np.zeros(N_FEATURES, dtype=np.float32)
    if not results.multi_hand_landmarks:
        return vec, False
    manos = []
    for lm, h in zip(results.multi_hand_landmarks, results.multi_handedness):
        etiqueta = h.classification[0].label
        pts = np.array([[p.x, p.y, p.z] for p in lm.landmark], dtype=np.float32)
        if etiqueta == "Left":
            pts[:, 0] = 1.0 - pts[:, 0]
        manos.append((etiqueta, pts))
    manos.sort(key=lambda m: m[0] != "Right")  # Right primero (orden estable)
    for slot, (_, pts) in enumerate(manos[:2]):
        muneca = pts[0].copy()
        rel = pts - muneca
        escala = np.linalg.norm(rel[:, :2], axis=1).max()
        rel /= escala if escala > 1e-6 else 1.0
        base = slot * 65
        vec[base:base + 63] = rel.flatten()
        vec[base + 63:base + 65] = muneca[:2]
    return vec, True


def remuestrear(seq, n=30):
    """(m, F) -> (n, F) por interpolación lineal en el tiempo. m=1 repite el fotograma."""
    seq = np.asarray(seq, dtype=np.float32)
    m = len(seq)
    if m == 1:
        return np.repeat(seq, n, axis=0)
    t_old, t_new = np.linspace(0, 1, m), np.linspace(0, 1, n)
    return np.stack([np.interp(t_new, t_old, seq[:, j]) for j in range(seq.shape[1])], axis=1).astype(np.float32)
