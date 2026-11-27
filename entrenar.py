"""Entrena la LSTM y evalúa en el conjunto de prueba. Guarda todo lo que necesita el informe.

Partición: por PARTICIPANTE si hay >= 3; si no, por SESIÓN. ~70/15/15 por grupos (FRAC_VAL, FRAC_TEST).
Una secuencia nunca se reparte entre conjuntos. El conjunto de prueba se usa una sola vez, al final.
"""
import argparse, json, time
from datetime import datetime
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from config import *


def cargar():
    df = pd.read_csv(META_CSV)
    if df.empty:
        raise SystemExit("La base de datos está vacía.")
    X, filas = [], []
    for i, r in df.iterrows():
        p = SEQ_DIR / r["archivo"]
        if p.exists():
            X.append(np.load(p)); filas.append(i)
    df = df.loc[filas].reset_index(drop=True)
    y = np.array([CLASES.index(l) for l in df["letra"]])
    return np.stack(X), y, df


def dividir(df):
    if df.participante.nunique() >= 3:
        grupos, modo = df["participante"].astype(str), "participante"
    else:
        grupos, modo = df["participante"].astype(str) + "_s" + df["sesion"].astype(str), "sesión"
    ug = np.array(sorted(grupos.unique()))
    if len(ug) < 3:
        raise SystemExit(f"Hay {len(ug)} grupo(s) de {modo}. Se necesitan al menos 3 "
                         "(participantes o sesiones separadas) para entrenamiento/validación/prueba.")
    np.random.default_rng(SEMILLA).shuffle(ug)
    n_test = max(1, round(len(ug) * FRAC_TEST)); n_val = max(1, round(len(ug) * FRAC_VAL))
    test, val = set(ug[:n_test]), set(ug[n_test:n_test + n_val])
    train = set(ug) - test - val
    g = grupos.values
    idx = lambda s: np.array([i for i, x in enumerate(g) if x in s])
    print(f"Separación por {modo}: {len(train)} train / {len(val)} val / {len(test)} test")
    if len(ug) <= 5:
        print("Aviso: pocos grupos; la prueba solo mide el desempeño con esas personas/sesiones.")
    info = {"modo": modo, "grupos": {"train": sorted(train), "val": sorted(val), "test": sorted(test)}}
    return idx(train), idx(val), idx(test), info


def construir_modelo():
    from tensorflow.keras import Sequential, Input
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    from tensorflow.keras.optimizers import Adam
    capas = [Input((SEQ_LEN, N_FEATURES))]
    ultima_lstm = max(i for i, c in enumerate(CAPAS) if c[0] == "LSTM")
    for i, (tipo, v) in enumerate(CAPAS):
        if tipo == "LSTM":
            capas.append(LSTM(v, return_sequences=i != ultima_lstm))
        elif tipo == "Dense":
            capas.append(Dense(v, activation="relu"))
        else:
            capas.append(Dropout(v))
    capas.append(Dense(len(CLASES), activation="softmax"))
    m = Sequential(capas)
    m.compile(optimizer=Adam(LR), loss="categorical_crossentropy", metrics=["accuracy"])
    return m


def aumentar(X, y, veces=2, rot_grados=10, escala=0.10, ruido=0.01, semilla=SEMILLA):
    """Aumentación geométrica sobre los puntos (solo train): rotación en el plano, escala (≈ zoom) y ruido.
    Las ranuras de mano vacías (ceros) se mantienen en cero."""
    rng = np.random.default_rng(semilla)
    n = len(X)
    Xs, ys = [X], [y]
    for _ in range(veces):
        A = X.copy().reshape(n, SEQ_LEN, 2, 65)
        rel = A[..., :63].reshape(n, SEQ_LEN, 2, 21, 3)
        presente = (np.abs(rel).sum(axis=(-1, -2)) > 0)[..., None, None]   # (n, T, 2, 1, 1)
        ang = (rng.uniform(-rot_grados, rot_grados, (n, 1, 1, 1)) * np.pi / 180).astype(np.float32)
        esc = rng.uniform(1 - escala, 1 + escala, (n, 1, 1, 1)).astype(np.float32)
        c, s = np.cos(ang), np.sin(ang)
        x, yy = rel[..., 0].copy(), rel[..., 1].copy()
        rel[..., 0] = esc * (c * x - s * yy)
        rel[..., 1] = esc * (s * x + c * yy)
        rel[..., 2] *= esc
        rel += rng.normal(0, ruido, rel.shape).astype(np.float32) * presente
        A[..., :63] = rel.reshape(n, SEQ_LEN, 2, 63)
        Xs.append(A.reshape(n, SEQ_LEN, N_FEATURES)); ys.append(y)
    return np.concatenate(Xs), np.concatenate(ys)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epocas", type=int, default=150)
    ap.add_argument("--lote", type=int, default=32)
    ap.add_argument("--aumentar", action="store_true", help="Añade 2 copias aumentadas de train")
    a = ap.parse_args()

    import tensorflow as tf
    from tensorflow.keras.utils import to_categorical
    from tensorflow.keras.callbacks import EarlyStopping
    tf.keras.utils.set_random_seed(SEMILLA)

    X, y, df = cargar()
    print(f"{len(X)} secuencias cargadas, {len(set(y))} clases presentes")
    tr, va, te, info = dividir(df)
    Xtr, ytr = (aumentar(X[tr], y[tr]) if a.aumentar else (X[tr], y[tr]))

    modelo = construir_modelo()
    hist = modelo.fit(Xtr, to_categorical(ytr, len(CLASES)),
                      validation_data=(X[va], to_categorical(y[va], len(CLASES))),
                      epochs=a.epocas, batch_size=a.lote,
                      callbacks=[EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True)])

    t = time.perf_counter()
    prob = modelo.predict(X[te], verbose=0)
    ms = (time.perf_counter() - t) / len(te) * 1000
    pred = prob.argmax(1)
    presentes = sorted(set(y[te]) | set(pred))
    nombres = [CLASES[i] for i in presentes]
    rep_dict = classification_report(y[te], pred, labels=presentes, target_names=nombres,
                                     zero_division=0, output_dict=True)
    rep_txt = classification_report(y[te], pred, labels=presentes, target_names=nombres, zero_division=0)
    exactitud = float((pred == y[te]).mean())
    texto = (f"Ejemplos de prueba: {len(te)}\nExactitud global: {exactitud:.3f}\n"
             f"Tiempo medio de inferencia por secuencia: {ms:.1f} ms\n\n{rep_txt}")
    print("\n" + texto)

    MODEL_DIR.mkdir(exist_ok=True)
    modelo.save(MODEL_DIR / "lsc_lstm.keras")
    (MODEL_DIR / "clases.json").write_text(json.dumps(CLASES, ensure_ascii=False), encoding="utf-8")
    (MODEL_DIR / "informe_prueba.txt").write_text(texto, encoding="utf-8")
    pd.DataFrame(confusion_matrix(y[te], pred, labels=presentes), index=nombres, columns=nombres) \
        .to_csv(MODEL_DIR / "matriz_confusion.csv", encoding="utf-8-sig")
    n = len(X)
    resultados = {
        "fecha": datetime.now().isoformat(timespec="seconds"),
        "particion": {**info, "n_secuencias": {"train": int(len(tr)), "val": int(len(va)), "test": int(len(te))},
                      "porcentaje": {k: round(100 * v / n, 2) for k, v in
                                     {"train": len(tr), "val": len(va), "test": len(te)}.items()},
                      "objetivo": {"train": round(100 * (1 - FRAC_VAL - FRAC_TEST)), "val": round(100 * FRAC_VAL),
                                   "test": round(100 * FRAC_TEST)}, "semilla": SEMILLA},
        "hiperparametros": {"optimizador": "Adam", "lr": LR, "perdida": "categorical_crossentropy",
                            "lote": a.lote, "epocas_max": a.epocas, "early_stopping_patience": 15,
                            "aumentar": bool(a.aumentar), "n_train_efectivo": int(len(Xtr)),
                            "parametros": int(modelo.count_params())},
        "epocas_ejecutadas": len(hist.history["loss"]),
        "mejor_epoca": int(np.argmin(hist.history["val_loss"]) + 1),
        "historial": {k: [float(v) for v in vs] for k, vs in hist.history.items()},
        "exactitud_prueba": exactitud, "ms_por_secuencia": ms, "reporte": rep_dict,
    }
    (MODEL_DIR / "resultados.json").write_text(json.dumps(resultados, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Modelo e informes guardados en {MODEL_DIR}. Ahora ejecute: python generar_informe.py")


if __name__ == "__main__":
    main()
