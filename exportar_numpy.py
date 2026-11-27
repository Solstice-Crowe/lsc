"""Exporta el modelo entrenado a modelo/pesos.npz (sin TensorFlow) y VERIFICA que NumPy da lo mismo que Keras.
Ejecutar una vez, en el equipo donde se entrenó, después de entrenar.py:   python exportar_numpy.py"""
import numpy as np
from config import *
from modelo_numpy import guardar_pesos, cargar_pesos, predecir


def main():
    from tensorflow.keras.models import load_model
    m = load_model(MODEL_DIR / "lsc_lstm.keras")
    capas = []
    for l in m.layers:
        nombre = l.__class__.__name__
        if nombre == "LSTM":
            capas.append({"tipo": "lstm", "pesos": l.get_weights()})
        elif nombre == "Dense":
            capas.append({"tipo": "dense", "act": l.get_config()["activation"], "pesos": l.get_weights()})
        elif nombre not in ("Dropout", "InputLayer"):
            raise SystemExit(f"Capa no soportada: {nombre}")
    ruta = MODEL_DIR / "pesos.npz"
    guardar_pesos(capas, ruta)
    mia = cargar_pesos(ruta)

    # Verificación contra Keras con secuencias reales (o aleatorias si no hay datos)
    rng = np.random.default_rng(0)
    pruebas = []
    try:
        import pandas as pd
        df = pd.read_csv(META_CSV).sample(n=min(40, len(pd.read_csv(META_CSV))), random_state=0)
        pruebas = [np.load(SEQ_DIR / a) for a in df["archivo"] if (SEQ_DIR / a).exists()]
    except Exception:
        pass
    if not pruebas:
        pruebas = [rng.normal(size=(SEQ_LEN, N_FEATURES)).astype(np.float32) for _ in range(20)]
    k = m.predict(np.stack(pruebas), verbose=0)
    n = np.stack([predecir(mia, s) for s in pruebas])
    dif, coin = float(np.abs(k - n).max()), float((k.argmax(1) == n.argmax(1)).mean())
    print(f"Pesos guardados en {ruta}")
    print(f"Máxima diferencia con Keras: {dif:.2e} | misma letra en {coin:.0%} de {len(pruebas)} secuencias")
    if dif > 1e-3 or coin < 1:
        raise SystemExit("ATENCIÓN: NumPy no coincide con Keras. No use el ejecutable; avise para revisar.")
    print("Verificación correcta: el ejecutable dará los mismos resultados que reconocer.py")


if __name__ == "__main__":
    main()
