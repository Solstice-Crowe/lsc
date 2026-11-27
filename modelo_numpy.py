"""Inferencia de la red en NumPy puro (sin TensorFlow). Sirve para el ejecutable ligero.
Convenciones de Keras: LSTM con kernel (entrada, 4u), recurrent_kernel (u, 4u), bias (4u) y orden de compuertas i, f, c, o."""
import numpy as np


def _sigmoide(x):
    return 0.5 * (1.0 + np.tanh(0.5 * x))


def _lstm(x, k, r, b, devolver_secuencia):
    u = r.shape[0]
    h = np.zeros(u, np.float32); c = np.zeros(u, np.float32)
    z_in = x @ k + b
    salida = []
    for t in range(len(x)):
        z = z_in[t] + h @ r
        i, f, g, o = z[:u], z[u:2 * u], z[2 * u:3 * u], z[3 * u:]
        c = _sigmoide(f) * c + _sigmoide(i) * np.tanh(g)
        h = _sigmoide(o) * np.tanh(c)
        salida.append(h)
    return np.array(salida, np.float32) if devolver_secuencia else h


def _densa(x, k, b, act):
    z = x @ k + b
    if act == "relu":
        return np.maximum(z, 0)
    if act == "softmax":
        e = np.exp(z - z.max())
        return e / e.sum()
    return z


def guardar_pesos(capas, ruta):
    """capas: lista de dicts {"tipo": "lstm"|"dense", "pesos": [...], "act": str} en orden."""
    datos = {"n": np.array(len(capas))}
    for i, c in enumerate(capas):
        datos[f"tipo{i}"] = np.array(c["tipo"])
        datos[f"act{i}"] = np.array(c.get("act", ""))
        for j, w in enumerate(c["pesos"]):
            datos[f"w{i}_{j}"] = np.asarray(w, np.float32)
    np.savez(ruta, **datos)


def cargar_pesos(ruta):
    z = np.load(ruta, allow_pickle=False)
    capas = []
    for i in range(int(z["n"])):
        tipo = str(z[f"tipo{i}"])
        pesos = [z[f"w{i}_{j}"] for j in range(3 if tipo == "lstm" else 2)]
        capas.append({"tipo": tipo, "act": str(z[f"act{i}"]), "pesos": pesos})
    return capas


def predecir(capas, secuencia):
    """secuencia (T, F) -> probabilidades (n_clases,)."""
    x = np.asarray(secuencia, np.float32)
    ultima_lstm = max(i for i, c in enumerate(capas) if c["tipo"] == "lstm")
    for i, c in enumerate(capas):
        if c["tipo"] == "lstm":
            x = _lstm(x, *c["pesos"], devolver_secuencia=i != ultima_lstm)
        else:
            x = _densa(x, *c["pesos"], c["act"])
    return x
