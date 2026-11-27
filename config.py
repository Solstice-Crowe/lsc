"""Configuración central del proyecto. Todo lo demás lee de aquí."""
import os, sys
if sys.version_info[:2] != (3, 11) and not os.environ.get("LSC_PERMITIR_OTRA_VERSION"):
    sys.exit("Este proyecto exige Python 3.11 (usted tiene %d.%d).\n"
             "Ejecute:  bash instalar.sh   y luego:  source venv/bin/activate\n"
             "(Solo bajo su responsabilidad: LSC_PERMITIR_OTRA_VERSION=1 omite esta verificación.)" % sys.version_info[:2])

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
SEQ_DIR = DATA_DIR / "secuencias"      # una carpeta por clase con archivos .npy
META_CSV = DATA_DIR / "metadata.csv"   # un registro por cada .npy
MODEL_DIR = BASE_DIR / "modelo"
RAW_LSC70 = DATA_DIR / "LSC70"         # aquí se descomprime LSC70AN (imágenes originales)

# 27 letras del abecedario español (incluye Ñ) + clase de reposo/transición
LETRAS = list("ABCDEFGHIJKLMN") + ["Ñ"] + list("OPQRSTUVWXYZ")
REPOSO = "REPOSO"
CLASES = LETRAS + [REPOSO]

# Nombre de carpeta seguro para cada clase (evita problemas con la Ñ en el sistema de archivos)
CARPETA = {c: ("NN" if c == "Ñ" else c) for c in CLASES}
# Texto para mostrar en ventanas de OpenCV (Hershey no dibuja la Ñ)
PANTALLA = {c: ("N~" if c == "Ñ" else c) for c in CLASES}

# Secuencias: TODAS las clases se guardan como secuencias de SEQ_LEN fotogramas.
# Las señas estáticas son simplemente una pose mantenida; las dinámicas incluyen el movimiento.
SEQ_LEN = 30
# 2 manos x (21 puntos x 3 coords + 2 de posición absoluta de la muñeca)
N_FEATURES = 2 * (21 * 3 + 2)  # = 130

META_COLS = ["archivo", "letra", "participante", "sesion", "fuente", "fecha", "fotogramas_sin_mano", "condiciones"]
FUENTE_PROPIA = "propio"

# Letras marcadas como dinámicas en la Tabla 1 de LSC70 (Muñoz Galindez et al., 2025).
# Las otras 21 son estáticas. Se usa solo para describir/reportar; el modelo trata todo como secuencia.
DINAMICAS = ["G", "H", "J", "Ñ", "S", "Z"]

# Arquitectura (la comparten entrenar.py y el diagrama del informe). Se añade al final Dense(softmax).
CAPAS = [("LSTM", 64), ("LSTM", 128), ("LSTM", 64), ("Dense", 64), ("Dropout", 0.3), ("Dense", 32)]
LR = 1e-3
FRAC_VAL, FRAC_TEST = 0.15, 0.15
SEMILLA = 42
INFORME_PDF = BASE_DIR / "informe_LSC.pdf"

# Reconocimiento en vivo
UMBRAL_CONFIANZA = 0.80
PREDICCIONES_CONSECUTIVAS = 3   # estabilidad antes de aceptar una letra
PREDECIR_CADA_N_FRAMES = 2
