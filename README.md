# Reconocimiento del alfabeto manual LSC (MediaPipe + LSTM)

Prototipo para reconocer las 27 letras (incluida Ñ) más una clase `REPOSO`, letra por letra, con la cámara del computador.

## Instalación (exige Python 3.11)
**Linux / Mac:** `bash instalar.sh` — crea `venv` con Python 3.11 (si no lo encuentra, intenta con `uv` y, si tampoco, explica cómo instalarlo), instala las dependencias y crea la estructura. Después, en cada terminal nueva: `source venv/bin/activate`.

**Windows:** `py -3.11 -m venv venv`, luego `venv\Scripts\activate`, `pip install -r requirements.txt` y `python crear_estructura.py`.

Si se ejecuta cualquier script con otra versión de Python, se detiene y avisa.

## Flujo de trabajo (con LSC70)
0. Descargue **LSC70AN** (Mendeley Data, DOI 10.17632/9ssyn8tff5.2) y descomprímalo **dentro de `data/LSC70/`** (quedan las carpetas `Per01 ... Per70`; no copie imágenes a `data/secuencias/`, que guarda solo los `.npy` procesados).
   - `python importar_lsc70.py --simulacro` revisa cómo se interpreta la estructura (letras halladas, voluntarios, nombres ilegibles). **Hágalo primero**: el script se escribió a partir de la descripción del dataset (nombres tipo «Per + n.º + etiqueta + n.º de fotograma»), no con los archivos a la vista.
   - `python importar_lsc70.py` importa las 27 letras (cada transición de 6 fotogramas pasa a 30 por interpolación). Decide solo si reflejar las imágenes (`--espejo si/no` para forzarlo).
   - LSC70 **no** trae la clase REPOSO: grábela con `capturar_datos.py`.

## Flujo de trabajo (general)
1. `python capturar_datos.py --participante P01 --sesion 1 --condiciones "luz de día"`
   Teclas: `.` / `,` cambian de clase, `ESPACIO` graba (cuenta de 3 s + 30 fotogramas), `q` sale.
2. `python verificar_datos.py` muestra cuántos ejemplos hay por clase, participante y sesión.
3. `python entrenar.py` (opción `--aumentar` para añadir ruido a train). Genera en `modelo/`: `lsc_lstm.keras`, `clases.json`, `informe_prueba.txt`, `matriz_confusion.csv`.
4. `python reconocer.py` abre la cámara y muestra la letra estimada.
5. `python generar_informe.py` crea `informe_LSC.pdf` (6 secciones y 4 figuras obligatorias) a partir de los datos y resultados reales. Lo que aún no exista aparece como PENDIENTE; no inventa cifras.

## Estructura de la base de datos
```
data/
├── metadata.csv            # archivo, letra, participante, sesion, fuente, fecha, fotogramas_sin_mano, condiciones
└── secuencias/
    ├── A/  P01_s1_0001.npy, LSC70_P001_s1_0001.npy ...   # cada .npy = matriz (30, 130)
    ├── B/ ... Ñ -> carpeta "NN" ... Z/
    └── REPOSO/                     # manos quietas, relajadas o en transición
data/LSC70/                      # aquí se descomprime LSC70AN (Per01 ... Per70); solo lectura
```
Cada `.npy` contiene 30 fotogramas × 130 valores (2 manos: 21 puntos x,y,z relativos a la muñeca y normalizados, más posición de la muñeca). Todas las letras, estáticas o con movimiento, se guardan igual: las estáticas son una pose mantenida.

## Recomendaciones para llenar los datos
- Mínimo orientativo: 30–50 ejemplos por clase por sesión, y **al menos 3 sesiones** (o 3 participantes). Sin eso `entrenar.py` no puede separar entrenamiento/validación/prueba.
- Varía distancia, ángulo, iluminación y fondo entre sesiones; anótalo en `--condiciones`.
- Graba `REPOSO` abundante: manos bajando, subiendo, relajadas, transición entre letras.
- Si graban otras personas, usen ID anónimos (P01, P02…) y pidan consentimiento.
- Verifiquen cada seña con su material de referencia de LSC; un error de ejecución contamina el entrenamiento. Si alguna letra sale confundida, revisen primero los datos.

## Notas de honestidad científica
- La exactitud que obtengan es de **su** conjunto de datos y condiciones; no la comparen con los porcentajes de los artículos citados.
- Con un solo participante, el resultado solo vale para esa persona.
- Los hiperparámetros se ajustan con validación; el conjunto de prueba se usa solo al final.
