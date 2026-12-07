"""
Configuración central de la práctica 12.

Todo sale de variables de entorno (.env). Nada de claves ni proyectos
escritos en el código: en la P11 el proyecto de Google Cloud estaba fijado
en el propio script y eso pisaba el .env.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(override=True)  # el .env manda sobre las variables del sistema

RAIZ = Path(__file__).resolve().parent


def _entero(nombre, defecto):
    return int(os.getenv(nombre, defecto))


# --------------------------------------------------
# MODELOS (el enunciado pide que sean configurables)
# --------------------------------------------------
MULTIMODAL_MODEL_ID = os.getenv("MULTIMODAL_MODEL_ID", "gemini-3.8-flash")
TTS_MODEL_ID = os.getenv("TTS_MODEL_ID", "gemini-3.8-flash-lite-tts")
DEEP_RESEARCH_AGENT_ID = os.getenv(
    "DEEP_RESEARCH_AGENT_ID", "deep-research-preview-04-2026"
)
# Modelo de texto para el CRAG, el router y las respuestas directas.
MODELO_GENERATIVO = os.getenv("MODELO_GENERATIVO", MULTIMODAL_MODEL_ID)
MODELO_EMBEDDINGS = "gemini-embedding-001"
DIMENSIONES = 768
VOZ_TTS = os.getenv("VOZ_TTS", "Kore")

# --------------------------------------------------
# ACCESO A GOOGLE
# --------------------------------------------------
DATABASE_URL = os.getenv("DATABASE_URL")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GOOGLE_CLOUD_PROJECT = os.getenv("GOOGLE_CLOUD_PROJECT")
GOOGLE_CLOUD_LOCATION = os.getenv("GOOGLE_CLOUD_LOCATION", "global")
# Como en la P11: si hay proyecto, Vertex AI con ADC; USAR_VERTEX=0 fuerza
# la clave de API. La investigación profunda SIEMPRE usa la clave de API
# (lo exige el enunciado), sea cual sea este valor.
USAR_VERTEX = bool(GOOGLE_CLOUD_PROJECT) and os.getenv("USAR_VERTEX", "1") == "1"

# --------------------------------------------------
# CRAG (mismos valores que la P11)
# --------------------------------------------------
NUM_RESULTADOS = 10
NUM_RESULTADOS_USADOS = 5
MARGEN_AMBIGUEDAD = 0.08
MIN_FRAGMENTOS_VALIDOS = 5
MAX_BUSQUEDAS_CORRECTIVAS = 2
MAX_CHARS_EVALUACION = 1500

# --------------------------------------------------
# RED Y REINTENTOS
# --------------------------------------------------
TIMEOUT_API_SEGUNDOS = _entero("TIMEOUT_API_SEGUNDOS", 30)
MAX_INTENTOS_API = _entero("MAX_INTENTOS_API", 3)

# --------------------------------------------------
# ENTRADAS (límites del enunciado: audio de hasta 30 s)
# --------------------------------------------------
MAX_AUDIO_SEGUNDOS = 30
MAX_IMAGEN_BYTES = 10 * 1024 * 1024
MAX_FRASES_VOZ = 3

# --------------------------------------------------
# INVESTIGACIÓN ASÍNCRONA: límites de espera y de gasto
# --------------------------------------------------
# Cada consulta de estado (/estado) espera como mucho esto antes de rendirse.
# Rendirse NO cancela la tarea remota: el id se conserva.
INVESTIGACION_MAX_INTENTOS = _entero("INVESTIGACION_MAX_INTENTOS", 12)
INVESTIGACION_MAX_SEGUNDOS = _entero("INVESTIGACION_MAX_SEGUNDOS", 180)
INVESTIGACION_INTERVALO = _entero("INVESTIGACION_INTERVALO", 10)
# Reintentos HTTP internos del SDK de Gemini al crear/consultar la investigación.
# Con un 429 (límite de uso) el SDK espera y reintenta EN SILENCIO; con pocos
# reintentos el error sale enseguida y se explica en vez de parecer colgado.
REINTENTOS_HTTP_INVESTIGACION = _entero("REINTENTOS_HTTP_INVESTIGACION", 1)
# Códigos HTTP que el SDK puede reintentar solo. El 429 (límite de uso) queda
# FUERA a propósito: el SDK obedece la cabecera retry-after-ms de Google sin
# tope y se queda dormido en silencio; así el 429 sale al instante, con su motivo.
CODIGOS_HTTP_REINTENTO = [500, 502, 503, 504]
# Tope de investigaciones que se pueden CREAR por conversación.
MAX_INVESTIGACIONES_POR_HILO = _entero("MAX_INVESTIGACIONES_POR_HILO", 1)

# --------------------------------------------------
# RUTAS
# --------------------------------------------------
RUTA_CHECKPOINTS = RAIZ / "estado" / "checkpoints.sqlite"
DIR_RESULTADOS = RAIZ / "resultados"
DIR_SALIDAS = RAIZ / "salidas"
DATOS_BANLIST = RAIZ / "datos" / "banlist.json"
RUTA_TARIFAS = RAIZ / "tarifas.json"
