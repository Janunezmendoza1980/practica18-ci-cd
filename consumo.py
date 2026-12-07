"""
Contabilidad del consumo: modelo, tokens y coste de cada llamada a la API.

DE DÓNDE SALE CADA DATO
  - Modelo y tokens: los devuelve la propia API en cada respuesta
    (`usage_metadata` en generate_content, `usage` en las interacciones de
    Deep Research). Se leen por código; no se estiman.
  - Coste: la API NO lo devuelve (ni Gemini API ni Vertex). Se calcula
    multiplicando los tokens por la tarifa de `tarifas.json`. Si un modelo
    no tiene tarifa, el coste sale «n/d», nunca 0: un 0 parecería gratis.

Este módulo no hace red ni importa Google, y un fallo aquí nunca debe romper
una llamada real (ver `registrar_respuesta`).
"""

import json
import logging
import re
from dataclasses import dataclass

import config

log = logging.getLogger(__name__)


# --------------------------------------------------
# TARIFAS (USD por millón de tokens, las rellena el usuario)
# --------------------------------------------------

def cargar_tarifas():
    try:
        with open(config.RUTA_TARIFAS, "r", encoding="utf-8") as f:
            datos = json.load(f)
    except (OSError, json.JSONDecodeError) as error:
        log.warning("No se pudo leer %s: %s", config.RUTA_TARIFAS, error)
        return {}
    return {k: v for k, v in datos.items() if not k.startswith("_") and isinstance(v, dict)}


def tarifa(modelo):
    """
    Tarifa del modelo por nombre EXACTO (admite un sufijo de versión numérico,
    como «-001»). No se compara por prefijo: «gemini-x-flash-lite» no debe
    cobrarse con la tarifa de «gemini-x-flash» sin que nadie se entere.
    """
    if not modelo:
        return {}
    tarifas = cargar_tarifas()
    if modelo in tarifas:
        return tarifas[modelo]
    return tarifas.get(re.sub(r"-\d{3}$", "", modelo), {})


def calcular_coste(modelo, uso):
    """USD de una llamada, o None si falta algún dato imprescindible."""
    t = tarifa(modelo)
    entrada, salida = uso.get("entrada"), uso.get("salida")
    if entrada is None or salida is None:
        return None

    audio = uso.get("entrada_audio") or 0
    texto = max(entrada - audio, 0)
    # Los tokens de razonamiento se facturan como salida.
    salida_total = salida + (uso.get("razonamiento") or 0)

    tarifa_entrada, tarifa_salida = t.get("entrada"), t.get("salida")
    tarifa_audio = t.get("entrada_audio")
    if tarifa_audio is None:
        tarifa_audio = tarifa_entrada   # sin tarifa de audio: se usa la de texto

    if tarifa_salida is None or (texto and tarifa_entrada is None) or (audio and tarifa_audio is None):
        return None

    total = salida_total * tarifa_salida
    total += texto * (tarifa_entrada or 0)
    total += audio * (tarifa_audio or 0)
    return total / 1_000_000


# --------------------------------------------------
# LECTURA DE LO QUE DEVUELVE LA API
# --------------------------------------------------

def _entero(valor):
    return valor if isinstance(valor, int) and not isinstance(valor, bool) else None


def _tokens_audio(detalles):
    """Suma los tokens de entrada de modalidad AUDIO (se facturan aparte)."""
    total = 0
    for d in detalles or []:
        if str(getattr(d, "modality", "")).upper().endswith("AUDIO"):
            total += _entero(getattr(d, "token_count", 0)) or 0
    return total


def uso_de_respuesta(respuesta):
    """Tokens de un GenerateContentResponse o EmbedContentResponse."""
    vacio = {"entrada": None, "salida": None, "razonamiento": None, "entrada_audio": 0, "nota": ""}

    # Embeddings: la API no da tokens; en Vertex da caracteres facturables.
    if hasattr(respuesta, "embeddings") and not hasattr(respuesta, "usage_metadata"):
        caracteres = _entero(getattr(getattr(respuesta, "metadata", None), "billable_character_count", None))
        return {**vacio, "nota": f"{caracteres} caracteres facturables" if caracteres else "la API no informa de tokens"}

    um = getattr(respuesta, "usage_metadata", None)
    if um is None:
        return {**vacio, "nota": "la respuesta no trae uso"}

    return {
        "entrada": _entero(getattr(um, "prompt_token_count", None)),
        "salida": _entero(getattr(um, "candidates_token_count", None)) or 0,
        "razonamiento": _entero(getattr(um, "thoughts_token_count", None)) or 0,
        "entrada_audio": _tokens_audio(getattr(um, "prompt_tokens_details", None)),
        "nota": "",
    }


def uso_de_interaccion(interaccion):
    """Tokens acumulados de una interacción de Deep Research."""
    u = getattr(interaccion, "usage", None)
    if u is None:
        return {"entrada": None, "salida": None, "razonamiento": None, "entrada_audio": 0,
                "nota": "la interacción no trae uso"}

    herramientas = _entero(getattr(u, "total_tool_use_tokens", None)) or 0
    nota = "uso acumulado del agente"
    if herramientas:
        nota += f"; no incluye {herramientas} tokens de herramientas (coste real mayor)"
    return {
        "entrada": _entero(getattr(u, "total_input_tokens", None)),
        "salida": _entero(getattr(u, "total_output_tokens", None)) or 0,
        "razonamiento": _entero(getattr(u, "total_thought_tokens", None)) or 0,
        "entrada_audio": 0,
        "nota": nota,
    }


# --------------------------------------------------
# REGISTRO
# --------------------------------------------------

@dataclass
class Llamada:
    paso: str
    modelo: str
    entrada: "int | None"
    salida: "int | None"
    razonamiento: "int | None"
    coste: "float | None"
    nota: str = ""
    repetida: bool = False   # ya contada antes en la sesión (p. ej. /estado)


def _suma(valores):
    conocidos = [v for v in valores if v is not None]
    return sum(conocidos) if conocidos else None


class Registro:
    def __init__(self):
        self.llamadas = []     # las del turno en curso
        self.sesion = []       # todas las de la sesión (sin repetidas)
        self._claves = set()

    def nuevo_turno(self):
        self.llamadas = []

    def anotar(self, paso, modelo, uso, clave=None):
        repetida = clave is not None and clave in self._claves
        llamada = Llamada(
            paso=paso,
            modelo=modelo or "desconocido",
            entrada=uso.get("entrada"),
            salida=uso.get("salida"),
            razonamiento=uso.get("razonamiento"),
            coste=calcular_coste(modelo, uso),
            nota=uso.get("nota", ""),
            repetida=repetida,
        )
        self.llamadas.append(llamada)
        if not repetida:
            self.sesion.append(llamada)
            if clave is not None:
                self._claves.add(clave)
        return llamada

    # ----- presentación -----

    @staticmethod
    def _num(v):
        return "n/d" if v is None else str(v)

    @staticmethod
    def _usd(v):
        return "n/d" if v is None else f"${v:.6f}"

    def _fila(self, paso, modelo, e, s, r, c):
        return f"  {paso[:34]:<34} {modelo[:28]:<28} {self._num(e):>8} {self._num(s):>7} {self._num(r):>7} {self._usd(c):>12}"

    def _totales(self, etiqueta, llamadas):
        coste = _suma(x.coste for x in llamadas)
        sin_tarifa = sum(1 for x in llamadas if x.coste is None)
        linea = self._fila(etiqueta, "", _suma(x.entrada for x in llamadas),
                           _suma(x.salida for x in llamadas), _suma(x.razonamiento for x in llamadas), coste)
        if sin_tarifa:
            linea += f"  (+{sin_tarifa} sin coste calculable)"
        return linea

    def tabla_turno(self):
        if not self.llamadas:
            return ""
        raya = "  " + "-" * 98
        filas = [
            "\nCONSUMO DE ESTE TURNO",
            f"  {'paso':<34} {'modelo':<28} {'entrada':>8} {'salida':>7} {'razon.':>7} {'coste USD':>12}",
            raya,
        ]
        for x in self.llamadas:
            filas.append(self._fila(x.paso, x.modelo, x.entrada, x.salida, x.razonamiento, x.coste))
            if x.nota:
                filas.append(f"      ↳ {x.nota}")
            if x.repetida:
                filas.append("      ↳ ya contada antes en la sesión: no suma al acumulado")
        filas.append(raya)
        filas.append(self._totales("TOTAL del turno", [x for x in self.llamadas if not x.repetida]))
        filas.append(self._totales("ACUMULADO de la sesión", self.sesion))
        filas.append("  (razon. = tokens de razonamiento, facturados como salida. Coste = tokens × tarifas.json)")
        return "\n".join(filas)


# Instancia única que usa el programa.
registro = Registro()


def registrar_respuesta(paso, modelo, respuesta):
    """
    Anota una llamada ya hecha. Nunca lanza: la contabilidad no puede romper
    una consulta que sí funcionó.
    """
    try:
        registro.anotar(paso, modelo or getattr(respuesta, "model_version", None), uso_de_respuesta(respuesta))
    except Exception as error:
        log.warning("No se pudo contabilizar '%s': %s", paso, error)
