"""
Herramienta propia: consulta de la banlist (listas de cartas prohibidas).

Requisitos del enunciado y cómo se cumplen:
  - Solo lectura: únicamente abre el JSON en modo lectura; no escribe nada.
  - Argumentos validados: pydantic rechaza juegos desconocidos, cartas vacías
    o demasiado largas y campos extra. El modelo puede equivocarse al rellenar
    los argumentos; el código no se fía de él.
  - Alcance pequeño: una sola consulta sobre datos FICTICIOS (datos/banlist.json).

Dos usos: con `carta` consulta una carta; sin `carta` lista todas las cartas
registradas del juego. Los juegos válidos salen del propio JSON: para añadir
uno basta con añadir su bloque en datos/banlist.json, sin tocar este código.
"""

import json
import re
import unicodedata

from pydantic import BaseModel, ConfigDict, Field, field_validator

import config


def _leer_datos():
    with open(config.DATOS_BANLIST, "r", encoding="utf-8") as f:
        return json.load(f)


def juegos_disponibles():
    """Juegos con datos en el JSON (las claves que empiezan por _ son avisos)."""
    return sorted(k for k, v in _leer_datos().items() if not k.startswith("_") and isinstance(v, dict))


class ArgsBanlist(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    juego: str
    carta: str | None = Field(default=None, min_length=2, max_length=80)

    @field_validator("juego")
    @classmethod
    def _juego_conocido(cls, valor):
        disponibles = juegos_disponibles()
        if valor not in disponibles:
            raise ValueError(f"juego desconocido; disponibles: {', '.join(disponibles)}")
        return valor


def _normalizar(texto):
    """'Dragón de Cristal' y 'dragon de cristal' son la misma carta."""
    texto = unicodedata.normalize("NFKD", texto)
    texto = "".join(c for c in texto if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]+", " ", texto.casefold()).strip()


def consultar_banlist(args):
    """
    `args` es un dict (lo que devuelve el modelo). Lanza pydantic.ValidationError
    si no es válido; el grafo lo convierte en una petición de aclaración.
    """
    datos_validos = ArgsBanlist.model_validate(args)
    cartas = _leer_datos().get(datos_validos.juego, {})

    # Sin carta: lista completa del juego.
    if datos_validos.carta is None:
        lista = [
            {"carta": ficha.get("nombre") or clave.title(), **{k: v for k, v in ficha.items() if k != "nombre"}}
            for clave, ficha in sorted(cartas.items())
        ]
        return {"juego": datos_validos.juego, "lista": lista}

    ficha = cartas.get(_normalizar(datos_validos.carta))
    if ficha is None:
        return {
            "juego": datos_validos.juego,
            "carta": datos_validos.carta,
            "encontrada": False,
            "estado": "desconocida",
        }
    return {
        "juego": datos_validos.juego,
        "carta": datos_validos.carta,
        "encontrada": True,
        **ficha,
    }


def formatear_banlist(resultado):
    """Texto de respuesta construido por código, sin pasar por el modelo."""
    if "lista" in resultado:
        if not resultado["lista"]:
            return f"No hay cartas registradas en la banlist de {resultado['juego']}. (Datos ficticios de la práctica.)"
        lineas = [f"Banlist registrada de {resultado['juego']} (datos ficticios de la práctica):"]
        for c in resultado["lista"]:
            linea = f"- {c['carta']}: {c['estado'].upper()} desde {c['desde']}"
            if c.get("motivo"):
                linea += f" ({c['motivo']})"
            lineas.append(linea)
        return "\n".join(lineas)

    if not resultado["encontrada"]:
        return (
            f"No tengo registrada la carta «{resultado['carta']}» en la banlist de "
            f"{resultado['juego']}. (Datos ficticios de la práctica.)"
        )
    texto = (
        f"«{resultado['carta']}» está {resultado['estado'].upper()} en "
        f"{resultado['juego']} desde {resultado['desde']}."
    )
    if resultado.get("motivo"):
        texto += f" Motivo: {resultado['motivo']}."
    return texto + " (Datos ficticios de la práctica.)"
