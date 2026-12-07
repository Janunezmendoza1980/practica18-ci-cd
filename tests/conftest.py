"""Hace importables los módulos de la raíz y aísla las rutas de salida."""

import sys
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config  # noqa: E402
from modelos import EstadoInvestigacion, ResultadoReglas  # noqa: E402
from servicios import Servicios  # noqa: E402


@pytest.fixture(autouse=True)
def rutas_temporales(tmp_path, monkeypatch):
    """Ninguna prueba escribe en las carpetas reales del proyecto."""
    monkeypatch.setattr(config, "DIR_RESULTADOS", tmp_path / "resultados")
    monkeypatch.setattr(config, "DIR_SALIDAS", tmp_path / "salidas")


def crear_wav(ruta, segundos):
    """WAV de silencio con la duración pedida (solo para validar longitudes)."""
    with wave.open(str(ruta), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(b"\x00\x00" * int(8000 * segundos))
    return ruta


class Registro(SimpleNamespace):
    """Cuenta qué llamadas han llegado a los servicios falsos."""


def servicios_falsos(decisiones=None, estados_inv=None, **cambios):
    """
    Servicios sin red. `decisiones` es la lista de respuestas del router
    (una por turno); `estados_inv` la de estados que devuelve la investigación.
    """
    reg = Registro(
        decidir=[], iniciadas=[], esperas=[], reglas=[], resumenes=[], voces=[],
    )
    decisiones = list(decisiones or [{"ruta": "directo"}])
    estados_inv = list(estados_inv or [])

    def decidir(consulta, historial, juegos):
        reg.decidir.append({"consulta": consulta, "historial": list(historial)})
        return decisiones.pop(0) if len(decisiones) > 1 else decisiones[0]

    def esperar(id_):
        reg.esperas.append(id_)
        estado = estados_inv.pop(0) if len(estados_inv) > 1 else estados_inv[0]
        return EstadoInvestigacion(id=id_, **estado)

    def reglas(consulta, juego):
        reg.reglas.append((consulta, juego))
        return ResultadoReglas(
            "suficiente", juego=juego or "magic_the_gathering",
            respuesta="Respuesta de reglas.",
            fuentes=[{"documento": "doc", "paginas": "3", "chunk": 1, "distancia": 0.1}],
        )

    def iniciar(consulta, juego):
        reg.iniciadas.append(consulta)
        return "int-123"

    def voz(texto, destino):
        reg.voces.append((texto, destino))
        return destino

    base = dict(
        leer_imagen=lambda ruta: "Carta ficticia: Dragón de Cristal (Magic: The Gathering).",
        leer_audio=lambda ruta: "¿Puedo bloquear con ella estando girada?",
        juegos=lambda: ["disney_lorcana", "magic_the_gathering", "pokemon_tcg"],
        decidir=decidir,
        responder=lambda consulta, historial: f"Directo ({len(historial)} mensajes previos).",
        reglas=reglas,
        banlist=lambda args: {
            "juego": args["juego"], "carta": args["carta"], "encontrada": True,
            "estado": "prohibida", "desde": "2026-03-01",
        },
        investigacion_iniciar=iniciar,
        investigacion_esperar=esperar,
        resumir=lambda texto: "Una. Dos. Tres. Cuatro. Cinco.",
        voz=voz,
    )
    base.update(cambios)
    return Servicios(**base), reg
