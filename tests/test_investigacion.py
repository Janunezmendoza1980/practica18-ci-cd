"""Pruebas del ciclo crear / consultar / rendirse de la investigación."""

from types import SimpleNamespace

import pytest

import config
import investigacion
from modelos import EstadoInvestigacion


class FalsaInteractions:
    """Imita client.interactions: devuelve los estados indicados, uno por consulta."""

    def __init__(self, estados, texto="Informe final", falla_primero=False):
        self.estados = list(estados)
        self.texto = texto
        self.falla_primero = falla_primero
        self.creadas, self.consultas = [], []

    def create(self, **kw):
        self.creadas.append(kw)
        return SimpleNamespace(id="int-123", status="in_progress")

    def get(self, id, **kw):
        self.consultas.append(id)
        if self.falla_primero and len(self.consultas) == 1:
            raise ConnectionError("red caída")
        estado = self.estados.pop(0) if len(self.estados) > 1 else self.estados[0]
        return SimpleNamespace(
            id=id, status=estado,
            output_text=self.texto if estado == "completed" else None,
            errors=["boom"] if estado == "failed" else None,
        )


def cliente(**kw):
    return SimpleNamespace(interactions=FalsaInteractions(**kw))


def test_iniciar_usa_background_y_el_agente_configurado():
    c = cliente(estados=["in_progress"])
    id_ = investigacion.iniciar(c, "¿Qué erratas hay?", "magic_the_gathering")

    llamada = c.interactions.creadas[0]
    assert id_ == "int-123"
    assert llamada["background"] is True
    assert llamada["agent"] == config.DEEP_RESEARCH_AGENT_ID
    assert "¿Qué erratas hay?" in llamada["input"]
    assert len(c.interactions.creadas) == 1


def test_esperar_termina_cuando_completa_sin_crear_nada():
    c = cliente(estados=["in_progress", "in_progress", "completed"])
    dormidas = []
    est = investigacion.esperar(c, "int-123", 10, 100, 5, dormir=dormidas.append)

    assert est.estado == "completed" and est.texto == "Informe final"
    assert c.interactions.consultas == ["int-123"] * 3
    assert c.interactions.creadas == []         # consultar NO crea
    assert dormidas == [5, 5]


def test_esperar_se_rinde_por_numero_de_intentos_y_conserva_el_id():
    c = cliente(estados=["in_progress"])
    est = investigacion.esperar(c, "int-123", 3, 1000, 1, dormir=lambda s: None)

    assert est.estado == "timeout" and est.id == "int-123"
    assert len(c.interactions.consultas) == 3
    assert not est.final     # "timeout" es local: la tarea remota puede seguir viva


def test_esperar_se_rinde_por_tiempo_total():
    c = cliente(estados=["in_progress"])
    reloj_falso = iter(range(0, 1000, 40))   # cada lectura del reloj avanza 40 s

    est = investigacion.esperar(
        c, "int-123", 100, 60, 10, dormir=lambda s: None, reloj=lambda: next(reloj_falso)
    )
    assert est.estado == "timeout"
    assert len(c.interactions.consultas) < 5


def test_un_fallo_de_red_puntual_no_tumba_la_espera():
    c = cliente(estados=["completed"], falla_primero=True)
    est = investigacion.esperar(c, "int-123", 5, 100, 1, dormir=lambda s: None)
    assert est.estado == "completed"


def test_estado_failed_es_final_y_trae_errores():
    c = cliente(estados=["failed"])
    est = investigacion.esperar(c, "int-123", 5, 100, 1, dormir=lambda s: None)
    assert est.final and est.errores == ["boom"]


def test_extrae_urls_de_cualquier_parte_de_la_respuesta():
    class Falsa:
        id, status, output_text, errors = "i", "completed", "t", None

        def model_dump(self):
            return {"steps": [{"results": [{"url": "https://a.es", "title": "A"}]}, {"url": "https://a.es"}]}

    fuentes = investigacion._extraer_fuentes(Falsa())
    assert fuentes == [{"url": "https://a.es", "titulo": "A"}]


def test_guardar_y_recargar_el_resultado(tmp_path):
    est = EstadoInvestigacion(id="int-9", estado="completed", texto="Informe", fuentes=[{"url": "https://x.es"}])
    ruta = investigacion.guardar_resultado(est, "mi consulta", tmp_path)
    datos = investigacion.cargar_resultado("int-9", tmp_path)

    assert ruta.name == "int-9.json"
    assert datos["interaction_id"] == "int-9" and datos["informe"] == "Informe"
    assert "no es una simulación" in datos["nota"]
