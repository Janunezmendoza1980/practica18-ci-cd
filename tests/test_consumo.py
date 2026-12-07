"""
Pruebas de la contabilidad de consumo.

Las tarifas de estas pruebas son INVENTADAS (solo sirven para comprobar la
aritmética); las reales las pones tú en tarifas.json.
"""

import json
from types import SimpleNamespace

import pytest

import config
import consumo
import investigacion
from clientes import llamar_gemini
from consumo import Registro, calcular_coste, uso_de_interaccion, uso_de_respuesta

TARIFAS_FALSAS = {
    "_aviso": "solo para pruebas",
    "modelo-a": {"entrada": 1.0, "salida": 10.0, "entrada_audio": 4.0},
    "modelo-b": {"entrada": 2.0, "salida": None},
    "modelo-tts": {"entrada": 1.0, "salida": 20.0},
}


@pytest.fixture(autouse=True)
def tarifas_y_registro(tmp_path, monkeypatch):
    ruta = tmp_path / "tarifas.json"
    ruta.write_text(json.dumps(TARIFAS_FALSAS), encoding="utf-8")
    monkeypatch.setattr(config, "RUTA_TARIFAS", ruta)
    monkeypatch.setattr(consumo, "registro", Registro())
    # Los módulos que ya importaron `consumo` ven el mismo objeto de módulo.
    return ruta


def respuesta(prompt=0, salida=0, razon=None, audio=0, modelo_version=None):
    detalles = [
        SimpleNamespace(modality="MediaModality.TEXT", token_count=prompt - audio),
        SimpleNamespace(modality="MediaModality.AUDIO", token_count=audio),
    ]
    return SimpleNamespace(
        usage_metadata=SimpleNamespace(
            prompt_token_count=prompt,
            candidates_token_count=salida,
            thoughts_token_count=razon,
            prompt_tokens_details=detalles,
        ),
        model_version=modelo_version,
    )


# ------------------------------------------------------------- lectura

def test_uso_de_respuesta_lee_tokens_de_la_api():
    uso = uso_de_respuesta(respuesta(prompt=1000, salida=200, razon=50))
    assert (uso["entrada"], uso["salida"], uso["razonamiento"]) == (1000, 200, 50)


def test_razonamiento_ausente_cuenta_como_cero_pero_entrada_ausente_no():
    assert uso_de_respuesta(respuesta(prompt=10, salida=5, razon=None))["razonamiento"] == 0
    sin_prompt = SimpleNamespace(usage_metadata=SimpleNamespace(
        prompt_token_count=None, candidates_token_count=5, thoughts_token_count=0,
        prompt_tokens_details=None))
    assert uso_de_respuesta(sin_prompt)["entrada"] is None


def test_respuesta_sin_uso_no_inventa_numeros():
    uso = uso_de_respuesta(SimpleNamespace(usage_metadata=None))
    assert uso["entrada"] is None and uso["salida"] is None
    assert "no trae uso" in uso["nota"]


def test_embeddings_no_traen_tokens():
    emb = SimpleNamespace(embeddings=[1], metadata=SimpleNamespace(billable_character_count=120))
    uso = uso_de_respuesta(emb)
    assert uso["entrada"] is None and "120 caracteres" in uso["nota"]


def test_uso_de_interaccion():
    inter = SimpleNamespace(usage=SimpleNamespace(
        total_input_tokens=5000, total_output_tokens=800,
        total_thought_tokens=300, total_tool_use_tokens=0))
    uso = uso_de_interaccion(inter)
    assert (uso["entrada"], uso["salida"], uso["razonamiento"]) == (5000, 800, 300)


def test_interaccion_avisa_de_tokens_de_herramientas_no_incluidos():
    inter = SimpleNamespace(usage=SimpleNamespace(
        total_input_tokens=1, total_output_tokens=1, total_thought_tokens=0, total_tool_use_tokens=777))
    assert "777" in uso_de_interaccion(inter)["nota"]


# --------------------------------------------------------------- coste

def test_coste_cuenta_el_razonamiento_como_salida():
    # (1000 entrada × 1 + (200+50) salida × 10) / 1e6
    uso = uso_de_respuesta(respuesta(prompt=1000, salida=200, razon=50))
    assert calcular_coste("modelo-a", uso) == pytest.approx((1000 * 1 + 250 * 10) / 1e6)


def test_audio_de_entrada_se_cobra_con_su_tarifa():
    # 600 de texto × 1 + 400 de audio × 4 + 100 de salida × 10
    uso = uso_de_respuesta(respuesta(prompt=1000, salida=100, audio=400))
    assert calcular_coste("modelo-a", uso) == pytest.approx((600 * 1 + 400 * 4 + 100 * 10) / 1e6)


def test_audio_sin_tarifa_propia_usa_la_de_texto(tarifas_y_registro):
    # modelo-tts no tiene entrada_audio
    uso = uso_de_respuesta(respuesta(prompt=1000, salida=100, audio=400))
    assert calcular_coste("modelo-tts", uso) == pytest.approx((600 * 1 + 400 * 1 + 100 * 20) / 1e6)


def test_sin_tarifa_el_coste_es_none_y_no_cero():
    uso = uso_de_respuesta(respuesta(prompt=1000, salida=100))
    assert calcular_coste("modelo-desconocido", uso) is None
    assert calcular_coste("modelo-b", uso) is None       # tarifa de salida en null
    assert calcular_coste(None, uso) is None


def test_sin_tokens_no_hay_coste():
    assert calcular_coste("modelo-a", {"entrada": None, "salida": None}) is None


def test_tarifa_exacta_y_no_por_prefijo():
    assert consumo.tarifa("modelo-a")["entrada"] == 1.0
    assert consumo.tarifa("modelo-a-001")["entrada"] == 1.0       # sufijo de versión
    assert consumo.tarifa("modelo-a-lite") == {}                  # NO hereda la de modelo-a


def test_tarifas_ilegibles_no_rompen(tarifas_y_registro):
    tarifas_y_registro.write_text("esto no es json", encoding="utf-8")
    assert consumo.tarifa("modelo-a") == {}


# ------------------------------------------------------------ registro

def test_llamar_gemini_anota_modelo_tokens_y_coste():
    llamar_gemini("Router", lambda: respuesta(prompt=1000, salida=200, razon=0), modelo="modelo-a")

    (ll,) = consumo.registro.llamadas
    assert (ll.paso, ll.modelo, ll.entrada, ll.salida) == ("Router", "modelo-a", 1000, 200)
    assert ll.coste == pytest.approx((1000 + 2000) / 1e6)


def test_los_intentos_fallidos_no_se_anotan():
    intentos = []

    def a_veces():
        intentos.append(1)
        if len(intentos) < 3:
            raise ConnectionError("red")
        return respuesta(prompt=10, salida=5)

    llamar_gemini("X", a_veces, dormir=lambda s: None, modelo="modelo-a")
    assert len(intentos) == 3 and len(consumo.registro.llamadas) == 1


def test_un_fallo_de_contabilidad_no_rompe_la_llamada(monkeypatch):
    def explota(*a, **k):
        raise RuntimeError("bug en la contabilidad")

    monkeypatch.setattr(consumo.registro, "anotar", explota)
    assert llamar_gemini("X", lambda: "resultado", modelo="modelo-a") == "resultado"


def test_respuesta_rara_se_anota_sin_numeros_en_vez_de_fallar():
    llamar_gemini("X", lambda: object(), modelo="modelo-a")
    (ll,) = consumo.registro.llamadas
    assert ll.entrada is None and ll.coste is None


def test_si_no_se_pasa_modelo_se_usa_el_de_la_respuesta():
    llamar_gemini("X", lambda: respuesta(prompt=1, salida=1, modelo_version="modelo-a"))
    assert consumo.registro.llamadas[0].modelo == "modelo-a"


def test_turno_y_sesion():
    r = consumo.registro
    llamar_gemini("A", lambda: respuesta(prompt=100, salida=10), modelo="modelo-a")
    r.nuevo_turno()
    llamar_gemini("B", lambda: respuesta(prompt=200, salida=20), modelo="modelo-a")

    assert [x.paso for x in r.llamadas] == ["B"]
    assert [x.paso for x in r.sesion] == ["A", "B"]


def test_tabla_muestra_n_d_y_cuenta_pasos_sin_tarifa():
    llamar_gemini("Con tarifa", lambda: respuesta(prompt=1000, salida=100), modelo="modelo-a")
    llamar_gemini("Sin tarifa", lambda: respuesta(prompt=500, salida=50), modelo="otro-modelo")

    tabla = consumo.registro.tabla_turno()
    assert "n/d" in tabla and "+1 sin coste calculable" in tabla
    assert "Con tarifa" in tabla and "modelo-a" in tabla
    # Total de tokens: suma de ambos pasos; coste: solo el calculable.
    assert "1500" in tabla


def test_tabla_vacia_si_no_hubo_llamadas():
    assert consumo.registro.tabla_turno() == ""


# ------------------------------------------------- Deep Research

class _Inter:
    def __init__(self, estado="completed", uso=True):
        self.id = "int-1"
        self.status = estado
        self.output_text = "informe"
        self.errors = None
        self.usage = SimpleNamespace(
            total_input_tokens=4000, total_output_tokens=900,
            total_thought_tokens=100, total_tool_use_tokens=0) if uso else None


def _cliente(inter):
    return SimpleNamespace(interactions=SimpleNamespace(get=lambda id, **kw: inter))


def test_investigacion_terminada_anota_su_uso(monkeypatch):
    monkeypatch.setattr(config, "DEEP_RESEARCH_AGENT_ID", "modelo-a")
    investigacion.esperar(_cliente(_Inter()), "int-1", 3, 10, 0, dormir=lambda s: None)

    (ll,) = consumo.registro.llamadas
    assert ll.paso == "Deep Research (total)" and ll.entrada == 4000 and ll.salida == 900
    assert ll.coste == pytest.approx((4000 * 1 + 1000 * 10) / 1e6)


def test_consultar_dos_veces_la_misma_investigacion_no_suma_dos_veces(monkeypatch):
    monkeypatch.setattr(config, "DEEP_RESEARCH_AGENT_ID", "modelo-a")
    c = _cliente(_Inter())
    investigacion.esperar(c, "int-1", 3, 10, 0, dormir=lambda s: None)
    consumo.registro.nuevo_turno()
    investigacion.esperar(c, "int-1", 3, 10, 0, dormir=lambda s: None)   # /estado

    assert len(consumo.registro.sesion) == 1
    assert consumo.registro.llamadas[0].repetida
    assert "no suma al acumulado" in consumo.registro.tabla_turno()


def test_investigacion_en_curso_no_anota_nada():
    investigacion.esperar(_cliente(_Inter("in_progress")), "int-1", 2, 10, 0, dormir=lambda s: None)
    assert consumo.registro.llamadas == []
