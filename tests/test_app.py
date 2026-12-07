"""
Pruebas de la interfaz web (Streamlit AppTest) con el grafo real y servicios falsos.

Cubren los fallos de navegación que había:
  - la primera pregunta de un hilo nuevo no llegaba al grafo;
  - borrar el hilo activo creaba uno nuevo en vez de abrir el último creado.
"""

import json
import uuid

import pytest

pytest.importorskip("streamlit")

import streamlit as st  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

import config  # noqa: E402
import servicios  # noqa: E402
from conftest import servicios_falsos  # noqa: E402


class Entorno:
    """Un directorio de estado aislado + servicios falsos + helpers de prueba."""

    def __init__(self, tmp_path, reg):
        self.base = tmp_path / "estado" / "conversaciones"
        self.base.mkdir(parents=True)
        self.reg = reg

    # --- datos de partida -------------------------------------------------
    def sembrar(self, titulo, creada, actualizada, mensajes=True):
        thread_id = "web-" + str(uuid.uuid4())
        carpeta = self.base / thread_id
        carpeta.mkdir()
        contenido = [{"role": "user", "content": titulo}] if mensajes else []
        (carpeta / "historial.json").write_text(json.dumps(contenido), encoding="utf-8")

        catalogo = self.catalogo()
        catalogo.append({
            "thread_id": thread_id, "titulo": titulo,
            "created_at": creada, "updated_at": actualizada,
        })
        (self.base / "catalogo.json").write_text(json.dumps(catalogo), encoding="utf-8")
        return thread_id

    def catalogo(self):
        ruta = self.base / "catalogo.json"
        return json.loads(ruta.read_text(encoding="utf-8")) if ruta.exists() else []

    def ids(self):
        return [c["thread_id"] for c in self.catalogo()]

    # --- la app -----------------------------------------------------------
    def abrir(self, hilo=None):
        at = AppTest.from_file(str(config.RAIZ / "app.py"), default_timeout=30)
        if hilo:
            at.query_params["hilo"] = hilo
        at.run()
        assert not at.exception, at.exception
        return at


@pytest.fixture
def entorno(tmp_path, monkeypatch):
    falsos, reg = servicios_falsos()
    monkeypatch.setattr(config, "RUTA_CHECKPOINTS", tmp_path / "estado" / "checkpoints.sqlite")
    monkeypatch.setattr(servicios, "servicios_reales", lambda: falsos)
    st.cache_resource.clear()
    yield Entorno(tmp_path, reg)
    st.cache_resource.clear()


def pulsar(at, key):
    at.button(key=key).click().run()
    assert not at.exception, at.exception
    return at


def escribir(at, texto):
    at.chat_input[0].set_value(texto).run()
    assert not at.exception, at.exception
    return at


# ------------------------------------------------------------------
# Primera pregunta de un hilo nuevo
# ------------------------------------------------------------------

def test_la_primera_pregunta_de_un_hilo_nuevo_llega_al_grafo(entorno):
    entorno.sembrar("vieja uno", "2026-11-01T10:00:00", "2026-11-01T10:00:00")
    entorno.sembrar("vieja dos", "2026-11-02T10:00:00", "2026-11-02T10:00:00")

    at = entorno.abrir()
    pulsar(at, "nueva_conversacion")
    hilo = at.session_state.thread_id

    escribir(at, "hola, primera pregunta")

    assert len(entorno.reg.decidir) == 1          # el grafo recibió la pregunta
    assert at.session_state.thread_id == hilo     # y seguimos en el mismo hilo
    roles = [m["role"] for m in at.session_state.mensajes]
    assert roles == ["user", "assistant"]


def test_el_primer_mensaje_da_titulo_y_registra_la_conversacion(entorno):
    at = entorno.abrir()
    assert entorno.ids() == []                    # abrir la web no guarda nada

    escribir(at, "¿Cuántas cartas lleva un mazo?")

    (conversacion,) = entorno.catalogo()
    assert conversacion["thread_id"] == at.session_state.thread_id
    assert conversacion["titulo"] == "¿Cuántas cartas lleva un mazo?"


def test_una_sugerencia_se_envia_al_grafo(entorno):
    at = entorno.abrir()
    pulsar(at, "sugerencia_0")

    assert len(entorno.reg.decidir) == 1
    assert [m["role"] for m in at.session_state.mensajes] == ["user", "assistant"]


def test_varias_preguntas_seguidas_mantienen_la_memoria_del_hilo(entorno):
    at = entorno.abrir()
    escribir(at, "primera")
    escribir(at, "segunda")

    assert len(entorno.reg.decidir) == 2
    assert len(entorno.reg.decidir[1]["historial"]) > 0


# ------------------------------------------------------------------
# Hilos nuevos (borradores)
# ------------------------------------------------------------------

def test_un_hilo_nuevo_no_se_guarda_hasta_enviar_algo(entorno):
    entorno.sembrar("existente", "2026-11-01T10:00:00", "2026-11-01T10:00:00")
    at = entorno.abrir()

    for _ in range(3):
        pulsar(at, "nueva_conversacion")

    assert len(entorno.catalogo()) == 1
    assert not at.session_state.mensajes


def test_nueva_conversacion_desde_una_con_mensajes_abre_un_borrador(entorno):
    hilo = entorno.sembrar("con mensajes", "2026-11-01T10:00:00", "2026-11-01T10:00:00")
    at = entorno.abrir(hilo)
    assert at.session_state.mensajes

    pulsar(at, "nueva_conversacion")

    assert at.session_state.thread_id != hilo
    assert at.session_state.mensajes == []
    assert entorno.ids() == [hilo]


# ------------------------------------------------------------------
# Borrado
# ------------------------------------------------------------------

def _tres_hilos(entorno):
    """Orden de creación: a < b < c. Orden de actividad: b < c < a."""
    a = entorno.sembrar("a", "2026-11-01T10:00:00", "2026-11-03T09:00:00")
    b = entorno.sembrar("b", "2026-11-02T10:00:00", "2026-11-02T10:00:00")
    c = entorno.sembrar("c", "2026-11-03T08:00:00", "2026-11-03T08:00:00")
    return a, b, c


def test_borrar_el_hilo_activo_abre_el_ultimo_creado(entorno):
    a, b, c = _tres_hilos(entorno)
    at = entorno.abrir(c)

    pulsar(at, f"borrar_{c}")
    pulsar(at, f"si_borrar_{c}")

    assert at.session_state.thread_id == b        # el último CREADO que queda
    assert sorted(entorno.ids()) == sorted([a, b])  # y no se ha creado ninguno nuevo
    assert at.session_state.mensajes              # con su historial cargado
    assert not (entorno.base / c).exists()


def test_borrar_el_activo_elige_por_creacion_y_no_por_actividad(entorno):
    a, b, c = _tres_hilos(entorno)
    at = entorno.abrir(b)

    pulsar(at, f"borrar_{b}")
    pulsar(at, f"si_borrar_{b}")

    # `a` es el más reciente por actividad, pero `c` es el último creado.
    assert at.session_state.thread_id == c


def test_borrar_otro_hilo_no_cambia_el_que_estas_viendo(entorno):
    a, b, c = _tres_hilos(entorno)
    at = entorno.abrir(c)

    pulsar(at, f"borrar_{a}")
    pulsar(at, f"si_borrar_{a}")

    assert at.session_state.thread_id == c
    assert sorted(entorno.ids()) == sorted([b, c])


def test_cancelar_el_borrado_no_borra_nada(entorno):
    a, b, c = _tres_hilos(entorno)
    at = entorno.abrir(c)

    pulsar(at, f"borrar_{c}")
    pulsar(at, f"no_borrar_{c}")

    assert at.session_state.thread_id == c
    assert len(entorno.ids()) == 3


def test_borrar_el_ultimo_hilo_deja_un_borrador_sin_guardar(entorno):
    unico = entorno.sembrar("unico", "2026-11-01T10:00:00", "2026-11-01T10:00:00")
    at = entorno.abrir(unico)

    pulsar(at, f"borrar_{unico}")
    pulsar(at, f"si_borrar_{unico}")

    assert entorno.ids() == []
    assert at.session_state.thread_id != unico
    assert at.session_state.mensajes == []

    # y el borrador funciona: su primera pregunta llega al grafo
    escribir(at, "pregunta tras borrar todo")
    assert len(entorno.reg.decidir) == 1


def test_tras_borrar_la_primera_pregunta_del_hilo_abierto_llega_al_grafo(entorno):
    a, b, c = _tres_hilos(entorno)
    at = entorno.abrir(c)
    pulsar(at, f"borrar_{c}")
    pulsar(at, f"si_borrar_{c}")

    escribir(at, "¿sigue funcionando?")

    assert len(entorno.reg.decidir) == 1
    assert at.session_state.thread_id == b


# ------------------------------------------------------------------
# Arranque y URL
# ------------------------------------------------------------------

def test_al_arrancar_se_abre_la_ultima_conversacion_usada(entorno):
    a, b, c = _tres_hilos(entorno)
    at = entorno.abrir()
    assert at.session_state.thread_id == a        # la de actividad más reciente


def test_al_arrancar_se_limpian_las_conversaciones_vacias_heredadas(entorno):
    real = entorno.sembrar("real", "2026-11-01T10:00:00", "2026-11-01T10:00:00")
    entorno.sembrar("Nueva conversación", "2026-11-03T10:00:00", "2026-11-03T10:00:00", mensajes=False)
    entorno.sembrar("Nueva conversación", "2026-11-03T10:01:00", "2026-11-03T10:01:00", mensajes=False)

    entorno.abrir()

    assert entorno.ids() == [real]


def test_la_url_conserva_el_hilo_abierto(entorno):
    a, b, c = _tres_hilos(entorno)
    at = entorno.abrir(b)

    assert at.session_state.thread_id == b
    assert at.query_params["hilo"] == [b] or at.query_params["hilo"] == b


def test_un_identificador_raro_en_la_url_se_ignora(entorno):
    a, b, c = _tres_hilos(entorno)
    at = entorno.abrir("../../etc/passwd")

    assert at.session_state.thread_id in (a, b, c)


def test_abrir_otra_conversacion_carga_sus_mensajes(entorno):
    a, b, c = _tres_hilos(entorno)
    at = entorno.abrir(a)

    pulsar(at, f"abrir_{b}")

    assert at.session_state.thread_id == b
    assert at.session_state.mensajes == [{"role": "user", "content": "b"}]


# ------------------------------------------------------------------
# Confirmación de la investigación
# ------------------------------------------------------------------

def test_la_confirmacion_pendiente_bloquea_el_chat_y_se_puede_cancelar(tmp_path, monkeypatch):
    falsos, reg = servicios_falsos(decisiones=[{"ruta": "investigar"}], estados_inv=[{"estado": "completed"}])
    monkeypatch.setattr(config, "RUTA_CHECKPOINTS", tmp_path / "estado" / "checkpoints.sqlite")
    monkeypatch.setattr(servicios, "servicios_reales", lambda: falsos)
    st.cache_resource.clear()
    entorno = Entorno(tmp_path, reg)

    at = entorno.abrir()
    escribir(at, "investiga en la web el metajuego")

    assert at.session_state.pendiente
    assert at.chat_input[0].disabled
    assert reg.iniciadas == []                    # nada gastado sin permiso

    at.button[[b.label for b in at.button].index("No, cancelar")].click().run()
    assert not at.exception, at.exception

    assert not at.session_state.pendiente
    assert reg.iniciadas == []
    assert not at.chat_input[0].disabled
    st.cache_resource.clear()
