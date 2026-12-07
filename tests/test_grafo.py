"""
Pruebas del grafo con servicios falsos: enrutado, memoria, aislamiento de
conversaciones, confirmación de gasto y reanudación de la investigación.
"""

import json

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

import config
from conftest import crear_wav, servicios_falsos
from grafo import construir_grafo


def cfg(hilo):
    return {"configurable": {"thread_id": hilo}}


def turno(g, hilo, pregunta, **extra):
    entrada = {"pregunta": pregunta, "rutas_imagenes": None, "ruta_audio": None, "quiere_voz": False}
    if "ruta_imagen" in extra:
        extra["rutas_imagenes"] = [extra.pop("ruta_imagen")]
    entrada.update(extra)
    return g.invoke(entrada, cfg(hilo))


# ---------------------------------------------------------------- enrutado

def test_ruta_directa_reglas_y_banlist():
    s, reg = servicios_falsos(
        decisiones=[
            {"ruta": "directo"},
            {"ruta": "reglas", "juego": "magic_the_gathering"},
            {"ruta": "banlist", "juego": "magic_the_gathering", "carta": "Dragón de Cristal"},
        ]
    )
    g = construir_grafo(s, InMemorySaver())

    assert turno(g, "a", "hola")["respuesta"].startswith("Directo")
    assert turno(g, "a", "¿cuántas cartas se roban?")["respuesta"] == "Respuesta de reglas."
    assert "PROHIBIDA" in turno(g, "a", "¿está baneada?")["respuesta"]


def test_router_con_ruta_desconocida_cae_a_directo():
    s, _ = servicios_falsos(decisiones=[{"ruta": "inventada"}])
    g = construir_grafo(s, InMemorySaver())
    assert turno(g, "a", "hola")["respuesta"].startswith("Directo")


def test_banlist_con_argumentos_invalidos_pide_aclaracion():
    def banlist_estricta(args):
        from herramienta import consultar_banlist
        return consultar_banlist(args)

    s, _ = servicios_falsos(
        decisiones=[{"ruta": "banlist", "juego": None, "carta": None}], banlist=banlist_estricta
    )
    g = construir_grafo(s, InMemorySaver())
    assert "necesito el juego" in turno(g, "a", "¿está prohibida?")["respuesta"]


def test_crag_ambiguo_pregunta_el_juego():
    from modelos import ResultadoReglas

    s, _ = servicios_falsos(
        decisiones=[{"ruta": "reglas"}],
        reglas=lambda c, j: ResultadoReglas("ambiguo", candidatos=["pokemon_tcg", "disney_lorcana"]),
    )
    g = construir_grafo(s, InMemorySaver())
    assert "pokemon_tcg" in turno(g, "a", "¿cómo se evoluciona?")["respuesta"]


# ----------------------------------------------------------------- memoria

def test_el_juego_identificado_se_recuerda_en_el_hilo():
    s, reg = servicios_falsos(decisiones=[{"ruta": "reglas"}])
    g = construir_grafo(s, InMemorySaver())

    turno(g, "a", "pregunta 1")   # el CRAG identifica magic_the_gathering
    turno(g, "a", "pregunta 2")   # el segundo turno ya llega con el juego

    assert reg.reglas[0][1] is None
    assert reg.reglas[1][1] == "magic_the_gathering"


def test_dos_conversaciones_no_se_mezclan():
    s, reg = servicios_falsos(
        decisiones=[{"ruta": "directo", "juego": "disney_lorcana"}, {"ruta": "directo"}]
    )
    g = construir_grafo(s, InMemorySaver())

    turno(g, "ana", "Juego a Lorcana y mi carta favorita es Farol del bosque")
    turno(g, "luis", "¿a qué juego juego yo?")

    estado_ana = g.get_state(cfg("ana")).values
    estado_luis = g.get_state(cfg("luis")).values

    assert estado_ana["juego_actual"] == "disney_lorcana"
    assert estado_luis.get("juego_actual") is None
    # El router de Luis recibió un historial vacío: no vio nada de Ana.
    assert reg.decidir[1]["historial"] == []
    assert "Farol" not in json.dumps(estado_luis, ensure_ascii=False)


def test_la_memoria_sobrevive_a_reiniciar_con_sqlite(tmp_path):
    ruta = str(tmp_path / "cp.sqlite")
    s, _ = servicios_falsos(decisiones=[{"ruta": "directo"}])

    with SqliteSaver.from_conn_string(ruta) as saver:
        g = construir_grafo(s, saver)
        turno(g, "x", "hola")

    # "Otro proceso": nuevo saver, nuevo grafo, mismo archivo.
    with SqliteSaver.from_conn_string(ruta) as saver:
        g = construir_grafo(s, saver)
        mensajes = g.get_state(cfg("x")).values["mensajes"]

    assert [m["role"] for m in mensajes] == ["user", "assistant"]


# ------------------------------------------------- imagen, audio y estado

def test_imagen_y_audio_se_funden_y_el_estado_no_guarda_binarios(tmp_path):
    imagen = tmp_path / "carta.png"
    imagen.write_bytes(b"\x89PNG-falso")
    audio = crear_wav(tmp_path / "voz.wav", 2)

    s, reg = servicios_falsos(decisiones=[{"ruta": "directo"}])
    g = construir_grafo(s, InMemorySaver())
    turno(g, "a", "", ruta_imagen=str(imagen), ruta_audio=str(audio))

    # El router vio la información de AMBAS entradas.
    consulta = reg.decidir[0]["consulta"]
    assert "Dragón de Cristal" in consulta and "bloquear" in consulta

    valores = g.get_state(cfg("a")).values
    assert valores["rutas_imagenes"] == [str(imagen)]
    assert "Dragón de Cristal" in valores["textos_imagenes"][0]

    def sin_bytes(nodo):
        assert not isinstance(nodo, (bytes, bytearray))
        if isinstance(nodo, dict):
            [sin_bytes(v) for v in nodo.values()]
        if isinstance(nodo, list):
            [sin_bytes(v) for v in nodo]

    sin_bytes(valores)
    assert "base64" not in json.dumps(valores).lower()


def test_error_de_archivo_da_mensaje_claro_y_no_llama_al_router():
    from multimodal import ErrorEntrada

    def falla(ruta):
        raise ErrorEntrada("No encuentro la imagen: x.png")

    s, reg = servicios_falsos(leer_imagen=falla)
    g = construir_grafo(s, InMemorySaver())
    r = turno(g, "a", "mira", ruta_imagen="x.png")

    assert r["respuesta"] == "No encuentro la imagen: x.png"
    assert reg.decidir == []


def test_sin_entradas_responde_con_aclaracion():
    s, _ = servicios_falsos()
    g = construir_grafo(s, InMemorySaver())
    assert "No he recibido" in turno(g, "a", "")["respuesta"]


# -------------------------------------------------------------------- voz

def test_la_voz_se_limita_a_tres_frases():
    s, reg = servicios_falsos(decisiones=[{"ruta": "directo"}])
    g = construir_grafo(s, InMemorySaver())
    r = turno(g, "a", "hola", quiere_voz=True)

    assert r["resumen_voz"] == "Una. Dos. Tres."
    assert reg.voces[0][0] == "Una. Dos. Tres."
    assert r["ruta_audio_salida"].endswith("a_turno1.wav")


def test_si_falla_la_voz_se_conserva_el_texto():
    def voz_rota(texto, destino):
        raise RuntimeError("sin cuota")

    s, _ = servicios_falsos(decisiones=[{"ruta": "directo"}], voz=voz_rota)
    g = construir_grafo(s, InMemorySaver())
    r = turno(g, "a", "hola", quiere_voz=True)

    assert r["respuesta"].startswith("Directo")
    assert "No he podido generar el audio" in r["respuesta"]


# ------------------------------------------------------------ investigación

def test_investigacion_pide_confirmacion_y_si_dice_no_no_crea_nada():
    s, reg = servicios_falsos(decisiones=[{"ruta": "investigar"}], estados_inv=[{"estado": "completed"}])
    g = construir_grafo(s, InMemorySaver())

    r = turno(g, "a", "investiga las erratas recientes")
    assert "__interrupt__" in r  # el grafo se detuvo antes de gastar

    r = g.invoke(Command(resume="n"), cfg("a"))
    assert reg.iniciadas == []
    assert "no lanzo" in r["respuesta"]


def test_investigacion_se_crea_una_vez_y_se_reanuda_con_el_mismo_id():
    s, reg = servicios_falsos(
        decisiones=[{"ruta": "investigar"}],
        estados_inv=[
            {"estado": "timeout"},                                  # 1.ª espera: se agota
            {"estado": "completed", "texto": "Informe final", "ruta_resultado": "x.json"},
        ],
    )
    g = construir_grafo(s, InMemorySaver())

    turno(g, "a", "investiga las erratas recientes")
    r = g.invoke(Command(resume="s"), cfg("a"))

    assert reg.iniciadas == ["investiga las erratas recientes"]
    assert "int-123" in r["respuesta"] and "/estado" in r["respuesta"]
    assert g.get_state(cfg("a")).values["interaction_id"] == "int-123"

    # El usuario vuelve a consultar: mismo id, ninguna creación nueva.
    r = turno(g, "a", "/estado")
    assert r["respuesta"] == "Informe final"
    assert reg.esperas == ["int-123", "int-123"]
    assert reg.iniciadas == ["investiga las erratas recientes"]  # sigue siendo 1


def test_pedir_otra_investigacion_con_una_en_curso_reutiliza_la_misma():
    s, reg = servicios_falsos(
        decisiones=[{"ruta": "investigar"}], estados_inv=[{"estado": "timeout"}]
    )
    g = construir_grafo(s, InMemorySaver())

    turno(g, "a", "investiga X")
    g.invoke(Command(resume="s"), cfg("a"))
    r = turno(g, "a", "investiga X otra vez")  # no debe pedir confirmación ni crear

    assert "__interrupt__" not in r
    assert len(reg.iniciadas) == 1
    assert reg.esperas == ["int-123", "int-123"]


def test_tope_de_investigaciones_por_hilo():
    s, reg = servicios_falsos(
        decisiones=[{"ruta": "investigar"}],
        estados_inv=[{"estado": "completed", "texto": "Informe"}],
    )
    g = construir_grafo(s, InMemorySaver())

    turno(g, "a", "investiga X")
    g.invoke(Command(resume="s"), cfg("a"))   # la primera termina (completed)

    r = turno(g, "a", "investiga Y")           # ya se alcanzó el tope (1)
    assert "__interrupt__" not in r
    assert "máximo de investigaciones" in r["respuesta"]
    assert len(reg.iniciadas) == 1


def test_estado_sin_investigacion_lo_dice():
    s, _ = servicios_falsos()
    g = construir_grafo(s, InMemorySaver())
    assert "No hay ninguna investigación" in turno(g, "a", "/estado")["respuesta"]


def test_investigacion_fallida_informa_del_error():
    s, _ = servicios_falsos(
        decisiones=[{"ruta": "investigar"}],
        estados_inv=[{"estado": "failed", "errores": ["cuota agotada"]}],
    )
    g = construir_grafo(s, InMemorySaver())
    turno(g, "a", "investiga X")
    r = g.invoke(Command(resume="s"), cfg("a"))
    assert "failed" in r["respuesta"] and "cuota agotada" in r["respuesta"]


def test_si_falla_la_creacion_de_la_investigacion_no_se_cuenta_ni_se_cae():
    """Como el 429 real: no hay id, no cuenta como lanzada y se puede reintentar."""
    def rota(consulta, juego):
        raise RuntimeError("429 Too Many Requests")

    s, reg = servicios_falsos(
        decisiones=[{"ruta": "investigar"}, {"ruta": "directo"}],
        estados_inv=[{"estado": "completed"}],
        investigacion_iniciar=rota,
    )
    g = construir_grafo(s, InMemorySaver())

    turno(g, "a", "investiga X")
    r = g.invoke(Command(resume="s"), cfg("a"))

    assert "NO se ha creado ninguna" in r["respuesta"] and "429" in r["respuesta"]
    valores = g.get_state(cfg("a")).values
    assert valores.get("interaction_id") is None
    assert valores.get("investigaciones_lanzadas") is None
    assert reg.esperas == []     # no intentó consultar nada

    # El hilo sigue funcionando y la creación no queda "gastada" por el fallo.
    assert turno(g, "a", "hola")["respuesta"].startswith("Directo")


def test_pedir_la_banlist_sin_carta_lista_el_juego_y_no_investiga():
    """'¿Qué cartas están baneadas?': ruta banlist con carta null -> lista, sin Deep Research."""
    from herramienta import consultar_banlist

    s, reg = servicios_falsos(
        decisiones=[{"ruta": "banlist", "juego": "magic_the_gathering", "carta": None}],
        banlist=consultar_banlist,
    )
    g = construir_grafo(s, InMemorySaver())
    r = turno(g, "a", "¿qué cartas están baneadas en Magic?")

    assert "Banlist registrada de magic_the_gathering" in r["respuesta"]
    assert "__interrupt__" not in r and reg.iniciadas == []
