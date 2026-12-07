"""Pruebas de la herramienta (validación, solo lectura) y de las entradas/salidas multimodales."""

import hashlib

import pytest
from pydantic import ValidationError
from PIL import Image

import config
import herramienta
import multimodal
from conftest import crear_wav
from multimodal import ErrorEntrada


# ------------------------------------------------------------- herramienta

def test_carta_prohibida_se_encuentra_sin_importar_tildes_ni_mayusculas():
    r = herramienta.consultar_banlist({"juego": "magic_the_gathering", "carta": "  DRAGÓN de Cristal "})
    assert r["encontrada"] and r["estado"] == "prohibida"


def test_carta_desconocida():
    r = herramienta.consultar_banlist({"juego": "pokemon_tcg", "carta": "Carta que no existe"})
    assert r == {"juego": "pokemon_tcg", "carta": "Carta que no existe", "encontrada": False, "estado": "desconocida"}


@pytest.mark.parametrize(
    "args",
    [
        {"juego": "ajedrez", "carta": "Dragón"},                   # juego fuera de la lista
        {"juego": "pokemon_tcg", "carta": ""},                     # carta vacía
        {"juego": "pokemon_tcg", "carta": "x" * 200},              # demasiado larga
        {"juego": "pokemon_tcg", "carta": "Zorro", "borrar": 1},   # campo extra
        {"juego": None, "carta": None},
    ],
)
def test_argumentos_invalidos_se_rechazan(args):
    with pytest.raises(ValidationError):
        herramienta.consultar_banlist(args)


def test_la_herramienta_es_de_solo_lectura():
    antes = hashlib.sha256(config.DATOS_BANLIST.read_bytes()).hexdigest()
    herramienta.consultar_banlist({"juego": "disney_lorcana", "carta": "Farol del bosque"})
    despues = hashlib.sha256(config.DATOS_BANLIST.read_bytes()).hexdigest()
    assert antes == despues


def test_sin_carta_lista_todo_el_juego():
    r = herramienta.consultar_banlist({"juego": "magic_the_gathering"})
    nombres = [c["carta"] for c in r["lista"]]
    assert "Dragon De Cristal" in nombres and len(nombres) == 3
    texto = herramienta.formatear_banlist(r)
    assert "PROHIBIDA" in texto and "LIMITADA" in texto and "ficticios" in texto


def test_los_juegos_salen_del_json_sin_tocar_el_codigo(tmp_path, monkeypatch):
    import json

    ruta = tmp_path / "banlist.json"
    ruta.write_text(json.dumps({
        "_aviso": "x",
        "star_wars_unlimited": {"darth vader": {"nombre": "Darth Vader", "estado": "limitada", "desde": "2026-01-01"}},
    }), encoding="utf-8")
    monkeypatch.setattr(config, "DATOS_BANLIST", ruta)

    assert herramienta.juegos_disponibles() == ["star_wars_unlimited"]
    una = herramienta.consultar_banlist({"juego": "star_wars_unlimited", "carta": "DARTH vader"})
    assert una["encontrada"] and una["estado"] == "limitada"
    todas = herramienta.consultar_banlist({"juego": "star_wars_unlimited"})
    assert todas["lista"][0]["carta"] == "Darth Vader"        # usa 'nombre' si existe
    with pytest.raises(ValidationError):                        # ya no existe magic
        herramienta.consultar_banlist({"juego": "magic_the_gathering"})


def test_lista_vacia_se_dice_claramente(tmp_path, monkeypatch):
    import json

    ruta = tmp_path / "b.json"
    ruta.write_text(json.dumps({"pokemon_tcg": {}}), encoding="utf-8")
    monkeypatch.setattr(config, "DATOS_BANLIST", ruta)
    assert "No hay cartas registradas" in herramienta.formatear_banlist(
        herramienta.consultar_banlist({"juego": "pokemon_tcg"})
    )


def test_formato_de_la_respuesta():
    texto = herramienta.formatear_banlist(
        herramienta.consultar_banlist({"juego": "magic_the_gathering", "carta": "Mago del Alba"})
    )
    assert "LIMITADA" in texto and "ficticios" in texto


# ------------------------------------------------------------- entradas

def test_audio_largo_se_rechaza(tmp_path):
    with pytest.raises(ErrorEntrada, match="máximo es 30"):
        multimodal.validar_audio(crear_wav(tmp_path / "largo.wav", 31))


def test_audio_corto_se_acepta(tmp_path):
    datos, mime, duracion = multimodal.validar_audio(crear_wav(tmp_path / "ok.wav", 5))
    assert mime == "audio/wav" and duracion == pytest.approx(5)


def test_audio_con_formato_o_contenido_invalido(tmp_path):
    mp3 = tmp_path / "a.mp3"
    mp3.write_bytes(b"x")
    falso = tmp_path / "falso.wav"
    falso.write_bytes(b"esto no es un wav")

    with pytest.raises(ErrorEntrada, match="WAV"):
        multimodal.validar_audio(mp3)
    with pytest.raises(ErrorEntrada, match="WAV válido"):
        multimodal.validar_audio(falso)
    with pytest.raises(ErrorEntrada, match="No encuentro"):
        multimodal.validar_audio(tmp_path / "nada.wav")


def test_imagen_valida_e_invalida(tmp_path):
    buena = tmp_path / "c.png"
    Image.new("RGB", (20, 20), "white").save(buena)
    falsa = tmp_path / "f.png"
    falsa.write_bytes(b"no soy una imagen")
    rara = tmp_path / "r.gif"
    rara.write_bytes(b"GIF89a")

    datos, mime = multimodal.validar_imagen(buena)
    assert mime == "image/png" and datos
    with pytest.raises(ErrorEntrada, match="no es una imagen válida"):
        multimodal.validar_imagen(falsa)
    with pytest.raises(ErrorEntrada, match="no admitido"):
        multimodal.validar_imagen(rara)
    with pytest.raises(ErrorEntrada, match="No encuentro"):
        multimodal.validar_imagen(tmp_path / "nada.png")


def test_imagen_demasiado_grande(tmp_path, monkeypatch):
    img = tmp_path / "g.png"
    Image.new("RGB", (50, 50), "white").save(img)
    monkeypatch.setattr(config, "MAX_IMAGEN_BYTES", 10)
    with pytest.raises(ErrorEntrada, match="pesa demasiado"):
        multimodal.validar_imagen(img)


# ------------------------------------------------------------------ voz

def test_limitar_frases():
    assert multimodal.limitar_frases("Uno. Dos! Tres? Cuatro. Cinco.") == "Uno. Dos! Tres?"
    assert multimodal.limitar_frases("Solo una") == "Solo una"
    assert multimodal.limitar_frases("A.\n\n  B.   C.  D.", 2) == "A. B."


def test_sintetizar_voz_escribe_un_wav_legible(tmp_path):
    import wave
    from types import SimpleNamespace

    pcm = b"\x01\x00" * 2400  # 0,1 s a 24 kHz
    parte = SimpleNamespace(inline_data=SimpleNamespace(data=pcm))
    respuesta = SimpleNamespace(candidates=[SimpleNamespace(content=SimpleNamespace(parts=[parte]))])
    cliente = SimpleNamespace(models=SimpleNamespace(generate_content=lambda **kw: respuesta))

    destino = multimodal.sintetizar_voz(cliente, "Hola", tmp_path / "sub" / "voz.wav")
    with wave.open(str(destino), "rb") as w:
        assert (w.getnchannels(), w.getsampwidth(), w.getframerate()) == (1, 2, 24000)
        assert w.getnframes() == 2400


def test_sintetizar_voz_sin_audio_da_error(tmp_path):
    from types import SimpleNamespace

    vacia = SimpleNamespace(candidates=[])
    cliente = SimpleNamespace(models=SimpleNamespace(generate_content=lambda **kw: vacia))
    with pytest.raises(RuntimeError, match="no ha devuelto audio"):
        multimodal.sintetizar_voz(cliente, "Hola", tmp_path / "v.wav")
