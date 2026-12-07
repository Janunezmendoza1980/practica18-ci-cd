"""
Genera las entradas FICTICIAS de la demo (nada de datos privados):

    python scripts/generar_entradas.py            # solo la imagen (sin red, sin coste)
    python scripts/generar_entradas.py --audio    # además, una nota de voz con Gemini TTS

También puedes grabar tú un WAV de hasta 30 s y guardarlo en entradas/.
"""

import argparse
import sys
import unicodedata
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

SALIDA = RAIZ / "entradas"

TEXTO_VOZ = (
    "Hola, la carta de Darth Vader entra en juego preparada?. "
)


def generar_carta():
    SALIDA.mkdir(exist_ok=True)
    ancho, alto = 600, 840
    img = Image.new("RGB", (ancho, alto), "#1f2a44")
    d = ImageDraw.Draw(img)

    # La fuente por defecto de Pillow no dibuja tildes: se busca una TrueType
    # del sistema y, si no hay ninguna, se quitan las tildes del texto.
    candidatas = [
        "DejaVuSans.ttf", "Arial.ttf", "arial.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "C:/Windows/Fonts/arial.ttf",
    ]
    ruta_fuente = None
    for c in candidatas:
        try:
            ImageFont.truetype(c, 10)
            ruta_fuente = c
            break
        except OSError:
            continue

    def fuente(tam):
        if ruta_fuente:
            return ImageFont.truetype(ruta_fuente, tam)
        try:
            return ImageFont.load_default(size=tam)
        except TypeError:  # Pillow antiguo
            return ImageFont.load_default()

    _texto = d.text

    def escribir(xy, texto, **kw):
        if not ruta_fuente:
            texto = "".join(
                c for c in unicodedata.normalize("NFKD", texto) if not unicodedata.combining(c)
            )
        _texto(xy, texto, **kw)

    d.text = escribir

    d.rounded_rectangle((20, 20, ancho - 20, alto - 20), radius=30, outline="#e0b84c", width=6)
    d.text((50, 50), "Dragón de Cristal", fill="white", font=fuente(40))
    d.text((ancho - 110, 55), "3", fill="#e0b84c", font=fuente(44))
    d.rectangle((50, 120, ancho - 50, 420), fill="#34476e")
    d.text((70, 250), "[ ilustración ficticia ]", fill="#aab6d3", font=fuente(26))
    d.text((50, 450), "Criatura — Dragón", fill="white", font=fuente(28))
    d.text((50, 510), "Vuela.\nCuando entra al campo de batalla,\nroba una carta.", fill="white", font=fuente(28))
    d.text((50, 760), "CARTA FICTICIA · práctica 12", fill="#aab6d3", font=fuente(22))
    d.text((ancho - 150, 760), "4 / 5", fill="#e0b84c", font=fuente(34))

    ruta = SALIDA / "carta_ficticia.png"
    img.save(ruta)
    print(f"Imagen creada: {ruta}")


def generar_audio():
    from clientes import cliente_general
    from multimodal import sintetizar_voz

    ruta = sintetizar_voz(cliente_general(), TEXTO_VOZ, SALIDA / "pregunta_voz.wav")
    print(f"Audio creado: {ruta}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", action="store_true", help="genera también el audio (llama a Gemini TTS)")
    args = parser.parse_args()

    generar_carta()
    if args.audio:
        generar_audio()
