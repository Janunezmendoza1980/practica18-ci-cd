"""
Terminal del asistente multimodal.

    python cli.py                 # conversación nueva con hilo "principal"
    python cli.py --hilo ana      # otro hilo = otra conversación aislada
    python cli.py --voz           # además de texto, genera un audio de ≤3 frases

Comandos dentro del chat:
    /imagen ruta.png   adjunta una imagen al SIGUIENTE mensaje
    /audio ruta.wav    adjunta un audio (≤30 s) al SIGUIENTE mensaje
    /hilo nombre       cambia de conversación (cada una tiene su memoria)
    /voz on|off        activa o desactiva el audio de salida
    /estado            consulta la investigación en curso (el MISMO id)
    /consumo           resumen de tokens y coste de toda la sesión
    /salir
"""

import argparse
import logging
import sys

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

import config
import consumo
from grafo import construir_grafo
from servicios import servicios_reales


def mostrar(resultado):
    # Lo que el modelo ha extraído de las entradas, para poder comprobarlo.
    if resultado.get("textos_imagenes"):
        for i, texto in enumerate(resultado["textos_imagenes"], start=1):
            print(f"\n[Lo que he leído de la imagen {i}] {texto}")
    if resultado.get("texto_audio"):
        print(f"\n[Lo que he entendido del audio] {resultado['texto_audio']}")

    print("\n" + "=" * 70)
    print(resultado.get("respuesta") or "(sin respuesta)")
    print("=" * 70)

    for f in resultado.get("fuentes") or []:
        if "documento" in f:
            print(f"  · {f['documento']} (pág. {f['paginas']}, chunk {f['chunk']})")
        else:
            print(f"  · {f.get('titulo') or ''} {f['url']}")

    if resultado.get("ruta_resultado"):
        print(f"\nInforme guardado en: {resultado['ruta_resultado']}")
    if resultado.get("resumen_voz"):
        print(f"\nVoz ({len(resultado['resumen_voz'])} caracteres): {resultado['resumen_voz']}")
    if resultado.get("ruta_audio_salida"):
        print(f"Audio: {resultado['ruta_audio_salida']}")


def turno(grafo, cfg, entrada):
    """Ejecuta un turno y resuelve las pausas (confirmaciones) que pida el grafo."""
    resultado = grafo.invoke(entrada, cfg)

    while "__interrupt__" in resultado:
        peticion = resultado["__interrupt__"][0].value
        respuesta = input(f"\n⚠ {peticion['mensaje']} ").strip()
        resultado = grafo.invoke(Command(resume=respuesta), cfg)

    return resultado


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s"
    )

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--hilo", default="principal")
    parser.add_argument("--voz", action="store_true")
    args = parser.parse_args()

    config.RUTA_CHECKPOINTS.parent.mkdir(parents=True, exist_ok=True)
    hilo, quiere_voz = args.hilo, args.voz
    imagen = audio = None

    # El checkpointer en SQLite sobrevive a reinicios: la memoria y el id de
    # la investigación siguen ahí aunque cierres el programa.
    with SqliteSaver.from_conn_string(str(config.RUTA_CHECKPOINTS)) as saver:
        grafo = construir_grafo(servicios_reales(), checkpointer=saver)

        print(f"Asistente de reglas TCG · hilo: {hilo} · escribe /salir para terminar")
        while True:
            try:
                linea = input(f"\n[{hilo}] > ").strip()
            except (EOFError, KeyboardInterrupt):
                break

            if linea in {"/salir", "salir"}:
                break
            if linea.startswith("/imagen "):
                imagen = linea.split(maxsplit=1)[1]
                print(f"Imagen adjunta al próximo mensaje: {imagen}")
                continue
            if linea.startswith("/audio "):
                audio = linea.split(maxsplit=1)[1]
                print(f"Audio adjunto al próximo mensaje: {audio}")
                continue
            if linea.startswith("/hilo "):
                hilo = linea.split(maxsplit=1)[1]
                print(f"Conversación: {hilo}")
                continue
            if linea == "/consumo":
                consumo.registro.llamadas = list(consumo.registro.sesion)
                print(consumo.registro.tabla_turno().replace("DE ESTE TURNO", "DE LA SESIÓN"))
                continue
            if linea.startswith("/voz"):
                quiere_voz = linea.endswith("on")
                print(f"Voz de salida: {'activada' if quiere_voz else 'desactivada'}")
                continue
            if not linea and not (imagen or audio):
                continue

            cfg = {"configurable": {"thread_id": hilo}}
            entrada = {
                "pregunta": linea,
                "ruta_imagen": imagen,
                "ruta_audio": audio,
                "quiere_voz": quiere_voz,
            }
            imagen = audio = None  # los adjuntos valen para un solo mensaje

            consumo.registro.nuevo_turno()
            try:
                mostrar(turno(grafo, cfg, entrada))
            except KeyboardInterrupt:
                # Ctrl+C durante un turno: se vuelve al prompt sin cerrar el programa.
                # La conversación conserva el estado del último paso completado.
                print("\nTurno interrumpido. La conversación sigue disponible.")
            except Exception as error:
                print(f"\nError: {error}")
            finally:
                # Se enseña siempre, también si hubo error: lo ya consumido cuenta.
                print(consumo.registro.tabla_turno())

    return 0


if __name__ == "__main__":
    sys.exit(main())
