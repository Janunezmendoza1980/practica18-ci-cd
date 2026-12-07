"""
Diagnóstico del acceso a la Gemini API (la que usa Deep Research).

Habla directamente con Google por HTTP, SIN el SDK, para ver su respuesta real:
código, cabeceras de límite de uso y el mensaje de error completo.

    python scripts/diagnostico_google.py            # pruebas baratas
    python scripts/diagnostico_google.py --crear    # además intenta crear UNA
                                                    # investigación mínima y la cancela

Sin --crear no se lanza ninguna investigación. La clave nunca se imprime.
"""

import argparse
import json
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402

CABECERAS_DE_LIMITE = ("retry-after", "retry-after-ms", "x-ratelimit", "x-goog-quota", "x-goog-ratelimit")


def mostrar(resp):
    """Imprime estado, cabeceras relacionadas con límites y cuerpo (recortado)."""
    print(f"   → HTTP {resp.status_code} {resp.reason_phrase}")
    for k, v in resp.headers.items():
        if k.lower().startswith(CABECERAS_DE_LIMITE):
            print(f"   cabecera {k}: {v}")
    try:
        cuerpo = json.dumps(resp.json(), ensure_ascii=False, indent=2)
    except ValueError:
        cuerpo = resp.text
    if resp.status_code >= 400 or len(cuerpo) < 600:
        print("   " + cuerpo[:1500].replace("\n", "\n   "))


def peticion(cliente, metodo, ruta, cuerpo=None):
    try:
        resp = cliente.request(metodo, ruta, json=cuerpo)
    except httpx.HTTPError as error:
        print(f"   → no hubo respuesta de Google: {type(error).__name__}: {error}")
        return None
    mostrar(resp)
    return resp


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--crear", action="store_true", help="intenta crear una investigación mínima y la cancela")
    parser.add_argument("--base-url", default="https://generativelanguage.googleapis.com", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if not config.GEMINI_API_KEY:
        sys.exit("Falta GEMINI_API_KEY en el .env")
    print(f"Clave de Gemini API cargada ({len(config.GEMINI_API_KEY)} caracteres; no se muestra).")

    resumen = []
    with httpx.Client(
        base_url=args.base_url + "/v1beta",
        headers={"x-goog-api-key": config.GEMINI_API_KEY, "content-type": "application/json"},
        timeout=30,
    ) as c:
        # ---- 1) ¿La clave es válida? (no consume cuota de generación) ----
        print("\n[1/3] ¿Es válida la clave? (lista los modelos que ve)")
        r = peticion(c, "GET", "/models?pageSize=1000")
        if r is not None and r.status_code == 200:
            nombres = {m["name"].removeprefix("models/") for m in r.json().get("models", [])}
            print(f"   La clave ve {len(nombres)} modelos.")
            for etiqueta, modelo in (("MULTIMODAL_MODEL_ID", config.MULTIMODAL_MODEL_ID), ("TTS_MODEL_ID", config.TTS_MODEL_ID)):
                print(f"   {etiqueta} = {modelo}: {'disponible' if modelo in nombres else 'NO aparece en esta clave'}")
        resumen.append(("clave válida", r is not None and r.status_code == 200))

        # ---- 2) ¿Genera texto? (una llamada mínima) ----
        print(f"\n[2/3] ¿Puede generar texto con {config.MODELO_GENERATIVO}? (llamada mínima)")
        r2 = peticion(
            c, "POST", f"/models/{config.MODELO_GENERATIVO}:generateContent",
            {"contents": [{"parts": [{"text": "Responde solo: ok"}]}], "generationConfig": {"maxOutputTokens": 16}},
        )
        resumen.append(("generación de texto", r2 is not None and r2.status_code == 200))

        # ---- 3) Deep Research (solo con --crear) ----
        print("\n[3/3] Deep Research (agente)")
        if not args.crear:
            print("   Omitido. Usa --crear para probar la creación real (puede consumir presupuesto).")
        else:
            if input(f"   Esto intenta crear UNA investigación real con {config.DEEP_RESEARCH_AGENT_ID} "
                     "y cancelarla enseguida. ¿Continuar? (s/n) ").strip().lower() not in {"s", "si", "sí", "y"}:
                sys.exit("Cancelado.")
            r3 = peticion(
                c, "POST", "/interactions",
                {
                    "agent": config.DEEP_RESEARCH_AGENT_ID,
                    "input": "Resume en una frase qué es un juego de cartas coleccionables.",
                    "background": True,
                    "store": True,
                    "agent_config": {"type": "deep-research", "visualization": "off"},
                },
            )
            creada = r3 is not None and r3.status_code == 200
            resumen.append(("crear investigación", creada))
            if creada:
                id_ = r3.json().get("id")
                print(f"   Investigación creada: {id_}. Cancelando...")
                peticion(c, "POST", f"/interactions/{id_}/cancel")
                print("   Estado final:")
                peticion(c, "GET", f"/interactions/{id_}")

    print("\n========== RESUMEN ==========")
    for nombre, ok in resumen:
        print(f"  {'OK ' if ok else 'FALLA'}  {nombre}")
    print(
        "\nCómo leerlo:\n"
        "  · [1] falla (400/401/403): la clave no es válida o no tiene permisos.\n"
        "  · [1] y [2] bien pero [3] da 429: la clave funciona; el límite es del agente Deep Research\n"
        "    (cuota o plan de ese proyecto). Lee el mensaje de Google: dice la causa y a veces la espera.\n"
        "  · [2] también da 429: el límite afecta a toda la clave, no solo a Deep Research.\n"
        "  · [3] da 404/403: el agente no está disponible para esta clave o región."
    )


if __name__ == "__main__":
    main()
