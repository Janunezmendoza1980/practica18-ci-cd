"""
Clientes de Google GenAI y envoltorio de reintentos.

`llamar_gemini` es la función de la P11, con dos cambios: usa logging en
vez de print y la espera entre intentos se puede sustituir (para probarla
sin esperar de verdad).
"""

import logging
import time

from google import genai
from google.genai import types

import config
import consumo

log = logging.getLogger(__name__)


class ErrorConfiguracion(RuntimeError):
    """Falta una variable de entorno imprescindible."""


def cliente_general():
    """Cliente para CRAG, visión, audio, TTS y respuestas (Vertex o clave)."""
    opciones = types.HttpOptions(timeout=config.TIMEOUT_API_SEGUNDOS * 1000)

    if config.USAR_VERTEX:
        return genai.Client(
            vertexai=True,
            project=config.GOOGLE_CLOUD_PROJECT,
            location=config.GOOGLE_CLOUD_LOCATION,
            http_options=opciones,
        )

    if not config.GEMINI_API_KEY:
        raise ErrorConfiguracion("Falta GEMINI_API_KEY en el .env")
    return genai.Client(api_key=config.GEMINI_API_KEY, http_options=opciones)


def cliente_investigacion(base_url=None):
    """
    Cliente para Deep Research (Interactions API).

    El enunciado exige la clave de Gemini API, no las credenciales de
    Google Cloud, así que este cliente ignora USAR_VERTEX.
    """
    if not config.GEMINI_API_KEY:
        raise ErrorConfiguracion(
            "La investigación necesita GEMINI_API_KEY (Gemini API) en el .env"
        )
    return genai.Client(
        api_key=config.GEMINI_API_KEY,
        http_options=types.HttpOptions(
            base_url=base_url,   # solo se usa en las pruebas, con un servidor local
            timeout=config.TIMEOUT_API_SEGUNDOS * 1000,
            retry_options=types.HttpRetryOptions(
                attempts=config.REINTENTOS_HTTP_INVESTIGACION,
                # Sin el 429: ver comentario en config.CODIGOS_HTTP_REINTENTO.
                http_status_codes=config.CODIGOS_HTTP_REINTENTO,
            ),
        ),
    )

def _ejecutar_gemini_con_traza(tipo, funcion, modelo, intento):
    traza = None
    try:
        from langsmith import get_current_run_tree

        padre = get_current_run_tree()
        if padre is not None:
            traza = padre.create_child(
                name=tipo,
                run_type="llm",
                inputs={"modelo": modelo, "intento": intento},
            )
            traza.add_metadata({
                "ls_provider": "google_vertexai" if config.USAR_VERTEX else "google_genai",
                "ls_model_name": modelo or "desconocido",
            })
            traza.post()
    except Exception:
        traza = None
        log.debug("No se pudo iniciar la traza de Gemini", exc_info=True)

    error_traza = None
    try:
        resultado = funcion()
    except Exception as error:
        error_traza = type(error).__name__
        codigo = getattr(error, "code", None)
        if isinstance(codigo, int):
            error_traza += f" (HTTP {codigo})"
        raise
    else:
        if traza is not None:
            try:
                modelo_real = modelo or getattr(resultado, "model_version", None)
                if modelo_real:
                    traza.add_metadata({"ls_model_name": modelo_real})

                uso = consumo.uso_de_respuesta(resultado)
                if uso.get("nota"):
                    traza.add_metadata({"nota_consumo": uso["nota"]})

                entrada = uso.get("entrada")
                salida = uso.get("salida")
                if entrada is not None and salida is not None:
                    razonamiento = uso.get("razonamiento") or 0
                    salida_total = salida + razonamiento
                    detalle = {
                        "input_tokens": entrada,
                        "output_tokens": salida_total,
                        "total_tokens": entrada + salida_total,
                    }
                    if razonamiento:
                        detalle["output_token_details"] = {"reasoning": razonamiento}

                    coste = consumo.calcular_coste(modelo_real, uso)
                    if coste is not None:
                        solo_entrada = dict(uso, salida=0, razonamiento=0)
                        coste_entrada = consumo.calcular_coste(modelo_real, solo_entrada)
                        if coste_entrada is not None:
                            detalle["input_cost"] = coste_entrada
                            detalle["output_cost"] = max(0.0, coste - coste_entrada)
                        traza.add_metadata({"coste_estimado_usd": coste})

                    traza.set(usage_metadata=detalle)
            except Exception:
                log.debug("No se pudo anotar el uso en LangSmith", exc_info=True)
        return resultado
    finally:
        if traza is not None:
            try:
                traza.end(error=error_traza)
                traza.patch()
            except Exception:
                log.debug("No se pudo cerrar la traza de Gemini", exc_info=True)


def llamar_gemini(tipo, funcion, max_intentos=None, dormir=time.sleep, *, modelo=None):
    """
    Ejecuta `funcion()` con reintentos y espera creciente.

    Cada llamada que SÍ responde se anota en `consumo` (modelo, tokens y
    coste). Los intentos fallidos no consumen tokens y no se anotan.
    """
    max_intentos = max_intentos or config.MAX_INTENTOS_API

    for intento in range(1, max_intentos + 1):
        inicio = time.perf_counter()
        try:
            resultado = _ejecutar_gemini_con_traza(tipo, funcion, modelo, intento)
            consumo.registrar_respuesta(tipo, modelo, resultado)
            log.info(
                "[API] %s: intento %d/%d OK (%.2f s)",
                tipo, intento, max_intentos, time.perf_counter() - inicio,
            )
            return resultado

        except Exception as error:
            log.warning(
                "[API] %s: intento %d/%d falló (%.2f s): %s",
                tipo, intento, max_intentos, time.perf_counter() - inicio, error,
            )
            if intento == max_intentos:
                raise

            # Una cuota diaria agotada no se arregla reintentando.
            texto = str(error)
            if getattr(error, "code", None) == 429 and (
                "PerDay" in texto or "per day" in texto
            ):
                raise

            dormir(2 * intento)
