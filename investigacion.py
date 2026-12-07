"""
Investigación asíncrona con Gemini Deep Research (Interactions API).

Ciclo (el que describe el guion del profesor y comprobado en el SDK):

  1. CREAR  : interactions.create(agent=..., background=True) -> devuelve un id
              enseguida; la investigación sigue en los servidores de Google.
  2. GUARDAR: el id se guarda YA en el estado del grafo (checkpoint). Si el
              proceso muere, el id sigue ahí.
  3. CONSULTAR: interactions.get(id) las veces que haga falta, con un máximo
              de intentos y de tiempo. Consultar NO crea nada nuevo ni cuesta
              otra investigación.
  4. RENDIRSE sin perder nada: si se agota la espera, el estado es "timeout"
              (local). Eso no cancela la tarea remota; se puede volver a
              consultar el mismo id más tarde.
"""

import json
import logging
import time
from datetime import datetime, timezone

import config
import consumo
from modelos import EstadoInvestigacion

log = logging.getLogger(__name__)


def construir_prompt(consulta, juego=None):
    contexto = f" (juego: {juego})" if juego else ""
    return (
        "Investiga con fuentes verificables y actuales la siguiente cuestión sobre "
        f"juegos de cartas coleccionables{contexto}. Responde en español, con un "
        "informe breve, distingue lo comprobado de lo dudoso y enumera las fuentes.\n\n"
        f"Cuestión: {consulta}"
    )


# --------------------------------------------------
# 1) CREAR
# --------------------------------------------------

def describir_error(error):
    """
    Resume un error de la API de Google en una frase útil: código, estado,
    mensaje de Google y, si la hay, la espera que sugiere. Sin esto, un 429
    se vería solo como «Error code: 429 - {...}» o, peor, no se vería.
    """
    codigo = getattr(error, "status_code", None) or getattr(error, "code", None)
    cuerpo = getattr(error, "body", None) or getattr(error, "response_json", None)

    estado = detalle = None
    if isinstance(cuerpo, dict):
        interno = cuerpo["error"] if isinstance(cuerpo.get("error"), dict) else cuerpo
        estado, detalle = interno.get("status"), interno.get("message")

    cabeceras = getattr(getattr(error, "response", None), "headers", None) or {}
    espera = None
    try:
        if cabeceras.get("retry-after-ms"):
            espera = float(cabeceras["retry-after-ms"]) / 1000
        elif cabeceras.get("retry-after"):
            espera = float(cabeceras["retry-after"])
    except (TypeError, ValueError):
        espera = None

    partes = [f"HTTP {codigo}" if codigo else type(error).__name__]
    if estado:
        partes.append(str(estado))
    texto = " ".join(partes) + (f": {str(detalle)[:300]}" if detalle else f": {str(error)[:300]}")
    if espera is not None:
        texto += f" · Google sugiere esperar {espera:.0f} s"
    if codigo == 429:
        texto += " · es un límite de uso/cuota de la clave GEMINI_API_KEY (no del código)"
    return texto


def iniciar(cliente, consulta, juego=None):
    """Lanza la investigación en segundo plano y devuelve su id."""
    try:
        interaccion = cliente.interactions.create(
            agent=config.DEEP_RESEARCH_AGENT_ID,
            input=construir_prompt(consulta, juego),
            background=True,
            store=True,
            agent_config={"type": "deep-research", "visualization": "off"},
        )
    except Exception as error:
        # El error ya llega descrito (código, motivo de Google y espera sugerida).
        raise RuntimeError(describir_error(error)) from error
    if not getattr(interaccion, "id", None):
        raise RuntimeError("Google no devolvió un id de interacción.")
    log.info(
    "[Deep Research] Investigación creada. ID: %s",
    interaccion.id
    )
    return interaccion.id


# --------------------------------------------------
# 3) CONSULTAR (sin crear nada)
# --------------------------------------------------

def _anotar_consumo(estado):
    """
    Anota el uso de la investigación cuando termina. La clave es el id: si se
    vuelve a consultar la misma (/estado), se enseña pero no se suma otra vez.
    """
    if estado.uso is not None:
        consumo.registro.anotar(
            "Deep Research (total)", config.DEEP_RESEARCH_AGENT_ID, estado.uso,
            clave=f"interaccion:{estado.id}",
        )


def _extraer_fuentes(interaccion):
    """
    Busca URLs en la respuesta de forma genérica (cualquier dict con 'url').
    Es un intento razonable, no un contrato: la estructura exacta de los
    pasos puede cambiar entre versiones del agente.
    """
    try:
        datos = interaccion.model_dump()
    except AttributeError:
        return []

    fuentes, vistas = [], set()

    def recorrer(nodo):
        if isinstance(nodo, dict):
            url = nodo.get("url")
            if isinstance(url, str) and url.startswith("http") and url not in vistas:
                vistas.add(url)
                fuentes.append({"url": url, "titulo": nodo.get("title")})
            for valor in nodo.values():
                recorrer(valor)
        elif isinstance(nodo, list):
            for elemento in nodo:
                recorrer(elemento)

    recorrer(datos)
    return fuentes


def consultar_una_vez(cliente, id_interaccion):
    interaccion = cliente.interactions.get(id_interaccion)
    errores = [str(e) for e in (getattr(interaccion, "errors", None) or [])]
    return EstadoInvestigacion(
        id=id_interaccion,
        estado=str(interaccion.status),
        texto=(getattr(interaccion, "output_text", None) or "").strip(),
        fuentes=_extraer_fuentes(interaccion),
        errores=errores,
        uso=consumo.uso_de_interaccion(interaccion),
    )


def esperar(
    cliente,
    id_interaccion,
    max_intentos=None,
    max_segundos=None,
    intervalo=None,
    dormir=time.sleep,
    reloj=time.monotonic,
):
    """
    Consulta el mismo id hasta que termine o se agote el número de intentos
    o el tiempo total. Un fallo de red al consultar cuenta como intento
    fallido, no tumba la espera.
    """
    max_intentos = max_intentos or config.INVESTIGACION_MAX_INTENTOS
    max_segundos = max_segundos or config.INVESTIGACION_MAX_SEGUNDOS
    intervalo = intervalo if intervalo is not None else config.INVESTIGACION_INTERVALO

    inicio = reloj()
    ultimo = EstadoInvestigacion(id=id_interaccion, estado="in_progress")

    for intento in range(1, max_intentos + 1):
        
        print(
        f"\n[Deep Research] Consultando "
        f"{intento}/{max_intentos}..."
        )
        
        try:
            ultimo = consultar_una_vez(cliente, id_interaccion)
            log.info(
                "[Deep Research] Consulta %d/%d | Estado: %s",
                intento,
                max_intentos,
                ultimo.estado
            )
            if ultimo.final:
                _anotar_consumo(ultimo)
                return ultimo
        except Exception as error:
            log.warning("Consulta %d/%d falló: %s", intento, max_intentos, error)
            ultimo.errores = [f"consulta fallida: {error}"]

        quedan_intentos = intento < max_intentos
        cabe_otra_espera = (reloj() - inicio) + intervalo <= max_segundos
        if not (quedan_intentos and cabe_otra_espera):
            break
        dormir(intervalo)

    # Espera agotada: la tarea remota puede seguir viva. El id se conserva.
    ultimo.estado = "timeout"
    return ultimo


# --------------------------------------------------
# RESULTADO GUARDADO (para reutilizarlo en la demo sin volver a gastar)
# --------------------------------------------------

def guardar_resultado(estado, consulta, directorio=None):
    directorio = directorio or config.DIR_RESULTADOS
    directorio.mkdir(parents=True, exist_ok=True)
    ruta = directorio / f"{estado.id}.json"
    ruta.write_text(
        json.dumps(
            {
                "interaction_id": estado.id,
                "estado": estado.estado,
                "consulta": consulta,
                "informe": estado.texto,
                "fuentes": estado.fuentes,
                "errores": estado.errores,
                "guardado_en": datetime.now(timezone.utc).isoformat(),
                "nota": "Resultado de una ejecución real anterior; no es una simulación.",
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return ruta


def cargar_resultado(id_interaccion, directorio=None):
    ruta = (directorio or config.DIR_RESULTADOS) / f"{id_interaccion}.json"
    return json.loads(ruta.read_text(encoding="utf-8"))
