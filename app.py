"""
Interfaz web (Streamlit) del asistente de reglas TCG.

Cómo está organizada la navegación (y por qué):

* `st.session_state.thread_id` es la ÚNICA fuente de verdad de qué
  conversación está abierta. Nada más decide el hilo activo.
* Abrir, crear y borrar conversaciones se hace con callbacks `on_click`.
  Los callbacks se ejecutan antes de dibujar la página, así que no hace falta
  ningún `st.rerun()` en la barra lateral. Esto es importante: el valor de
  `st.chat_input` solo existe durante UNA ejecución del script; un `st.rerun()`
  anterior a su procesado lo descarta y la pregunta «se pierde».
* Una conversación nueva es un BORRADOR: no se guarda en el catálogo hasta que
  se envía el primer mensaje. Así no se acumulan conversaciones vacías.
* El hilo activo se guarda también en la URL (`?hilo=...`) para que recargar la
  página no te saque de la conversación.
"""

import inspect
import json
import logging
import re
import shutil
import uuid
from datetime import date, datetime
from pathlib import Path

import streamlit as st
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

import config
import consumo
from grafo import construir_grafo
from servicios import servicios_reales


# ------------------------------------------------------------
# CONFIGURACIÓN DE LA PÁGINA
# ------------------------------------------------------------

st.set_page_config(
    page_title="Asistente de reglas TCG",
    page_icon="🎴",
    layout="centered",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
/* En pantallas estrechas Streamlit apila las columnas; en la barra lateral
   el título y la papelera deben seguir en la misma fila. */
section[data-testid="stSidebar"] [data-testid="stHorizontalBlock"] {
    flex-wrap: nowrap !important;
    align-items: center;
}
section[data-testid="stSidebar"] [data-testid="stColumn"] {
    min-width: 0 !important;
}
/* Lista de conversaciones: título alineado a la izquierda y en una línea. */
section[data-testid="stSidebar"] [class*="st-key-abrir_"] button {
    justify-content: flex-start;
    text-align: left;
}
section[data-testid="stSidebar"] [class*="st-key-abrir_"] button > div {
    min-width: 0;
    width: 100%;
}
section[data-testid="stSidebar"] [class*="st-key-abrir_"] button p {
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
    text-align: left;
}
/* Papelera discreta hasta que se pasa el ratón por encima. */
section[data-testid="stSidebar"] [class*="st-key-borrar_"] button {
    opacity: 0.45;
}
section[data-testid="stSidebar"] [class*="st-key-borrar_"] button:hover {
    opacity: 1;
}
/* Etiquetas de grupo (Hoy, Ayer...) */
section[data-testid="stSidebar"] .grupo-conversaciones {
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    opacity: 0.6;
    margin: 0.9rem 0 0.1rem 0.25rem;
}
</style>
""",
    unsafe_allow_html=True,
)

logging.basicConfig(level=logging.INFO)


# Compatibilidad entre versiones de Streamlit: `width="stretch"` sustituye a
# `use_container_width=True` en las versiones recientes.
if "width" in inspect.signature(st.button).parameters:
    ANCHO_COMPLETO = {"width": "stretch"}
else:  # pragma: no cover - versiones antiguas
    ANCHO_COMPLETO = {"use_container_width": True}

PARAMETROS_CHAT_INPUT = inspect.signature(st.chat_input).parameters

TITULO_BORRADOR = "Nueva conversación"
AVATAR_ASISTENTE = "🎴"
EXTENSIONES_IMAGEN = {".png", ".jpg", ".jpeg", ".webp"}
# El grafo solo admite WAV (ver multimodal.validar_audio).
EXTENSIONES_AUDIO = {".wav"}

SUGERENCIAS = [
    "¿Puede una criatura atacar el turno en que entra al campo?",
    "¿Está prohibido el Dragón de Cristal en Magic?",
    "¿Cuántas cartas debe tener un mazo?",
]


# ------------------------------------------------------------
# ALMACENAMIENTO DE CONVERSACIONES
# ------------------------------------------------------------

DIRECTORIO_CONVERSACIONES = config.RUTA_CHECKPOINTS.parent / "conversaciones"
ARCHIVO_CATALOGO = DIRECTORIO_CONVERSACIONES / "catalogo.json"

DIRECTORIO_CONVERSACIONES.mkdir(parents=True, exist_ok=True)

# El identificador acaba formando parte de rutas del disco y viene de la URL:
# solo se aceptan los que genera `nuevo_id()`.
ID_VALIDO = re.compile(r"^web-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")


def nuevo_id():
    return "web-" + str(uuid.uuid4())


def directorio_conversacion(thread_id):
    """Carpeta de una conversación; rechaza identificadores sospechosos."""
    if not ID_VALIDO.match(thread_id or ""):
        raise ValueError(f"Identificador de conversación no válido: {thread_id!r}")
    return DIRECTORIO_CONVERSACIONES / thread_id


# ------------------------------------------------------------
# CARGA DEL ASISTENTE
# ------------------------------------------------------------

@st.cache_resource
def cargar_asistente():
    """
    Mantiene abierto el checkpointer SQLite durante toda
    la ejecución de Streamlit.
    """
    config.RUTA_CHECKPOINTS.parent.mkdir(parents=True, exist_ok=True)

    contexto_saver = SqliteSaver.from_conn_string(str(config.RUTA_CHECKPOINTS))
    saver = contexto_saver.__enter__()

    grafo = construir_grafo(servicios_reales(), checkpointer=saver)

    return grafo, saver, contexto_saver


grafo, saver, contexto_saver = cargar_asistente()


# ------------------------------------------------------------
# CATÁLOGO E HISTORIAL (en disco)
# ------------------------------------------------------------

def cargar_catalogo():
    """Recupera el catálogo de conversaciones."""
    if not ARCHIVO_CATALOGO.exists():
        return []

    try:
        with open(ARCHIVO_CATALOGO, "r", encoding="utf-8") as archivo:
            catalogo = json.load(archivo)
    except (json.JSONDecodeError, OSError):
        return []

    return [c for c in catalogo if isinstance(c, dict) and c.get("thread_id")]


def guardar_catalogo(catalogo):
    """Guarda el catálogo de conversaciones."""
    temporal = ARCHIVO_CATALOGO.with_suffix(".tmp")

    with open(temporal, "w", encoding="utf-8") as archivo:
        json.dump(catalogo, archivo, ensure_ascii=False, indent=2)

    temporal.replace(ARCHIVO_CATALOGO)


def conversacion_registrada(thread_id):
    return any(c["thread_id"] == thread_id for c in cargar_catalogo())


def registrar_conversacion(thread_id, titulo=None):
    """Registra una conversación o actualiza sus datos."""
    catalogo = cargar_catalogo()
    ahora = datetime.now().isoformat(timespec="seconds")

    conversacion = next((c for c in catalogo if c["thread_id"] == thread_id), None)

    if conversacion is None:
        catalogo.append({
            "thread_id": thread_id,
            "titulo": titulo or TITULO_BORRADOR,
            "created_at": ahora,
            "updated_at": ahora,
        })
    else:
        if titulo:
            conversacion["titulo"] = titulo
        conversacion["updated_at"] = ahora

    guardar_catalogo(catalogo)


def ruta_historial(thread_id):
    return directorio_conversacion(thread_id) / "historial.json"


def cargar_historial(thread_id):
    """Recupera los mensajes de una conversación."""
    try:
        ruta = ruta_historial(thread_id)
    except ValueError:
        return []

    if not ruta.exists():
        return []

    try:
        with open(ruta, "r", encoding="utf-8") as archivo:
            return json.load(archivo)
    except (json.JSONDecodeError, OSError):
        return []


def guardar_historial(thread_id, mensajes, titulo=None):
    """Guarda los mensajes de una conversación (y la registra en el catálogo)."""
    ruta = ruta_historial(thread_id)
    ruta.parent.mkdir(parents=True, exist_ok=True)

    temporal = ruta.with_suffix(".tmp")

    with open(temporal, "w", encoding="utf-8") as archivo:
        json.dump(mensajes, archivo, ensure_ascii=False, indent=2, default=str)

    temporal.replace(ruta)

    registrar_conversacion(thread_id, titulo)


def _guardar_adjunto(archivo, thread_id, subcarpeta, prefijo):
    directorio = directorio_conversacion(thread_id) / subcarpeta
    directorio.mkdir(parents=True, exist_ok=True)

    extension = Path(archivo.name).suffix.lower()
    ruta = directorio / f"{prefijo}_{uuid.uuid4().hex}{extension}"
    ruta.write_bytes(archivo.getvalue())

    return str(ruta)


def guardar_imagen_conversacion(archivo, thread_id):
    """Guarda una imagen dentro de la carpeta de su conversación."""
    return _guardar_adjunto(archivo, thread_id, "imagenes", "imagen")


def guardar_audio_conversacion(archivo, thread_id):
    """
    Guarda el audio de la pregunta junto a su conversación. (Antes iba a un
    archivo temporal que el sistema podía borrar mientras el estado del grafo
    seguía apuntando a él.)
    """
    return _guardar_adjunto(archivo, thread_id, "audios", "audio")


def eliminar_conversacion(thread_id):
    """Elimina una conversación y sus datos asociados."""
    directorio = directorio_conversacion(thread_id)  # valida el id

    # 1. Checkpoints y escrituras de LangGraph (la memoria del hilo).
    saver.delete_thread(thread_id)

    # 2. Su carpeta (historial, imágenes y audios).
    if directorio.exists():
        shutil.rmtree(directorio)

    # 3. El catálogo.
    guardar_catalogo([c for c in cargar_catalogo() if c["thread_id"] != thread_id])


def limpiar_conversaciones_vacias():
    """
    Quita del catálogo las conversaciones sin mensajes (restos de versiones
    anteriores, que guardaban un hilo vacío cada vez que se abría la web).
    """
    mantener = []

    for c in cargar_catalogo():
        if cargar_historial(c["thread_id"]):
            mantener.append(c)
            continue

        try:
            directorio = directorio_conversacion(c["thread_id"])
        except ValueError:
            continue  # entrada corrupta: se descarta sin tocar el disco

        if directorio.exists():
            shutil.rmtree(directorio, ignore_errors=True)

    if len(mantener) != len(cargar_catalogo()):
        guardar_catalogo(mantener)


def hilo_mas_reciente_creado(catalogo):
    """El hilo con `created_at` más alto, o None si no queda ninguno."""
    if not catalogo:
        return None
    return max(catalogo, key=lambda c: c.get("created_at", ""))["thread_id"]


def recuperar_confirmacion(thread_id):
    """Comprueba si una conversación tiene una interrupción pendiente."""
    cfg = {"configurable": {"thread_id": thread_id}}

    st.session_state.pendiente = None

    try:
        snapshot = grafo.get_state(cfg)
    except Exception:
        return

    if not snapshot or not snapshot.tasks:
        return

    for tarea in snapshot.tasks:
        if tarea.interrupts:
            st.session_state.pendiente = tarea.interrupts[0].value
            return


# ------------------------------------------------------------
# NAVEGACIÓN (callbacks: se ejecutan ANTES de dibujar la página)
# ------------------------------------------------------------

def abrir_conversacion(thread_id):
    st.session_state.thread_id = thread_id
    st.session_state.mensajes = cargar_historial(thread_id)
    st.session_state.confirmar_borrado_id = None
    recuperar_confirmacion(thread_id)


def nueva_conversacion():
    """Abre un borrador vacío. No se guarda hasta que se envía algo."""
    st.session_state.confirmar_borrado_id = None

    # Si ya estamos en un borrador vacío no hace falta crear otro.
    if (
        not st.session_state.mensajes
        and not conversacion_registrada(st.session_state.thread_id)
    ):
        return

    st.session_state.thread_id = nuevo_id()
    st.session_state.mensajes = []
    st.session_state.pendiente = None


def pedir_borrado(thread_id):
    st.session_state.confirmar_borrado_id = thread_id


def cancelar_borrado():
    st.session_state.confirmar_borrado_id = None


def eliminar_y_navegar(thread_id):
    """
    Borra una conversación. Si era la abierta, pasa a la última creada de las
    que quedan; solo si no queda ninguna se abre un borrador nuevo.
    """
    st.session_state.confirmar_borrado_id = None

    try:
        eliminar_conversacion(thread_id)
    except Exception as error:
        st.session_state.aviso = ("error", f"No se pudo eliminar la conversación: {error}")
        return

    st.session_state.aviso = ("ok", "Conversación eliminada.")

    if thread_id != st.session_state.thread_id:
        return  # borrar otra no mueve la que estás viendo

    siguiente = hilo_mas_reciente_creado(cargar_catalogo())

    if siguiente:
        abrir_conversacion(siguiente)
    else:
        st.session_state.thread_id = nuevo_id()
        st.session_state.mensajes = []
        st.session_state.pendiente = None


def usar_sugerencia(texto):
    st.session_state.entrada_pendiente = texto


# ------------------------------------------------------------
# ESTADO DE LA INTERFAZ
# ------------------------------------------------------------

def iniciar_sesion():
    """
    Primera ejecución de una sesión: decide qué conversación abrir.
    Prioridad: la de la URL (`?hilo=`), la última usada y, si no hay ninguna,
    un borrador vacío.
    """
    limpiar_conversaciones_vacias()

    catalogo = cargar_catalogo()
    pedido = st.query_params.get("hilo")

    if pedido and ID_VALIDO.match(pedido):
        thread_id = pedido
    elif catalogo:
        thread_id = max(catalogo, key=lambda c: c.get("updated_at", ""))["thread_id"]
    else:
        thread_id = nuevo_id()

    st.session_state.thread_id = thread_id
    st.session_state.mensajes = cargar_historial(thread_id)
    recuperar_confirmacion(thread_id)


if "thread_id" not in st.session_state:
    st.session_state.pendiente = None
    iniciar_sesion()

st.session_state.setdefault("mensajes", [])
st.session_state.setdefault("pendiente", None)
st.session_state.setdefault("quiere_voz", False)
st.session_state.setdefault("confirmar_borrado_id", None)
st.session_state.setdefault("entrada_pendiente", None)
st.session_state.setdefault("aviso", None)

# El hilo activo va en la URL: recargar la página no te saca de la conversación.
if st.query_params.get("hilo") != st.session_state.thread_id:
    st.query_params["hilo"] = st.session_state.thread_id


# ------------------------------------------------------------
# FUNCIONES DEL GRAFO
# ------------------------------------------------------------

def invocar(entrada, cfg):
    """Invoca el grafo y devuelve el resultado o la interrupción."""
    return grafo.invoke(entrada, cfg)


def procesar_resultado(resultado):
    """Gestiona la respuesta final o una petición de confirmación."""
    if "__interrupt__" in resultado:
        st.session_state.pendiente = resultado["__interrupt__"][0].value
        return

    st.session_state.pendiente = None

    st.session_state.mensajes.append({
        "role": "assistant",
        "content": resultado.get("respuesta") or "(sin respuesta)",
        "fuentes": resultado.get("fuentes") or [],
        "ruta_resultado": resultado.get("ruta_resultado"),
        "ruta_audio_salida": resultado.get("ruta_audio_salida"),
        "resumen_voz": resultado.get("resumen_voz"),
        "textos_imagenes": resultado.get("textos_imagenes") or [],
        "texto_audio": resultado.get("texto_audio"),
    })

    guardar_historial(st.session_state.thread_id, st.session_state.mensajes)


def reanudar(decision):
    """Reanuda el grafo después de una confirmación del usuario."""
    cfg = {"configurable": {"thread_id": st.session_state.thread_id}}
    resultado = grafo.invoke(Command(resume=decision), cfg)
    procesar_resultado(resultado)


def titulo_desde(texto, hay_imagenes, hay_audio):
    """El título de una conversación sale de su primer mensaje."""
    titulo = (texto or "").replace("\n", " ").strip()

    if not titulo:
        titulo = "Consulta con imagen" if hay_imagenes else "Nota de voz"

    return titulo[:55] + "..." if len(titulo) > 55 else titulo


def preparar_turno(texto, imagenes, audio):
    """
    Guarda la pregunta del usuario (y sus adjuntos) y devuelve la entrada del
    grafo. La conversación entra en el catálogo con este primer mensaje.
    """
    thread_id = st.session_state.thread_id
    era_borrador = not conversacion_registrada(thread_id)

    rutas_imagenes = [guardar_imagen_conversacion(a, thread_id) for a in imagenes]
    ruta_audio = guardar_audio_conversacion(audio, thread_id) if audio else None

    st.session_state.mensajes.append({
        "role": "user",
        "content": texto,
        "imagenes": rutas_imagenes,
        "audio": ruta_audio,
    })

    guardar_historial(
        thread_id,
        st.session_state.mensajes,
        titulo=titulo_desde(texto, bool(rutas_imagenes), bool(ruta_audio)) if era_borrador else None,
    )

    consumo.registro.nuevo_turno()

    return {
        "pregunta": texto,
        "rutas_imagenes": rutas_imagenes,
        "ruta_audio": ruta_audio,
        "quiere_voz": st.session_state.quiere_voz,
    }


def separar_adjuntos(valor):
    """
    Normaliza lo que devuelve `st.chat_input` (texto o texto + archivos + audio)
    en (texto, imágenes, audio).
    """
    if valor is None:
        return None

    if isinstance(valor, str):
        return valor, [], None

    texto = getattr(valor, "text", "") or ""
    imagenes, audio = [], getattr(valor, "audio", None)

    for archivo in getattr(valor, "files", None) or []:
        extension = Path(archivo.name).suffix.lower()

        if extension in EXTENSIONES_IMAGEN:
            imagenes.append(archivo)
        elif extension in EXTENSIONES_AUDIO and audio is None:
            audio = archivo
        else:
            st.toast(f"Se ha ignorado «{archivo.name}»: formato no admitido.", icon="⚠️")

    return texto, imagenes, audio


def escapar_markdown(texto):
    return re.sub(r"([\\`*_{}\[\]()#+\-.!|<>~$:])", r"\\\1", texto or "")


# ------------------------------------------------------------
# BARRA LATERAL
# ------------------------------------------------------------

def etiqueta_grupo(iso):
    try:
        dias = (date.today() - datetime.fromisoformat(iso).date()).days
    except (TypeError, ValueError):
        return "Anteriores"

    if dias <= 0:
        return "Hoy"
    if dias == 1:
        return "Ayer"
    if dias <= 7:
        return "Últimos 7 días"
    return "Anteriores"


def fila_conversacion(conversacion, activa):
    thread_id = conversacion["thread_id"]
    titulo = conversacion.get("titulo") or TITULO_BORRADOR

    if st.session_state.confirmar_borrado_id == thread_id:
        with st.container(border=True):
            st.markdown("**¿Eliminar esta conversación?**")
            st.caption(
                f"«{escapar_markdown(titulo)}». Se borrarán sus mensajes, "
                "imágenes, audios y memoria."
            )

            col_si, col_no = st.columns(2)
            col_si.button(
                "Eliminar", key=f"si_borrar_{thread_id}", type="primary",
                on_click=eliminar_y_navegar, args=(thread_id,), **ANCHO_COMPLETO,
            )
            col_no.button(
                "Cancelar", key=f"no_borrar_{thread_id}",
                on_click=cancelar_borrado, **ANCHO_COMPLETO,
            )
        return

    col_titulo, col_borrar = st.columns([6, 1], vertical_alignment="center", gap="small")

    col_titulo.button(
        escapar_markdown(titulo),
        key=f"abrir_{thread_id}",
        type="secondary" if activa else "tertiary",
        help=titulo,
        on_click=abrir_conversacion,
        args=(thread_id,),
        **ANCHO_COMPLETO,
    )
    col_borrar.button(
        "🗑️", key=f"borrar_{thread_id}", type="tertiary",
        help="Eliminar conversación", on_click=pedir_borrado, args=(thread_id,),
    )


with st.sidebar:
    st.markdown("## 🎴 Asistente TCG")

    st.button(
        "✏️ Nueva conversación",
        key="nueva_conversacion",
        type="primary",
        on_click=nueva_conversacion,
        **ANCHO_COMPLETO,
    )

    catalogo = sorted(cargar_catalogo(), key=lambda c: c.get("updated_at", ""), reverse=True)
    activo = st.session_state.thread_id
    es_borrador = not any(c["thread_id"] == activo for c in catalogo)

    # El borrador aún no está en el catálogo: se muestra para saber dónde estás.
    if es_borrador:
        st.markdown('<div class="grupo-conversaciones">Ahora</div>', unsafe_allow_html=True)
        col_titulo, _ = st.columns([6, 1])
        col_titulo.button(
            TITULO_BORRADOR, key="abrir_borrador", type="secondary",
            disabled=True, **ANCHO_COMPLETO,
        )

    grupo_anterior = None

    for conversacion in catalogo:
        grupo = etiqueta_grupo(conversacion.get("updated_at"))

        if grupo != grupo_anterior:
            st.markdown(
                f'<div class="grupo-conversaciones">{grupo}</div>',
                unsafe_allow_html=True,
            )
            grupo_anterior = grupo

        fila_conversacion(conversacion, activa=conversacion["thread_id"] == activo)

    if not catalogo and not es_borrador:
        st.caption("Todavía no hay conversaciones guardadas.")

    st.divider()

    with st.expander("⚙️ Ajustes"):
        st.toggle(
            "🔊 Responder también por voz",
            key="quiere_voz",
            help="Genera un audio de máximo 3 frases con la respuesta.",
        )
        st.caption("Identificador del hilo")
        st.code(st.session_state.thread_id, language=None)
        st.caption("La memoria de cada conversación se conserva en SQLite.")


# ------------------------------------------------------------
# ENTRADA DEL USUARIO
# ------------------------------------------------------------

opciones_entrada = {"disabled": bool(st.session_state.pendiente)}

if "accept_file" in PARAMETROS_CHAT_INPUT:
    opciones_entrada["accept_file"] = "multiple"
    opciones_entrada["file_type"] = sorted(
        e.lstrip(".") for e in EXTENSIONES_IMAGEN | EXTENSIONES_AUDIO
    )

if "accept_audio" in PARAMETROS_CHAT_INPUT:
    opciones_entrada["accept_audio"] = True

valor_chat = st.chat_input(
    "Pregunta sobre reglas, cartas o banlists…  (📎 imágenes · 🎤 voz)",
    **opciones_entrada,
)

entrada_usuario = separar_adjuntos(valor_chat)

if entrada_usuario is None and st.session_state.entrada_pendiente:
    entrada_usuario = (st.session_state.entrada_pendiente, [], None)

st.session_state.entrada_pendiente = None

entrada_grafo = None

if entrada_usuario is not None:
    texto, imagenes, audio = entrada_usuario

    if st.session_state.pendiente:
        st.toast("Resuelve primero la confirmación pendiente.", icon="⚠️")
    elif texto.strip() or imagenes or audio:
        entrada_grafo = preparar_turno(texto, imagenes, audio)


# ------------------------------------------------------------
# CABECERA
# ------------------------------------------------------------

if st.session_state.aviso:
    nivel, mensaje_aviso = st.session_state.aviso
    st.session_state.aviso = None
    (st.error if nivel == "error" else st.toast)(mensaje_aviso)

titulo_actual = next(
    (
        c.get("titulo")
        for c in cargar_catalogo()
        if c["thread_id"] == st.session_state.thread_id
    ),
    TITULO_BORRADOR,
)

conversacion_vacia = not st.session_state.mensajes

if conversacion_vacia:
    st.markdown("# 🎴 Asistente de reglas TCG")
    st.caption(
        "Consulta reglas, cartas, banlists e investigaciones "
        "sobre juegos de cartas coleccionables."
    )
else:
    st.subheader(titulo_actual, anchor=False)


# ------------------------------------------------------------
# PANTALLA DE BIENVENIDA
# ------------------------------------------------------------

if conversacion_vacia and not st.session_state.pendiente:
    st.markdown("##### Prueba con una pregunta")

    for i, sugerencia in enumerate(SUGERENCIAS):
        st.button(
            f"💬 {sugerencia}",
            key=f"sugerencia_{i}",
            on_click=usar_sugerencia,
            args=(sugerencia,),
            **ANCHO_COMPLETO,
        )

    st.caption(
        "También puedes adjuntar fotos de cartas con 📎 o hacerme la pregunta "
        "grabando tu voz con 🎤."
    )


# ------------------------------------------------------------
# HISTORIAL DEL CHAT
# ------------------------------------------------------------

def mostrar_mensaje(mensaje):
    es_asistente = mensaje["role"] == "assistant"

    with st.chat_message(mensaje["role"], avatar=AVATAR_ASISTENTE if es_asistente else None):

        if mensaje.get("content"):
            st.markdown(mensaje["content"])

        # Adjuntos de la pregunta del usuario
        imagenes = [r for r in mensaje.get("imagenes") or [] if Path(r).exists()]

        if imagenes:
            columnas = st.columns(min(len(imagenes), 4))

            for i, ruta in enumerate(imagenes):
                with columnas[i % len(columnas)]:
                    st.image(ruta, width=160)

        ruta_audio_usuario = mensaje.get("audio")

        if ruta_audio_usuario and Path(ruta_audio_usuario).exists():
            st.audio(ruta_audio_usuario)

        if not es_asistente:
            return

        # Información adicional de las respuestas del asistente
        if mensaje.get("textos_imagenes"):
            with st.expander("Descripción de las imágenes"):
                for i, texto in enumerate(mensaje["textos_imagenes"], start=1):
                    st.markdown(f"**Imagen {i}**")
                    st.write(texto)

        if mensaje.get("texto_audio"):
            with st.expander("Transcripción del audio"):
                st.write(mensaje["texto_audio"])

        fuentes = mensaje.get("fuentes") or []

        if fuentes:
            with st.expander(f"Fuentes consultadas ({len(fuentes)})"):
                for fuente in fuentes:
                    if "documento" in fuente:
                        st.write(
                            f"📄 {fuente['documento']} "
                            f"(pág. {fuente['paginas']}, chunk {fuente['chunk']})"
                        )
                    else:
                        titulo = fuente.get("titulo") or "Fuente"
                        url = fuente.get("url")

                        if url:
                            st.markdown(f"- [{titulo}]({url})")
                        else:
                            st.write(titulo)

        if mensaje.get("ruta_resultado"):
            st.info(f"Informe guardado en: {mensaje['ruta_resultado']}")

        if mensaje.get("resumen_voz"):
            st.caption(mensaje["resumen_voz"])

        ruta_audio = mensaje.get("ruta_audio_salida")

        if ruta_audio and Path(ruta_audio).exists():
            st.audio(ruta_audio)


for mensaje in st.session_state.mensajes:
    mostrar_mensaje(mensaje)


# ------------------------------------------------------------
# TURNO EN CURSO: la pregunta ya se ve; la respuesta llega después
# ------------------------------------------------------------

if entrada_grafo is not None:
    cfg = {"configurable": {"thread_id": st.session_state.thread_id}}

    with st.chat_message("assistant", avatar=AVATAR_ASISTENTE):
        with st.spinner("El asistente está pensando…"):
            try:
                procesar_resultado(invocar(entrada_grafo, cfg))

            except Exception as error:
                st.session_state.mensajes.append({
                    "role": "assistant",
                    "content": f"Se ha producido un error: {error}",
                    "fuentes": [],
                })

                guardar_historial(
                    st.session_state.thread_id,
                    st.session_state.mensajes,
                )

    # Aquí ya no hay ninguna entrada por procesar: redibujar es seguro.
    st.rerun()


# ------------------------------------------------------------
# CONFIRMACIÓN DE DEEP RESEARCH
# ------------------------------------------------------------

if st.session_state.pendiente:
    peticion = st.session_state.pendiente

    with st.chat_message("assistant", avatar=AVATAR_ASISTENTE):
        st.warning(peticion.get("mensaje", "Se necesita una confirmación."))

        col_si, col_no = st.columns(2)

        if col_si.button("Sí, continuar", type="primary", **ANCHO_COMPLETO):
            try:
                with st.spinner("Procesando la investigación…"):
                    reanudar("s")
                st.rerun()
            except Exception as error:
                st.error(f"Error al reanudar el grafo: {error}")

        if col_no.button("No, cancelar", **ANCHO_COMPLETO):
            try:
                reanudar("n")
                st.rerun()
            except Exception as error:
                st.error(f"Error al reanudar el grafo: {error}")
