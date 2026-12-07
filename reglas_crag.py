"""
CRAG de la práctica 11 convertido en un módulo reutilizable.

La lógica es la de `07_consultar_crag_cloud.py`: embedding de la pregunta,
detección del juego, recuperación en pgvector, evaluación de relevancia con
Gemini, búsquedas correctivas con reformulaciones y respuesta con fuentes.

Lo que cambia respecto a la P11 (y solo esto):
  - No imprime ni llama a input(): DEVUELVE un ResultadoReglas. Así el grafo
    decide qué hacer (por ejemplo, preguntar el juego al usuario).
  - Es una clase con conexiones perezosas, para poder inyectarla o sustituirla
    en las pruebas.
  - La generación no usa streaming: el grafo necesita el texto completo.
"""

import json
import logging
import time

import numpy as np
import psycopg2
from google.genai import types
from pgvector.psycopg2 import register_vector

import config
from clientes import cliente_general, llamar_gemini
from modelos import ResultadoReglas

log = logging.getLogger(__name__)

COLUMNAS = [
    "juego", "documento_id", "nombre_documento", "contenido",
    "numero_chunk", "pagina_inicio", "pagina_fin", "seccion",
    "numero_regla", "distancia",
]

# --------------------------------------------------
# PROMPTS (los de la P11, sin cambios)
# --------------------------------------------------

INSTRUCCIONES_EVALUACION = """
Eres un evaluador de relevancia para un sistema RAG sobre
reglamentos de juegos de mesa y cartas.

Dada una pregunta y varios fragmentos numerados, indica cuáles
aportan información que responde a la pregunta o ayuda a resolverla.

- Un fragmento NO es relevante si trata otro asunto o solo comparte
  palabras con la pregunta.
- No des por bueno un fragmento solo por ser del juego correcto.
- Evalúa cada fragmento de forma independiente.

Devuelve únicamente JSON: {"relevantes": [lista de índices]}
Si ninguno es relevante: {"relevantes": []}
"""

ESQUEMA_EVALUACION = {
    "type": "OBJECT",
    "properties": {"relevantes": {"type": "ARRAY", "items": {"type": "INTEGER"}}},
    "required": ["relevantes"],
}

INSTRUCCIONES_REFORMULACION = """
Eres un especialista en recuperación de información sobre
reglamentos de juegos de mesa y cartas.

Genera reformulaciones de una pregunta para mejorar una búsqueda
semántica en una base de datos de reglamentos.

Reglas:
- Conserva el significado, los nombres de juegos, cartas y términos
  técnicos.
- Cada reformulación debe usar sinónimos o términos reglamentarios
  distintos de las demás.
- No respondas a la pregunta ni inventes reglas o cartas.
- Cada consulta debe ser breve y en español.

Devuelve únicamente JSON: {"consultas": ["...", "..."]}
"""

ESQUEMA_REFORMULACION = {
    "type": "OBJECT",
    "properties": {"consultas": {"type": "ARRAY", "items": {"type": "STRING"}}},
    "required": ["consultas"],
}

INSTRUCCIONES_RESPUESTA = """
Eres un asistente especializado en reglamentos de juegos de mesa
y juegos de cartas. Responde en español y utiliza exclusivamente
la información contenida en los fragmentos proporcionados.

- Responde directamente a la pregunta.
- No inventes reglas, excepciones, ejemplos ni referencias.
- Si el contexto no es suficiente, indícalo.
- Si hay contradicciones entre fragmentos, adviértelo.
- Distingue entre lo que dice el reglamento y cualquier inferencia.
- Cita las fuentes (documento y páginas) que aparecen en el contexto.
- No afirmes haber consultado partes que no estén en los fragmentos.
"""

MENSAJE_SIN_EVIDENCIA = (
    "No he encontrado información suficientemente relevante en los "
    "reglamentos cargados para responder con seguridad."
)


# --------------------------------------------------
# BASE DE DATOS (la clase de la P11: se reconecta sola)
# --------------------------------------------------

def conectar():
    if not config.DATABASE_URL:
        raise ValueError("No se ha encontrado DATABASE_URL en el archivo .env")

    conn = psycopg2.connect(
        config.DATABASE_URL,
        keepalives=1, keepalives_idle=30, keepalives_interval=10, keepalives_count=5,
    )
    conn.autocommit = True  # solo lecturas
    register_vector(conn)
    return conn


class BaseDatos:
    """Neon/Supabase cierran conexiones inactivas: se reabre y se repite una vez."""

    def __init__(self):
        self.conn = None
        self.reconectar()

    def reconectar(self):
        if self.conn is not None:
            try:
                self.conn.close()
            except Exception:
                pass
        self.conn = conectar()

    def ejecutar(self, sql, parametros=None):
        for intento in (1, 2):
            try:
                if self.conn.closed:
                    raise psycopg2.InterfaceError("conexión cerrada")
                with self.conn.cursor() as cursor:
                    cursor.execute(sql, parametros)
                    return cursor.fetchall()
            except (psycopg2.OperationalError, psycopg2.InterfaceError) as error:
                log.warning("[SQL] Conexión perdida (%s). Reconectando...", error)
                if intento == 2:
                    raise
                self.reconectar()

    def cerrar(self):
        try:
            self.conn.close()
        except Exception:
            pass


# --------------------------------------------------
# CRAG
# --------------------------------------------------

def _clave(fragmento):
    return (fragmento["documento_id"], fragmento["numero_chunk"])


def _fuente(r):
    """Fuente en formato simple y serializable (va al estado del grafo)."""
    inicio, fin = r["pagina_inicio"], r["pagina_fin"]
    return {
        "documento": r["nombre_documento"],
        "paginas": f"{inicio}" if inicio == fin else f"{inicio}-{fin}",
        "chunk": r["numero_chunk"],
        "distancia": round(float(r["distancia"]), 4),
    }


class ReglasCRAG:
    def __init__(self, cliente=None, db=None):
        self._cliente = cliente
        self._db = db
        self._juegos = None
        self._cache = {}

    # Conexiones perezosas: no se abren hasta que hacen falta.
    @property
    def cliente(self):
        if self._cliente is None:
            self._cliente = cliente_general()
        return self._cliente

    @property
    def db(self):
        if self._db is None:
            self._db = BaseDatos()
        return self._db

    def juegos(self):
        if self._juegos is None:
            filas = self.db.ejecutar(
                "SELECT DISTINCT juego FROM documentos_rag ORDER BY juego"
            )
            self._juegos = [f[0] for f in filas]
        return self._juegos

    # ---------- embeddings (con caché por consulta) ----------

    def _embeddings(self, textos):
        pendientes = [t for t in dict.fromkeys(textos) if t not in self._cache]

        if pendientes:
            cliente_embeddings = self.cliente

            if config.USAR_VERTEX:
                from google import genai

                if getattr(self, "_cliente_embeddings_vertex", None) is None:
                    self._cliente_embeddings_vertex = genai.Client(
                        vertexai=True,
                        project=config.GOOGLE_CLOUD_PROJECT,
                        location="europe-west4",
                        http_options=types.HttpOptions(
                            timeout=config.TIMEOUT_API_SEGUNDOS * 1000
                        ),
                    )
                cliente_embeddings = self._cliente_embeddings_vertex

            # Vertex admite un texto por petición; con clave, un único lote.
            lotes = [[t] for t in pendientes] if config.USAR_VERTEX else [pendientes]

            for lote in lotes:
                respuesta = llamar_gemini(
                    f"Embedding x{len(lote)}",
                    lambda lote=lote: cliente_embeddings.models.embed_content(
                        model=config.MODELO_EMBEDDINGS,
                        contents=lote,
                        config=types.EmbedContentConfig(
                            task_type="RETRIEVAL_QUERY",
                            output_dimensionality=config.DIMENSIONES,
                        ),
                    ),
                    modelo=config.MODELO_EMBEDDINGS,
                )
                for texto, emb in zip(lote, respuesta.embeddings):
                    vector = np.asarray(emb.values, dtype=np.float32)
                    norma = np.linalg.norm(vector)
                    self._cache[texto] = vector / norma if norma > 0 else vector

        return [self._cache[t] for t in textos]

    # ---------- búsqueda ----------

    def _buscar(self, embedding, juego=None, excluidos=None):
        excluidos = list(excluidos or [])
        condiciones, filtros = [], []

        if juego:
            condiciones.append("juego = %s")
            filtros.append(juego)
        if excluidos:
            condiciones.append("(documento_id, numero_chunk) NOT IN %s")
            filtros.append(tuple(excluidos))

        where = "WHERE " + " AND ".join(condiciones) if condiciones else ""
        sql = f"""
            SELECT juego, documento_id, nombre_documento, contenido,
                   numero_chunk, pagina_inicio, pagina_fin, seccion,
                   numero_regla, embedding <=> %s AS distancia
            FROM documentos_rag
            {where}
            ORDER BY embedding <=> %s
            LIMIT %s
        """
        filas = self.db.ejecutar(
            sql, [embedding, *filtros, embedding, config.NUM_RESULTADOS]
        )
        return [dict(zip(COLUMNAS, fila)) for fila in filas]

    # ---------- evaluación (el "juez" del CRAG) ----------

    def _evaluar(self, pregunta, resultados):
        if not resultados:
            return []

        bloques = [
            f"FRAGMENTO {i}\n{r['contenido'][:config.MAX_CHARS_EVALUACION]}"
            for i, r in enumerate(resultados, start=1)
        ]
        prompt = f"PREGUNTA:\n{pregunta}\n\nFRAGMENTOS:\n" + "\n\n---\n\n".join(bloques)

        response = llamar_gemini(
            f"Evaluación ({len(resultados)} fragm.)",
            lambda: self.cliente.models.generate_content(
                model=config.MODELO_GENERATIVO,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=INSTRUCCIONES_EVALUACION,
                    temperature=0,
                    max_output_tokens=150,
                    response_mime_type="application/json",
                    response_schema=ESQUEMA_EVALUACION,
                    thinking_config=types.ThinkingConfig(thinking_budget=0),
                ),
            ),
            modelo=config.MODELO_GENERATIVO,
        )

        try:
            indices = {
                int(i)
                for i in json.loads(response.text)["relevantes"]
                if 1 <= int(i) <= len(resultados)
            }
        except (ValueError, KeyError, TypeError, json.JSONDecodeError):
            log.warning("[CRAG] Evaluación no válida; se descarta el lote.")
            indices = set()

        return [r for i, r in enumerate(resultados, start=1) if i in indices]

    # ---------- ambigüedad entre juegos ----------

    def _juego_probable(self, resultados):
        """Devuelve (juego | None, candidatos ordenados por cercanía)."""
        mejores = {}
        for r in resultados:
            d = float(r["distancia"])
            if r["juego"] not in mejores or d < mejores[r["juego"]]:
                mejores[r["juego"]] = d

        ordenados = sorted(mejores.items(), key=lambda kv: kv[1])
        candidatos = [juego for juego, _ in ordenados[:3]]

        if len(ordenados) == 1:
            return ordenados[0][0], candidatos

        (mejor, d1), (_, d2) = ordenados[0], ordenados[1]
        if (d2 - d1) < config.MARGEN_AMBIGUEDAD:
            return None, candidatos
        return mejor, candidatos

    # ---------- reformulación ----------

    def _reformular(self, pregunta, cantidad):
        response = llamar_gemini(
            f"Reformulación x{cantidad}",
            lambda: self.cliente.models.generate_content(
                model=config.MODELO_GENERATIVO,
                contents=(
                    f"Pregunta original:\n{pregunta}\n\n"
                    f"Genera {cantidad} reformulaciones distintas."
                ),
                config=types.GenerateContentConfig(
                    system_instruction=INSTRUCCIONES_REFORMULACION,
                    temperature=0.3,
                    max_output_tokens=200,
                    response_mime_type="application/json",
                    response_schema=ESQUEMA_REFORMULACION,
                    thinking_config=types.ThinkingConfig(thinking_budget=0),
                ),
            ),
            modelo=config.MODELO_GENERATIVO,
        )
        consultas = [
            c.strip()
            for c in json.loads(response.text)["consultas"]
            if isinstance(c, str) and c.strip()
        ]
        consultas = [c for c in dict.fromkeys(consultas) if c != pregunta]
        if not consultas:
            raise ValueError("Gemini no ha generado reformulaciones útiles.")
        return consultas[:cantidad]

    # ---------- respuesta ----------

    def _generar(self, pregunta, resultados):
        fragmentos = sorted(resultados, key=lambda r: float(r["distancia"]))[
            : config.NUM_RESULTADOS_USADOS
        ]
        partes = []
        for r in fragmentos:
            f = _fuente(r)
            partes.append(
                f"[Documento: {f['documento']}; páginas {f['paginas']}; "
                f"juego: {r['juego']}]\n{r['contenido']}"
            )
        prompt = f"PREGUNTA:\n{pregunta}\n\nFRAGMENTOS RECUPERADOS:\n" + "\n\n---\n\n".join(partes)

        response = llamar_gemini(
            "Generación",
            lambda: self.cliente.models.generate_content(
                model=config.MODELO_GENERATIVO,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=INSTRUCCIONES_RESPUESTA,
                    temperature=0.1,
                    max_output_tokens=800,
                    thinking_config=types.ThinkingConfig(thinking_budget=0),
                ),
            ),
            modelo=config.MODELO_GENERATIVO,
        )
        return (response.text or "").strip()

    # ---------- consulta principal ----------

    def consultar(self, pregunta, juego=None):
        self._cache.clear()
        emb = self._embeddings([pregunta])[0]

        # 1) ¿De qué juego hablamos? Si ya lo sabemos (memoria del hilo), no se busca.
        if juego is None:
            globales = self._buscar(emb)
            if not globales:
                return ResultadoReglas("insuficiente", respuesta=MENSAJE_SIN_EVIDENCIA)

            juego, candidatos = self._juego_probable(globales)
            if juego is None:
                return ResultadoReglas("ambiguo", candidatos=candidatos)

        resultados = self._buscar(emb, juego=juego)
        if not resultados:
            return ResultadoReglas(
                "insuficiente", juego=juego, respuesta=MENSAJE_SIN_EVIDENCIA
            )

        # 2) CRAG: evaluar y, si falta evidencia, reformular y buscar más.
        estado = {}  # clave -> {"fragmento", "relevante"}

        def registrar(fragmentos, relevantes):
            claves = {_clave(f) for f in relevantes}
            for f in fragmentos:
                estado.setdefault(
                    _clave(f), {"fragmento": f, "relevante": _clave(f) in claves}
                )

        def n_relevantes():
            return sum(1 for e in estado.values() if e["relevante"])

        registrar(resultados, self._evaluar(pregunta, resultados))

        if n_relevantes() < config.MIN_FRAGMENTOS_VALIDOS:
            try:
                consultas = self._reformular(pregunta, config.MAX_BUSQUEDAS_CORRECTIVAS)
                embeddings = self._embeddings(consultas)

                for consulta, e in zip(consultas, embeddings):
                    if n_relevantes() >= config.MIN_FRAGMENTOS_VALIDOS:
                        break
                    candidatos = self._buscar(e, juego=juego, excluidos=estado.keys())
                    if not candidatos:
                        continue
                    # Siempre se evalúa contra la pregunta ORIGINAL.
                    registrar(candidatos, self._evaluar(pregunta, candidatos))
            except Exception as error:
                log.warning("[CRAG] Error en la búsqueda correctiva: %s", error)

        relevantes = [e["fragmento"] for e in estado.values() if e["relevante"]]

        if not relevantes:
            return ResultadoReglas(
                "insuficiente", juego=juego, respuesta=MENSAJE_SIN_EVIDENCIA
            )

        relevantes.sort(key=lambda r: float(r["distancia"]))
        return ResultadoReglas(
            estado=(
                "suficiente"
                if len(relevantes) >= config.MIN_FRAGMENTOS_VALIDOS
                else "parcial"
            ),
            juego=juego,
            respuesta=self._generar(pregunta, relevantes),
            fuentes=[_fuente(r) for r in relevantes[: config.NUM_RESULTADOS_USADOS]],
            relevantes=len(relevantes),
        )
