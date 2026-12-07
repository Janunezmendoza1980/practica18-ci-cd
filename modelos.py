"""
Tipos de datos compartidos (solo librería estándar).

Viven aparte para que el grafo y las pruebas no necesiten importar
Google, PostgreSQL ni NumPy.
"""

from dataclasses import dataclass, field

# Estados de una interacción remota que ya no van a cambiar.
ESTADOS_FINALES = {
    "completed",
    "failed",
    "cancelled",
    "incomplete",
    "budget_exceeded",
}


@dataclass
class ResultadoReglas:
    """
    Resultado de una consulta al CRAG.

    estado:
      - "suficiente":   reunió los fragmentos relevantes que buscaba
      - "parcial":      hay algo relevante, pero menos de lo deseado
      - "insuficiente": nada relevante en los reglamentos
      - "ambiguo":      no está claro de qué juego habla (hay que preguntar)
    """

    estado: str
    juego: str | None = None
    candidatos: list[str] = field(default_factory=list)
    respuesta: str = ""
    fuentes: list[dict] = field(default_factory=list)
    relevantes: int = 0


@dataclass
class EstadoInvestigacion:
    """
    Estado de una investigación remota.

    `estado` es el de Google (in_progress, completed, failed...) o
    "timeout", que es local: significa "dejé de consultar", no "se canceló".
    """

    id: str
    estado: str
    texto: str = ""
    fuentes: list[dict] = field(default_factory=list)
    errores: list[str] = field(default_factory=list)
    ruta_resultado: str | None = None
    uso: dict | None = None   # tokens que informa Google (ver consumo.uso_de_interaccion)

    @property
    def final(self):
        return self.estado in ESTADOS_FINALES
