# Práctica 12 · Asistente multimodal de reglas TCG

## Práctica 18: integración continua

En cada push y pull request, GitHub Actions instala las dependencias, ejecuta
`ruff check .` y pasa todas las pruebas con `python -m pytest -q`. Las dos
pruebas añadidas están en `tests/test_practica18.py`. Ruff comprueba errores
de sintaxis y nombres indefinidos. Las pruebas usan dobles y no requieren
servicios externos ni claves reales.

Las credenciales locales se configuran en `.env`, excluido de Git; `.env.example`
contiene nombres y valores de ejemplo. Si en el futuro un workflow necesita
credenciales, créalas en GitHub en Settings → Secrets and variables → Actions y
pásalas al paso que las necesite mediante `secrets`. Esta CI no necesita secretos.

Parte de tu CRAG de la práctica 11 y lo convierte en una de las herramientas de un
grafo de LangGraph que entiende imagen y audio, recuerda la conversación, usa una
herramienta propia, lanza una investigación asíncrona con Gemini Deep Research y
puede contestar con voz.

Requiere Python ≥ 3.10.

## Cómo está montado (y por qué)

```
foto / audio ──► texto + ruta del archivo ──► ROUTER ─┬─ directo      (el modelo responde)
                                                      ├─ reglas       (tu CRAG de la P11)
                                                      ├─ banlist      (herramienta propia)
                                                      └─ investigar   (Deep Research, en 2 pasos)
                                                                  │
                                              resumen ≤3 frases ──► TTS ──► audio
```

| Concepto del enunciado | Dónde está | Idea clave |
|---|---|---|
| Entender imagen y audio | `multimodal.py` | Cada modalidad se convierte en **texto** cuanto antes. El estado guarda ese texto y la **ruta** del archivo, nunca bytes ni base64. |
| Texto a voz (≤3 frases) | `multimodal.py`, nodo `voz` | El modelo resume, pero **el código** recorta a 3 frases (`limitar_frases`): no te fíes del modelo para un límite duro. |
| Memoria | `grafo.py` + `SqliteSaver` | El estado del grafo se guarda por turno bajo un `thread_id`. Otro `thread_id` = otra conversación, sin mezcla. SQLite hace que sobreviva a reiniciar el programa. |
| Herramienta pequeña | `herramienta.py` | Solo lectura, argumentos validados con pydantic (juego en lista cerrada, carta de 2 a 80 caracteres, sin campos extra). El texto de la respuesta lo construye código, no el modelo. |
| El grafo decide: directo / herramienta / investigar | nodo `decidir` | Un router con salida JSON estructurada. Si devuelve algo fuera de la lista, se cae a «directo». |
| Investigación asíncrona | `investigacion.py`, nodos `iniciar_investigacion` y `consultar_investigacion` | **Crear** (`background=True`) y **consultar** son pasos distintos. El `interaction_id` entra al estado antes de esperar nada. |
| Controlar la espera | `investigacion.esperar` | Máximo de intentos **y** de tiempo. Si se agota: estado local `timeout`; **no cancela** la tarea remota y el id se conserva. |
| Volver a consultar sin crear otra | comando `/estado` | Reutiliza el mismo id. Pedir otra investigación con una en curso reutiliza la misma. |
| Limitar el consumo | `confirmar` + `MAX_INVESTIGACIONES_POR_HILO` | El grafo se **pausa** con `interrupt()` y pide permiso antes de gastar. Tope de 1 por conversación. |
| Guardar resultado y fuentes | `investigacion.guardar_resultado` | Escribe `resultados/<id>.json` para reutilizarlo en la demo diciendo que es una ejecución anterior real. |
| Tu CRAG | `reglas_crag.py` | La lógica de `07_consultar_crag_cloud.py` sin `print` ni `input`: **devuelve** un resultado (`suficiente / parcial / insuficiente / ambiguo`) y el grafo decide qué hacer (p. ej. preguntar el juego). |

Una decisión de diseño que conviene entender: el grafo no importa Google ni
PostgreSQL. Recibe un objeto `Servicios` (`servicios.py`) con funciones. En producción
son las reales; en las pruebas son dobles. Por eso `pytest` comprueba enrutado,
memoria, aislamiento, confirmación y reanudación **sin red y sin gastar nada**.

## Instalación

```bash
cd practica12
python -m venv .venv && source .venv/bin/activate     # en Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # y rellénalo (DATABASE_URL de la P11, GEMINI_API_KEY...)
```

### Sobre las credenciales (importante)

- **Deep Research usa siempre `GEMINI_API_KEY`** (Gemini API), como exige el enunciado.
  El resto (CRAG, imagen, audio, voz) usa Vertex con tu proyecto si defines
  `GOOGLE_CLOUD_PROJECT`, o la clave si no.
- Tu crédito de Google Cloud cubre Vertex. **No he podido comprobar** si cubre también
  el uso con clave de Gemini API: mira la facturación de esa clave en AI Studio antes de
  lanzar la investigación.
- En tu `07_consultar_crag_cloud.py` el proyecto de Google Cloud está escrito a mano y
  pisa el `.env`. Aquí todo sale de variables de entorno.

## Probar sin gastar

```bash
pytest -q          # pruebas con servicios falsos
```

## Usarlo de verdad

```bash
python scripts/generar_entradas.py            # crea entradas/carta_ficticia.png (sin red)
python scripts/generar_entradas.py --audio    # opcional: nota de voz con TTS (gasta poquísimo)
python cli.py --voz
```

Guion de demostración (sirve como evidencia para la entrega):

1. **Imagen + audio**: `/imagen entradas/carta_ficticia.png`, `/audio entradas/pregunta_voz.wav`
   y un mensaje vacío. La respuesta debe usar información de **ambas** entradas.
2. **CRAG**: «¿Puede una criatura atacar el turno en que entra al campo?». Si dice
   que el juego es ambiguo, respóndele con el juego y repite.
3. **Herramienta**: «¿Está prohibido el Dragón de Cristal en Magic?» (datos ficticios en
   `datos/banlist.json`).
4. **Memoria y aislamiento**: en el hilo `ana` di a qué juegas; con `/hilo luis` pregunta
   a qué juegas: no debe saberlo. Vuelve con `/hilo ana`: sí lo recuerda. Cierra y
   reabre el programa: sigue ahí.
5. **Investigación**: «Investiga en la web las erratas más recientes de ...». Confirma con `s`.
   Si se agota la espera, usa `/estado` las veces que haga falta: el id no cambia.
   Con ella terminada tendrás `resultados/<id>.json`.
6. **Voz**: con `--voz`, cada respuesta genera un WAV de ≤3 frases en `salidas/`.

Los límites de espera se ajustan en el `.env` (`INVESTIGACION_*`).

## Lo que NO está verificado

Todo lo que toca la red está escrito contra las firmas reales del SDK instalado
(`google-genai` 2.34, `langgraph` 1.2), pero **no se ha ejecutado contra Google ni contra tu
base de datos**: no hay credenciales en este entorno. Lo que más conviene vigilar en la
primera ejecución real:

- Los IDs de modelo (`gemini-3.8-flash`, `gemini-3.8-flash-lite-tts`) y que tu cuenta o
  región los tengan; son configurables por variable de entorno.
- La extracción de fuentes de la investigación (`_extraer_fuentes`) busca URLs de forma
  genérica; la estructura exacta de la respuesta del agente puede variar.
- Si una interacción termina en `requires_continuation`, este código sigue consultando
  pero no implementa la continuación.

## Interfaz web

```bash
python -m streamlit run app.py
```

- **Conversaciones**: la barra lateral las agrupa por fecha (Hoy, Ayer...). Un clic abre
  una; la papelera pide confirmación y, si borras la que tenías abierta, pasa a la
  última creada. Una conversación nueva no se guarda hasta que envías su primer mensaje.
- **Entrada**: el clip de la caja de chat adjunta imágenes (y audio WAV) y el micrófono
  graba la pregunta. El grafo solo admite WAV, por eso no se ofrecen otros formatos.
- **Recargar la página** no te saca de la conversación: el hilo va en la URL (`?hilo=...`).
- Al arrancar se descartan las conversaciones vacías que dejaban las versiones anteriores.

Las pruebas de la interfaz (`tests/test_app.py`) usan `streamlit.testing` con el grafo real
y servicios falsos, igual que el resto.
