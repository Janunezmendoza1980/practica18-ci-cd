"""
El 429 de Google no debe dejar el programa dormido ni esconder su motivo.

Las pruebas con servidor local usan el SDK REAL contra un servidor que imita
a Google, así que comprueban el comportamiento verdadero del SDK instalado.
"""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace

import pytest

import config
import investigacion
from clientes import cliente_investigacion


class Servidor:
    """Servidor local que responde siempre 429 con retry-after-ms."""

    def __init__(self, retry_after_ms):
        self.peticiones = []
        servidor = self

        class Manejador(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers.get("content-length", 0)))
                servidor.peticiones.append(time.monotonic())
                cuerpo = json.dumps({"error": {
                    "code": 429, "status": "RESOURCE_EXHAUSTED",
                    "message": "Quota exceeded para el agente (prueba)"}}).encode()
                self.send_response(429)
                self.send_header("content-type", "application/json")
                self.send_header("retry-after-ms", str(retry_after_ms))
                self.send_header("content-length", str(len(cuerpo)))
                self.end_headers()
                self.wfile.write(cuerpo)

            def log_message(self, *a):
                pass

        self.http = HTTPServer(("127.0.0.1", 0), Manejador)
        threading.Thread(target=self.http.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.http.server_address[1]}"

    def cerrar(self):
        self.http.shutdown()


@pytest.fixture
def servidor_429(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    monkeypatch.setattr(config, "GEMINI_API_KEY", "clave-de-prueba")
    s = Servidor(retry_after_ms=8000)   # Google "pide" esperar 8 s
    yield s
    s.cerrar()


def test_un_429_sale_al_instante_sin_dormirse_ni_reintentar(servidor_429):
    cliente = cliente_investigacion(base_url=servidor_429.url)

    inicio = time.monotonic()
    with pytest.raises(RuntimeError) as info:
        investigacion.iniciar(cliente, "¿Qué cartas están suspendidas?")
    duracion = time.monotonic() - inicio

    assert duracion < 3, f"tardó {duracion:.1f} s: el SDK obedeció el retry-after y se durmió"
    assert len(servidor_429.peticiones) == 1, "el 429 no debe reintentarse"
    mensaje = str(info.value)
    assert "HTTP 429" in mensaje and "RESOURCE_EXHAUSTED" in mensaje
    assert "Quota exceeded para el agente" in mensaje          # el motivo de Google
    assert "Google sugiere esperar 8 s" in mensaje             # la espera que pide
    assert "GEMINI_API_KEY" in mensaje


def test_los_codigos_reintentables_no_incluyen_el_429():
    assert 429 not in config.CODIGOS_HTTP_REINTENTO
    assert {500, 503} <= set(config.CODIGOS_HTTP_REINTENTO)


def test_describir_error_con_atributos_del_sdk_viejo():
    error = SimpleNamespace(code=403, response_json={"error": {"status": "PERMISSION_DENIED", "message": "sin acceso"}})
    assert investigacion.describir_error(error) == "HTTP 403 PERMISSION_DENIED: sin acceso"


def test_describir_error_sin_cuerpo_usa_el_texto_del_error():
    class Rara(Exception):
        pass

    assert investigacion.describir_error(Rara("algo raro")) == "Rara: algo raro"


def test_describir_error_con_cabecera_retry_after_en_segundos():
    error = SimpleNamespace(status_code=503, body={"error": {"message": "ocupado"}},
                            response=SimpleNamespace(headers={"retry-after": "12"}))
    assert investigacion.describir_error(error) == "HTTP 503: ocupado · Google sugiere esperar 12 s"


def test_describir_error_no_falla_con_cabeceras_raras():
    error = SimpleNamespace(status_code=429, body=None, response=SimpleNamespace(headers={"retry-after": "mañana"}))
    assert "HTTP 429" in investigacion.describir_error(error)
