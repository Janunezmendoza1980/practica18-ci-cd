"""Pruebas adicionales de la herramienta para la práctica 18."""

import pytest
from pydantic import ValidationError

from herramienta import consultar_banlist


def test_carta_inexistente_no_se_marca_como_prohibida():
    resultado = consultar_banlist({"juego": "pokemon_tcg", "carta": "Carta inexistente"})
    assert resultado["encontrada"] is False
    assert resultado["estado"] == "desconocida"


def test_rechaza_parametros_adicionales():
    with pytest.raises(ValidationError):
        consultar_banlist({"juego": "pokemon_tcg", "carta": "Pikachu", "extra": True})
