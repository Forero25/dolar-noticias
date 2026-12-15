"""Lectura de las series de FRED y de Yahoo (ingesta/mercados.py) con respuestas simuladas, sin red."""
import pathlib
import sys

import pandas as pd
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "ingesta"))
import mercados  # noqa: E402


class Respuesta:
    def __init__(self, ok, text=""):
        self.ok, self.text = ok, text


def test_fred_lee_fechas_y_deja_los_puntos_como_faltantes(monkeypatch):
    csv = "observation_date,DCOILBRENTEU\n2026-12-01,61.25\n2026-12-02,.\n2026-12-03,60.10\n"
    monkeypatch.setattr(mercados.requests, "get", lambda *a, **k: Respuesta(True, csv))
    s = mercados.fred("DCOILBRENTEU")
    assert isinstance(s.index, pd.DatetimeIndex) and s.index[0] == pd.Timestamp("2026-12-01")
    assert s.iloc[0] == 61.25 and pd.isna(s.iloc[1]) and s.dtype == float


def test_fred_reintenta_y_se_detiene_si_no_responde(monkeypatch):
    llamadas, esperas = [], []
    monkeypatch.setattr(mercados.requests, "get", lambda *a, **k: llamadas.append(k["params"]) or Respuesta(False))
    monkeypatch.setattr(mercados.time, "sleep", esperas.append)
    with pytest.raises(SystemExit, match="VIXCLS"):
        mercados.fred("VIXCLS")
    assert llamadas == [{"id": "VIXCLS"}] * 4 and esperas[:3] == [1, 2, 4]  # espera creciente entre intentos


def test_fred_se_recupera_tras_un_fallo(monkeypatch):
    respuestas = iter([Respuesta(False), Respuesta(True, "DATE,DFF\n2026-12-01,3.88\n")])
    monkeypatch.setattr(mercados.requests, "get", lambda *a, **k: next(respuestas))
    monkeypatch.setattr(mercados.time, "sleep", lambda s: None)
    assert mercados.fred("DFF").tolist() == [3.88]


def test_yahoo_vacio_se_detiene_en_vez_de_guardar_una_columna_vacia(monkeypatch):
    monkeypatch.setattr(mercados.yf, "download", lambda *a, **k: pd.DataFrame())
    with pytest.raises(SystemExit, match="EMB"):
        mercados.yahoo("EMB")
