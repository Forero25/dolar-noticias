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


class Estado:
    def __init__(self, ok, text="", status_code=200):
        self.ok, self.text, self.status_code = ok, text, status_code


def test_fred_reintenta_con_espera_creciente_y_devuelve_none_si_no_responde(monkeypatch):
    llamadas, esperas = [], []
    monkeypatch.setattr(mercados.requests, "get",
                        lambda *a, **k: llamadas.append(k["params"]) or Estado(False, status_code=503))
    monkeypatch.setattr(mercados.time, "sleep", esperas.append)
    assert mercados.fred("VIXCLS") is None
    assert llamadas == [{"id": "VIXCLS"}] * mercados.INTENTOS
    assert esperas == [5, 10, 20, 40, 80]  # sin espera tras el último intento


def test_fred_cuenta_errores_de_red_como_intentos(monkeypatch):
    def falla(*a, **k):
        raise mercados.requests.ConnectionError("sin red")
    respuestas = iter([falla, lambda *a, **k: Estado(True, "observation_date,DFF\n2026-12-01,3.88\n")])
    monkeypatch.setattr(mercados.requests, "get", lambda *a, **k: next(respuestas)(*a, **k))
    monkeypatch.setattr(mercados.time, "sleep", lambda s: None)
    assert mercados.fred("DFF").tolist() == [3.88]


def test_fred_no_toma_una_pagina_html_como_datos(monkeypatch):
    respuestas = iter([Estado(True, "<html><body>Mantenimiento</body></html>"),
                       Estado(True, "observation_date,DFF\n2026-12-01,3.88\n")])
    monkeypatch.setattr(mercados.requests, "get", lambda *a, **k: next(respuestas))
    monkeypatch.setattr(mercados.time, "sleep", lambda s: None)
    assert mercados.fred("DFF").tolist() == [3.88]


def test_fred_se_recupera_tras_un_fallo(monkeypatch):
    respuestas = iter([Estado(False, status_code=500), Respuesta(True, "DATE,DFF\n2026-12-01,3.88\n")])
    monkeypatch.setattr(mercados.requests, "get", lambda *a, **k: next(respuestas))
    monkeypatch.setattr(mercados.time, "sleep", lambda s: None)
    assert mercados.fred("DFF").tolist() == [3.88]


def test_respaldo_usa_la_serie_anterior_solo_para_la_que_fallo(capsys):
    nueva = pd.Series([1.0, 2.0], index=pd.to_datetime(["2026-12-17", "2026-12-18"]))
    anterior = pd.DataFrame({"vix": [15.0, 16.0], "tasa_fed": [3.6, 3.6]},
                            index=pd.to_datetime(["2026-12-16", "2026-12-17"]))
    salida = mercados.con_respaldo({"vix": nueva, "tasa_fed": None}, anterior)
    assert salida["vix"] is nueva
    assert salida["tasa_fed"].tolist() == [3.6, 3.6]
    salida_texto = capsys.readouterr().out
    assert "tasa_fed" in salida_texto and "vix" not in salida_texto


def test_respaldo_avisa_hasta_que_fecha_llega_la_serie_conservada(capsys):
    anterior = pd.DataFrame({"tasa_fed": [3.6, None]}, index=pd.to_datetime(["2026-12-16", "2026-12-17"]))
    mercados.con_respaldo({"tasa_fed": None}, anterior)
    salida = capsys.readouterr().out
    assert "::warning::" in salida and "tasa_fed" in salida and "2026-12-16" in salida


def test_respaldo_se_detiene_sin_copia_anterior():
    with pytest.raises(SystemExit, match="tasa_fed"):
        mercados.con_respaldo({"tasa_fed": None}, None)
    vacia = pd.DataFrame({"tasa_fed": [None]}, index=pd.to_datetime(["2026-12-16"]))
    with pytest.raises(SystemExit, match="tasa_fed"):
        mercados.con_respaldo({"tasa_fed": None}, vacia)


def test_yahoo_vacio_se_detiene_en_vez_de_guardar_una_columna_vacia(monkeypatch):
    monkeypatch.setattr(mercados.yf, "download", lambda *a, **k: pd.DataFrame())
    with pytest.raises(SystemExit, match="EMB"):
        mercados.yahoo("EMB")
