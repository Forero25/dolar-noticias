"""Descarga de la TRM desde datos.gov.co (ingesta/trm.py) con respuestas simuladas, sin red."""
import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "ingesta"))
import trm  # noqa: E402


class Resp:
    def __init__(self, status_code=200, datos=None):
        self.status_code, self.ok, self._datos = status_code, status_code < 400, datos

    def json(self):
        return self._datos


def simular(monkeypatch, respuestas):
    llamadas, esperas = [], []
    it = iter(respuestas)

    def get(url, params, timeout):
        llamadas.append(params["$offset"])
        r = next(it)
        if isinstance(r, Exception):
            raise r
        return r
    monkeypatch.setattr(trm.requests, "get", get)
    monkeypatch.setattr(trm.time, "sleep", esperas.append)
    return llamadas, esperas


FILAS = [{"vigenciadesde": "2026-12-01T00:00:00.000", "valor": "3900.5"},
         {"vigenciadesde": "2026-12-02T00:00:00.000", "valor": "3910"}]


def test_reintenta_un_503_y_un_corte_de_red_y_sigue_paginando(monkeypatch):
    llamadas, esperas = simular(monkeypatch, [Resp(503), trm.requests.ConnectionError("sin red"), Resp(200, FILAS),
                                              Resp(200, [])])
    d = trm.descargar()
    assert len(d) == 2 and llamadas == [0, 0, 0, 2]
    assert esperas == [5, 10, 1]  # dos reintentos y la pausa normal entre páginas


def test_un_429_tambien_se_reintenta(monkeypatch):
    llamadas, _ = simular(monkeypatch, [Resp(429), Resp(200, [])])
    assert trm.pagina(0) == [] and llamadas == [0, 0]


def test_un_400_se_detiene_sin_reintentar(monkeypatch):
    llamadas, esperas = simular(monkeypatch, [Resp(400)])
    with pytest.raises(SystemExit, match="400"):
        trm.pagina(0)
    assert llamadas == [0] and esperas == []


def test_se_detiene_tras_agotar_los_intentos(monkeypatch):
    llamadas, esperas = simular(monkeypatch, [Resp(503)] * trm.INTENTOS)
    with pytest.raises(trm.SinRespuesta, match="no respondió"):
        trm.pagina(0)
    assert len(llamadas) == trm.INTENTOS and esperas == [5, 10, 20, 40, 80]


def test_una_respuesta_que_no_es_lista_no_se_toma_como_filas(monkeypatch):
    simular(monkeypatch, [Resp(200, {"error": True, "message": "mantenimiento"})])
    with pytest.raises(SystemExit, match="lista"):
        trm.pagina(0)


def _caido():
    raise trm.SinRespuesta("datos.gov.co no respondió para la TRM tras 6 intentos")


def test_portal_caido_conserva_la_trm_publicada(tmp_path, capsys):
    salida = tmp_path / "trm.csv"
    salida.write_text("fecha,vigencia,trm\n2026-12-17,2026-12-18,3800.0\n2026-12-18,2026-12-19,3810.5\n", encoding="utf-8")
    antes = salida.read_text(encoding="utf-8")
    trm.main(salida, descargar=_caido)
    assert salida.read_text(encoding="utf-8") == antes
    salida_texto = capsys.readouterr().out
    assert "::warning::" in salida_texto and "2026-12-18" in salida_texto


def test_portal_caido_sin_trm_publicada_se_detiene(tmp_path):
    with pytest.raises(SystemExit, match="no hay TRM publicada"):
        trm.main(tmp_path / "trm.csv", descargar=_caido)


def test_con_respuesta_reescribe_la_trm(tmp_path):
    import pandas as pd
    salida = tmp_path / "datos_publicos" / "trm.csv"
    trm.main(salida, descargar=lambda: pd.DataFrame(FILAS))
    assert pd.read_csv(salida)["trm"].tolist() == [3900.5, 3910.0]
