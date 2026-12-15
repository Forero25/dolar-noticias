"""Proyecciones locales (analisis/choques.py) con datos sintéticos de respuesta conocida."""
import pathlib, sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "analisis"))
import choques  # noqa: E402


def sintetico(beta: float, n=1500, semilla=0):
    """Un choque (tono más negativo) mueve el nivel del log de la TRM en `beta` al día siguiente, para siempre."""
    rng = np.random.default_rng(semilla)
    c = rng.normal(size=n)
    l = np.log(4000) + np.cumsum(rng.normal(0, 0.006, n) + beta * np.r_[0.0, c[:-1]])
    d = pd.DataFrame({"trm": np.exp(l), "n_economia_tono_z": -c}, index=pd.bdate_range("2019-01-01", periods=n))
    d["trm_r1"] = d["trm"].pct_change()          # control que sí está en el panel; los que faltan se ignoran
    return d


def test_recupera_un_efecto_permanente_en_todos_los_horizontes():
    r = choques.respuesta(sintetico(beta=0.002), "economia", k_max=10)
    assert [x["k"] for x in r] == list(range(1, 11))
    # 0,2 % en cada horizonte. El error estándar crece con k (los cambios acumulados suman ruido), así que se exige
    # precisión al día siguiente y, en el resto, que el intervalo contenga el valor verdadero casi siempre.
    assert abs(r[0]["efecto_pct"] - 0.2) < 0.05 and r[0]["ic95"][0] > 0
    assert sum(x["ic95"][0] < 0.2 < x["ic95"][1] for x in r) >= 8


def test_sin_efecto_no_lo_inventa():
    r = choques.respuesta(sintetico(beta=0.0, semilla=1), "economia", k_max=10)
    assert abs(r[0]["efecto_pct"]) < 0.05
    assert sum(x["ic95"][0] < 0 < x["ic95"][1] for x in r) >= 8


def test_con_menos_de_200_dias_no_estima():
    assert choques.respuesta(sintetico(beta=0.002, n=150), "economia") == []
