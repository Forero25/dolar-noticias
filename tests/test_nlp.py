import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "nlp"))
import palabras  # noqa: E402


def _datos(efecto=0.8, n=900, semilla=3):
    rng = np.random.default_rng(semilla)
    fechas = pd.bdate_range("2019-01-01", periods=n)
    total = pd.Series(100, index=pd.date_range(fechas[0], fechas[-1], freq="D"))
    filas = []
    x = rng.poisson(5, n)
    for f, k in zip(fechas, x):
        filas.append((f, "palabra fuerte", int(k)))
        filas.append((f, "palabra ruido", int(rng.poisson(5))))
    t = pd.DataFrame(filas, columns=["fecha", "termino", "titulares"])
    d = pd.DataFrame({"c1": rng.normal(size=n)}, index=fechas)
    z = (x - x.mean()) / x.std()
    d["y"] = efecto * z + d["c1"] + rng.normal(size=n)
    return t, total, d


def test_encuentra_la_palabra_que_mueve_y_no_la_de_ruido():
    t, total, d = _datos()
    Z = palabras.exposiciones(t, total, d.index, minimo=10)
    e = palabras.efectos(Z, d, "y", ["c1"])
    assert e.loc["palabra fuerte", "q"] < 0.01
    assert e.loc["palabra ruido", "q"] > 0.05
    assert abs(e.loc["palabra fuerte", "coef"] - 0.8) < 0.15


def test_el_fin_de_semana_se_suma_al_lunes():
    fechas = pd.bdate_range("2024-01-01", periods=10)
    total = pd.Series(10, index=pd.date_range("2024-01-01", "2024-01-12", freq="D"))
    t = pd.DataFrame({"fecha": pd.to_datetime(["2024-01-06", "2024-01-07", "2024-01-08"]), "termino": "x", "titulares": [1, 1, 1]})
    Z = palabras.exposiciones(t, total, fechas, minimo=1)
    lunes = pd.Timestamp("2024-01-08")
    assert Z.loc[lunes, "x"] == Z["x"].max()  # sábado, domingo y lunes caen el lunes


def test_placebo_no_encuentra_casi_nada():
    t, total, d = _datos(efecto=0.0)
    Z = palabras.exposiciones(t, total, d.index, minimo=10)
    assert palabras.placebo(Z, d, "y", ["c1"], reps=5)["maximo"] <= 1


sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "ingesta"))
import prensa  # noqa: E402


def test_titular_desde_el_enlace():
    s, t = prensa.titular("https://www.larepublica.co/finanzas/dolar-cierra-al-alza-por-reforma-tributaria-4515858")
    assert s == "finanzas" and t == "dolar cierra al alza por reforma tributaria"


def test_mes_del_mapa_del_sitio():
    assert prensa.mes_de("larepublica", "https://www.larepublica.co/sitemaps/articles_November_2026.xml.gz") == "2026-11"
    assert prensa.mes_de("portafolio", "https://www.portafolio.co/sitemap-articles-2016-02.xml.gz") == "2016-02"
    assert prensa.mes_de("larepublica", "https://www.larepublica.co/sitemaps/recent_articles.xml.gz") is None


def test_hora_de_bogota():
    x = prensa.a_bogota(pd.Series(["2026-11-01T01:11-05:00", "2026-11-01T14:00:00Z"]))
    assert str(x.iloc[0]) == "2026-11-01 01:11:00" and str(x.iloc[1]) == "2026-11-01 09:00:00"
