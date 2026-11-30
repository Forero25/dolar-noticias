import pathlib
import re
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


import prensa_nlp  # noqa: E402


def test_ventanas_del_mercado():
    habiles = pd.bdate_range("2026-11-02", "2026-11-13")  # lunes 2 a viernes 13
    ts = pd.Series(pd.to_datetime(["2026-11-03 07:30", "2026-11-03 10:00", "2026-11-03 15:00", "2026-11-07 11:00", "2026-11-06 14:00"]))
    v = prensa_nlp.ventanas(ts, habiles)
    assert list(v["ventana"]) == ["antes", "durante", "antes", "antes", "antes"]
    assert [str(x.date()) for x in v["dia"]] == ["2026-11-03", "2026-11-03", "2026-11-04", "2026-11-09", "2026-11-09"]


def test_log_odds_separa_las_palabras():
    a = pd.Series({"dispara": 80, "sube": 60, "mercado": 50})
    b = pd.Series({"cae": 70, "baja": 50, "mercado": 50})
    r = prensa_nlp.log_odds(a, b, (a.add(b, fill_value=0)) * 0.1, top=2)
    assert r["alza"][0]["termino"] == "dispara" and r["baja"][0]["termino"] == "cae"


def test_detecta_titulares_de_mercado_y_del_presidente():
    assert prensa_nlp.MERCADO.search("dolar cierra al alza por tensiones")
    assert not prensa_nlp.MERCADO.search("gobierno radica reforma pensional")
    assert prensa_nlp.PRESIDENTE.search("petro anuncia nueva reforma")


import guia_eventos as evm  # noqa: E402


def test_un_evento_por_racha():
    habiles = pd.bdate_range("2024-01-01", periods=60)
    c = pd.DataFrame({"tipo": ["a", "a", "a", "b"], "dia": habiles[[0, 3, 20, 3]], "fecha_hora": habiles[[0, 3, 20, 3]],
                      "texto": list("wxyz"), "url": list("wxyz"), "similitud": [0.7] * 4})
    e = evm.eventos(c, habiles)
    assert sorted(e[e.tipo == "a"]["dia"].dt.day.tolist()) == [1, 29]  # el del día 3 es cobertura del primero
    assert e[e.tipo == "a"].iloc[0]["cobertura"] == 2


def test_reaccion_anormal_descuenta_el_mundo():
    rng = np.random.default_rng(0)
    f = pd.bdate_range("2020-01-01", periods=800)
    g = rng.normal(0, 0.005, len(f))
    r = 0.8 * g + rng.normal(0, 0.002, len(f))
    r[400] += 0.03  # choque propio de Colombia el día 400
    mk = pd.DataFrame({"trm": 4000 * np.exp(np.cumsum(r)), "dolar_amplio_r1": g}, index=f)
    a = evm.anormal(mk, ["dolar_amplio_r1"], -1, 1)
    assert abs(a.iloc[400] - 300) < 60  # unos 300 puntos básicos, no los del mundo
    assert abs(a.drop(f[399:402]).mean()) < 5


def test_los_filtros_y_las_semillas_estan_completos():
    for k, t in evm.TIPOS.items():
        assert t["semillas"] and t["tema"] and t["es"] and t["en"], k
        pasa = [s for s in t["semillas"] if re.search(t["tema"], s) and re.search(t["accion"], s) and not re.search(t["excluir"], s)]
        assert pasa, f"{k}: ninguna semilla pasa sus propios filtros"


def test_fechas_confiables_descarta_la_actualizacion_masiva():
    n = 3000
    f = pd.Series(pd.date_range("2018-01-01", periods=n, freq="6h"))
    f.iloc[100:400] = pd.Timestamp("2017-02-01")  # artículos viejos con la fecha de una actualización masiva
    d = pd.DataFrame({"url": [f"https://x.co/a/titulo-{1000 + i}" for i in range(n)], "fecha_hora": f})
    ok = prensa_nlp.fechas_confiables(d)
    assert not ok.iloc[150:350].any() and ok.iloc[1000:].all()


def test_lo_anterior_al_mercado_no_cae_en_el_primer_dia():
    habiles = pd.bdate_range("2017-02-01", periods=5)
    v = prensa_nlp.ventanas(pd.Series(pd.to_datetime(["2015-06-01 10:00", "2017-02-01 07:00"])), habiles)
    assert pd.isna(v["dia"].iloc[0]) and v["dia"].iloc[1] == habiles[0]
