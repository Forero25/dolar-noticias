"""El panel de variables solo usa información disponible en la noche del día t (analisis/variables.py)."""
import pathlib, sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "analisis"))
import variables as va  # noqa: E402

DIAS = pd.date_range("2024-01-01", "2024-08-30", freq="D")
HABILES = DIAS[DIAS.day_of_week < 5]


def _datos(semilla=0):
    rng = np.random.default_rng(semilla)
    trm = pd.DataFrame({"fecha": DIAS, "trm": 4000 * np.exp(np.cumsum(rng.normal(0, 0.005, len(DIAS))))})
    # Mercados de Estados Unidos: un día de cada siete sin dato, como un festivo de allá.
    m = pd.DataFrame({c: 100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(DIAS)))) for c in va.PRECIOS + ["vix"]}, index=DIAS)
    for c in va.TASAS:
        m[c] = 4 + np.cumsum(rng.normal(0, 0.02, len(DIAS)))
    m = m[np.arange(len(DIAS)) % 7 != 3]
    n = pd.concat([pd.DataFrame({"fecha": DIAS, "tema": t, "tono": rng.normal(0, 1, len(DIAS)),
                                 "articulos": rng.integers(1, 50, len(DIAS)), "total": 500}) for t in ("fiscal", "petroleo")])
    return trm, m, n


def test_objetivo_es_el_cambio_futuro():
    s = pd.Series([100.0, 110.0, 99.0, 99.0], index=HABILES[:4])
    y = va.objetivo(s, 1)
    assert y.iloc[0] == pytest.approx(np.log(1.1))
    assert np.isnan(y.iloc[-1])  # el último día aún no tiene resultado
    assert va.objetivo(s, 2).iloc[0] == pytest.approx(np.log(0.99))


def test_variables_de_trm_miran_hacia_atras():
    s = pd.Series(np.exp(np.arange(30) * 0.01), index=HABILES[:30])
    d = va.de_trm(s)
    assert d["trm_r1"].iloc[1:].tolist() == pytest.approx([0.01] * 29)
    assert d["trm_r5"].iloc[5] == pytest.approx(0.05) and d["trm_r5"].iloc[:5].isna().all()
    assert d["trm_vol20"].iloc[25] == pytest.approx(0.0, abs=1e-12)


def test_un_cambio_futuro_no_altera_el_pasado():
    """Se altera todo lo que pasa después de un corte: las variables hasta el corte deben quedar idénticas."""
    trm, m, n = _datos()
    corte = pd.Timestamp("2024-06-14")
    base = va.panel(trm, m, n)
    trm2, m2, n2 = trm.copy(), m.copy(), n.copy()
    trm2.loc[trm2.fecha > corte, "trm"] *= 1.5
    m2.loc[m2.index > corte] *= 3
    n2.loc[n2.fecha > corte, ["tono", "articulos"]] = [9.0, 400]
    otro = va.panel(trm2, m2, n2)
    x = [c for c in base.columns if not c.startswith("y")]
    pd.testing.assert_frame_equal(base.loc[:corte, x], otro.loc[:corte, x])
    # El objetivo sí cambia en los días cuyo resultado cae después del corte: es lo que se quiere pronosticar.
    assert not np.allclose(base.loc[corte, "y1"], otro.loc[corte, "y1"])


def test_mercado_se_lleva_hacia_adelante_en_sus_festivos():
    _, m, _ = _datos()
    d = va.de_mercado(m, HABILES)
    hueco = [f for f in HABILES if f not in m.index and f > m.index[0]]
    assert hueco, "el caso sintético debe tener días sin dato de mercado"
    f = hueco[0]
    previo = m.index[m.index < f][-1]
    assert d.loc[f, "pendiente_tesoro"] == pytest.approx(m.loc[previo, "tesoro_10a"] - m.loc[previo, "tesoro_2a"])
    assert d.loc[f, "brent_r1"] == pytest.approx(0.0)  # sin dato nuevo, el retorno de ese día es cero


def test_panel_solo_dias_habiles_y_conjuntos_de_columnas():
    trm, m, n = _datos()
    d = va.panel(trm, m, n)
    assert (d.index.day_of_week < 5).all()
    assert {f"y{h}" for h in va.HORIZONTES} <= set(d.columns)
    propia, mercado, noticias = (va.columnas(d, k) for k in ("propia", "mercado", "noticias"))
    assert set(propia) < set(mercado) < set(noticias)
    assert all(c.startswith("trm_") for c in propia)
    assert not any(c.startswith("y") or c == "trm" for c in noticias)  # ni el objetivo ni el nivel entran como variable
    assert set(va.columnas(d, "solo_noticias")) == set(propia) | {c for c in noticias if c.startswith("n_")}
