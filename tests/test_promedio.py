"""El efecto Working: promediar un paseo aleatorio crea autocorrelación de 0,25 en sus cambios; el cierre no."""
import pathlib, sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "analisis"))
import promedio  # noqa: E402


def dias_sinteticos(n_dias=3000, por_dia=100, semilla=0):
    rng = np.random.default_rng(semilla)
    p = np.cumsum(rng.normal(0, 0.006 / np.sqrt(por_dia), n_dias * por_dia)).reshape(n_dias, por_dia)
    fechas = pd.bdate_range("2010-01-01", periods=n_dias)
    return pd.Series(np.exp(8 + p.mean(axis=1)), fechas), pd.Series(np.exp(8 + p[:, -1]), fechas)


def test_working_promedio_vs_cierre():
    trm, cierre = dias_sinteticos()
    r = promedio.comparar(trm, cierre, desde="2010-01-01")
    assert r["trm"]["autocorrelacion_1"] == pytest.approx(0.25, abs=0.05)
    assert abs(r["cierre"]["autocorrelacion_1"]) < 0.05
    assert r["razon_varianzas_trm_cierre"] == pytest.approx(2 / 3, abs=0.06)
    assert r["trm"]["ar1"]["rmse_relativo"] < 0.99 and r["trm"]["ar1"]["dm"]["p"] < 0.01
    assert r["cierre"]["ar1"]["rmse_relativo"] > 0.995


def test_alinea_el_cierre_fechado_un_dia_despues():
    trm, cierre = dias_sinteticos(semilla=3)
    desplazado = pd.Series(cierre.to_numpy(), index=cierre.index + pd.offsets.BDay(1))  # como lo fecha Yahoo
    r = promedio.comparar(trm, desplazado, desde="2010-01-01")
    assert r["desfase_cierre_dias"] == 1
    assert abs(r["cierre"]["autocorrelacion_1"]) < 0.05 and r["correlacion_trm_cierre_mismo_dia"] > 0.5


def test_bootstrap_por_bloques_de_la_autocorrelacion():
    """La banda del 95 % se remuestrea por bloques para conservar la dependencia: con un AR(1) de 0,25 debe
    contener 0,25 y excluir el cero; con ruido independiente debe contener el cero y medir ~2·1,96/√n."""
    rng = np.random.default_rng(0)
    n = 1500
    e = rng.normal(size=n)
    x = np.zeros(n)
    for i in range(1, n):
        x[i] = 0.25 * x[i - 1] + e[i]
    lo, hi = promedio.bootstrap_bloques(x, n=500)
    assert lo < 0.25 < hi and lo > 0
    lo, hi = promedio.bootstrap_bloques(e, n=500)
    assert lo < 0 < hi
    assert hi - lo == pytest.approx(2 * 1.96 / np.sqrt(n), rel=0.25)
