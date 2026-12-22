"""¿Qué palabras mueven el dólar y cuáles no?

Para cada término (palabra o par de palabras) de los titulares sobre Colombia se pregunta si los días en que la
prensa lo usa más de lo normal son días en que el peso se mueve más, o en una dirección.

- Exposición: proporción de titulares del día que contienen el término, estandarizada dentro de cada año
  (la cobertura de GDELT cambia mucho entre años; sin esto, cualquier palabra que crezca en el tiempo «explicaría»
  cualquier tendencia).
- Resultados, en el día hábil de la noticia (mismo día) y en el siguiente (anticipación):
  · tamaño: |r| dividido por la volatilidad de los 22 días previos (¿se movió más de lo habitual?);
  · dirección: r, en puntos básicos (positivo = el peso se debilita).
- Controles: lo que hizo el mundo ese día (dólar global, monedas de México, Brasil, Chile y Perú, petróleo, VIX)
  y el movimiento del día anterior. Lo que queda es lo propio de Colombia.
- Inferencia: errores de Newey-West y, como se prueban miles de términos, la tasa de falsos descubrimientos de
  Benjamini y Hochberg. Además, un placebo: se barajan las fechas de los titulares dentro de cada año y se repite
  todo; cuántos términos «significativos» aparecen ahí es lo que produce el azar.
"""
import json
import pathlib
import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

RAIZ = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "analisis"))
DATOS = RAIZ / "datos_nlp"
SALIDA = RAIZ / "resultados" / "nlp.json"
MIN_DIAS = 150            # días con al menos un titular que contenga el término
INICIO = "2017-02-01"
CONTROLES = ["dolar_amplio_r1", "usd_mxn_r1", "usd_brl_r1", "usd_clp_r1", "usd_pen_r1", "brent_r1", "vix_d1", "r_ayer"]
SEMILLA = 2026
# Términos que la gente esperaría que muevan el dólar: se reportan siempre, salgan o no significativos.
VIGILADOS = ["petro", "duque", "santos", "reforma", "tax reform", "reforma tributaria", "fracking", "ecopetrol", "oil", "petroleo",
             "banco republica", "central bank", "inflation", "inflacion", "rating", "downgrade", "moody", "election", "elecciones",
             "eln", "farc", "peace", "paz", "venezuela", "maduro", "trump", "tariffs", "protests", "paro", "strike", "cocaine", "coca"]


def panel_mercado(inicio: str = INICIO) -> pd.DataFrame:
    import variables
    trm = pd.read_csv(RAIZ / "datos_publicos" / "trm.csv", parse_dates=["fecha"])
    merc = pd.read_parquet(RAIZ / "datos" / "mercados.parquet") if (RAIZ / "datos" / "mercados.parquet").exists() else None
    s = trm.set_index("fecha")["trm"].sort_index()
    s = s[s.index.day_of_week < 5]
    d = pd.DataFrame({"r": np.log(s).diff()})
    if merc is not None:
        m = variables.de_mercado(merc, s.index)
        d = d.join(m[[c for c in CONTROLES if c in m]])
        d["vix_d1"] = m["vix"].diff()
    d["r_ayer"] = d["r"].shift(1)
    vol = d["r"].rolling(22, min_periods=15).std().shift(1)
    d["tamano"] = d["r"].abs() / vol
    d["r_pb"] = d["r"] * 1e4
    d["tamano_manana"] = d["tamano"].shift(-1)
    d["r_pb_manana"] = d["r_pb"].shift(-1)
    return d.loc[inicio:]


def exposiciones(t: pd.DataFrame, total: pd.Series, fechas: pd.DatetimeIndex, minimo=MIN_DIAS) -> pd.DataFrame:
    """Matriz días hábiles × términos: proporción de titulares del día con el término, en z dentro de cada año.
    Las noticias de fin de semana se suman al lunes siguiente (el mercado las ve ese día)."""
    dias = t.groupby("termino")["fecha"].nunique()
    t = t[t["termino"].isin(dias[dias >= minimo].index)]
    w = t.pivot_table(index="fecha", columns="termino", values="titulares", aggfunc="sum", fill_value=0)
    w = w.reindex(total.index, fill_value=0)
    habil = pd.Series(fechas, index=fechas).reindex(total.index, method="bfill")  # día hábil en que el mercado lo ve
    w = w.groupby(habil.values).sum()
    tot = total.groupby(habil.values).sum()
    p = w.div(tot, axis=0).reindex(fechas)
    anio = p.index.year
    z = (p - p.groupby(anio).transform("mean")) / p.groupby(anio).transform("std")
    return z.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def efectos(Z: pd.DataFrame, d: pd.DataFrame, y: str, controles: list[str], hac=5) -> pd.DataFrame:
    """Una regresión por término: y ~ término + controles. Devuelve coeficiente, error HAC y p."""
    base = d[[y] + controles].dropna()
    Zb = Z.reindex(base.index)
    C = sm.add_constant(base[controles])
    filas = []
    for termino in Zb.columns:
        X = C.assign(_x=Zb[termino].to_numpy())
        r = sm.OLS(base[y], X).fit(cov_type="HAC", cov_kwds={"maxlags": hac})
        filas.append((termino, r.params["_x"], r.bse["_x"], r.pvalues["_x"]))
    out = pd.DataFrame(filas, columns=["termino", "coef", "ee", "p"]).set_index("termino")
    out["q"] = multipletests(out["p"], method="fdr_bh")[1]
    return out


def placebo(Z: pd.DataFrame, d: pd.DataFrame, y: str, controles: list[str], reps=20, alfa=0.10) -> dict:
    """Baraja los días dentro de cada año (rompe la relación con el mercado, conserva cuántas veces aparece cada
    término y en qué año) y cuenta cuántos términos pasan el filtro de falsos descubrimientos."""
    rng = np.random.default_rng(SEMILLA)
    n = []
    for _ in range(reps):
        Zp = Z.copy()
        for _, idx in Z.groupby(Z.index.year).indices.items():
            Zp.iloc[idx] = Z.iloc[rng.permutation(idx)].to_numpy()
        n.append(int((efectos(Zp, d, y, controles)["q"] < alfa).sum()))
    return {"repeticiones": reps, "promedio": float(np.mean(n)), "maximo": int(np.max(n))}


def resumen(e: pd.DataFrame, Z: pd.DataFrame, dias: pd.Series, alfa=0.10, top=15) -> dict:
    e = e.assign(dias=dias.reindex(e.index))
    sig = e[e["q"] < alfa].sort_values("coef")
    fila = lambda t, r: {"termino": t, "coef": round(float(r.coef), 4), "ee": round(float(r.ee), 4), "p": round(float(r.p), 5),
                         "q": round(float(r.q), 4), "dias": int(r.dias)}
    vig = [fila(t, e.loc[t]) for t in VIGILADOS if t in e.index]
    return {"terminos": int(len(e)), "significativos": int(len(sig)),
            "suben": [fila(t, r) for t, r in sig[sig.coef > 0].iloc[::-1].head(top).iterrows()],
            "bajan": [fila(t, r) for t, r in sig[sig.coef < 0].head(top).iterrows()],
            "vigilados": vig,
            "nube": [{"t": t, "c": round(float(r.coef), 4), "p": round(float(r.p), 6)} for t, r in e.iterrows()]}


def main():
    import json as _j
    t = pd.read_parquet(DATOS / "terminos_dia.parquet")
    tp = pd.read_parquet(DATOS / "terminos_presidente_dia.parquet")
    te = pd.read_parquet(DATOS / "temas_dia.parquet").rename(columns={"tema": "termino"})
    te["termino"] = "tema_" + te["termino"].astype(str)
    tit = pd.read_parquet(DATOS / "titulares.parquet") if (DATOS / "titulares.parquet").exists() else None
    total = (tit.groupby("fecha").size() if tit is not None else
             pd.read_csv(RAIZ / "datos_publicos" / "titulares.csv", parse_dates=["fecha"]).set_index("fecha")["con_texto"])
    total = total.asfreq("D", fill_value=0)
    d = panel_mercado()
    controles = [c for c in CONTROLES if c in d]
    Z = exposiciones(t, total, d.index)
    dias = t.groupby("termino")["fecha"].nunique()
    out = {"titulares_por_dia_mediana": float(total.loc[INICIO:].median()), "controles": controles, "resultados": {}}
    for y in ("tamano", "r_pb", "tamano_manana", "r_pb_manana"):
        e = efectos(Z, d, y, controles)
        out["resultados"][y] = resumen(e, Z, dias) | {"placebo": placebo(Z, d, y, controles, reps=10)}
        print(y, out["resultados"][y]["terminos"], "términos;", out["resultados"][y]["significativos"], "con q < 0,10; placebo",
              out["resultados"][y]["placebo"], flush=True)
    # Palabras junto al nombre del presidente (exposición: titulares con presidente y término, sobre el total del día).
    Zp = exposiciones(tp, total, d.index, minimo=60)
    diasp = tp.groupby("termino")["fecha"].nunique()
    out["presidente"] = {}
    for y in ("tamano", "r_pb"):
        e = efectos(Zp, d, y, controles)
        out["presidente"][y] = resumen(e, Zp, diasp) | {"placebo": placebo(Zp, d, y, controles, reps=10)}
        print("presidente", y, out["presidente"][y]["terminos"], out["presidente"][y]["significativos"], out["presidente"][y]["placebo"], flush=True)
    # Temas por significado (modelo de lenguaje): misma prueba, con cada tema como «término».
    Zt = exposiciones(te, total, d.index, minimo=0)
    diast = te.groupby("termino")["fecha"].nunique()
    out["temas"] = {}
    for y in ("tamano", "r_pb", "tamano_manana", "r_pb_manana"):
        e = efectos(Zt, d, y, controles)
        out["temas"][y] = [{"tema": int(k.split("_")[1]), "coef": round(float(r.coef), 4), "ee": round(float(r.ee), 4),
                            "p": round(float(r.p), 5), "q": round(float(r.q), 4)} for k, r in e.iterrows()]
        print("temas", y, int((e.q < 0.10).sum()), "con q < 0,10", flush=True)
    SALIDA.parent.mkdir(exist_ok=True)
    SALIDA.write_text(json.dumps(out, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
