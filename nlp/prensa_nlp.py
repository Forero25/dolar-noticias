"""Las palabras de la prensa económica colombiana y el dólar.

Corpus: titulares de La República (ingesta/prensa.py), con hora de publicación, desde 2012. Portafolio también se
descarga, pero sus mapas del sitio están incompletos (algunos meses traen decenas de artículos y otros, miles), así
que se deja fuera para no confundir cambios de cobertura con cambios en las noticias.

La TRM de un día es el promedio de lo negociado entre las 8:00 y la 1:00 p. m. Por eso cada titular se asigna a
una ventana del mercado:
- «antes»: publicado entre la 1:00 p. m. del día hábil anterior y las 8:00 a. m. del día. El mercado aún no ha
  negociado ese día, así que la noticia no puede ser un reflejo de la TRM que se va a medir.
- «durante»: publicado entre las 8:00 a. m. y la 1:00 p. m. del mismo día.

Los titulares que reportan el propio mercado («dólar cierra al alza…») se separan: después de la 1:00 p. m.
cuentan cómo terminó el día anterior, y ese cierre anticipa mecánicamente el promedio del día siguiente (efecto
Working). Con ellos se arma un diccionario descriptivo (cómo habla la prensa cuando el dólar sube o baja), no una
prueba de causalidad.

Análisis:
1. Diccionario del dólar: palabras de los titulares de mercado en días de alza frente a días de baja
   (log-odds con prior de Dirichlet, Monroe, Colaresi y Quinn, 2008).
2. ¿Qué palabras mueven el dólar? Titulares que no son de mercado, ventana «antes»: una regresión por término con
   controles de mercados globales, errores de Newey-West, Benjamini-Hochberg y placebo de fechas barajadas.
3. Las palabras junto al presidente: lo mismo, solo con titulares que nombran al presidente.
4. Palabras vigiladas: las que uno esperaría que muevan el dólar, con su intervalo, salgan o no significativas.
5. Temas por significado: modelo de lenguaje multilingüe y k-medias; cada tema, como un término más.
6. Pronóstico fuera de muestra: ¿las palabras de antes de la apertura mejoran el pronóstico del día frente a un
   modelo solo con mercados? Origen móvil desde 2020, prueba de Diebold-Mariano.
"""
import json
import pathlib
import re
import sys

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import RidgeCV

RAIZ = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "nlp"))
sys.path.insert(0, str(RAIZ / "analisis"))
import palabras  # noqa: E402
from corpus import VACIAS  # noqa: E402

PRENSA = RAIZ / "datos" / "prensa"
SALIDA = RAIZ / "resultados" / "prensa_nlp.json"
APERTURA, CIERRE = 8, 13
MERCADO = re.compile(r"\b(dolar|dolares|divisa|divisas|trm|tasa de cambio|peso colombiano|pesos colombianos|cotiza|cotizacion)\b")
PRESIDENTE = re.compile(r"\b(petro|duque|santos|presidente|mandatario|casa de narino)\b")
VACIAS_EXTRA = {"colombia", "colombiano", "colombianos", "colombiana", "pais", "ano", "anos", "millones", "mil", "nuevo", "nueva", "hoy",
                "asi", "cuanto", "cuales", "como", "este", "esta", "son", "las", "los", "del", "que", "para", "por", "con", "una", "sus"}
VIGILADOS = ["petro", "duque", "santos", "expropiacion", "constituyente", "reforma tributaria", "reforma pensional", "regla fiscal",
             "fracking", "exploracion", "ecopetrol", "calificacion", "grado inversion", "ministro hacienda", "banco republica",
             "tasas interes", "inflacion", "emergencia economica", "aranceles", "trump", "paro", "elecciones", "deficit", "deuda",
             "petroleo", "fed"]
SEMILLA = 2026
MIN_DIAS = 120


def fechas_confiables(d: pd.DataFrame, tolerancia_dias: float = 2.0, veces: float = 5.0) -> pd.Series:
    """El mapa del sitio da la última modificación, no siempre la publicación: hay actualizaciones masivas que le ponen
    la misma fecha a miles de artículos viejos. Dos reglas:
    - días masivos: un día con más de `veces` el número mediano de artículos de los 60 días a su alrededor se descarta;
    - vecinos: el número de cada artículo crece con el tiempo, así que su fecha debe estar cerca de la mediana de las
      fechas de sus vecinos en número."""
    dia = d["fecha_hora"].dt.normalize()
    cuenta = dia.value_counts().sort_index().asfreq("D", fill_value=0)
    tipico = cuenta.rolling(61, center=True, min_periods=10).median().clip(lower=1)
    masivo = cuenta > veces * tipico
    ok = ~dia.map(masivo).fillna(False).astype(bool)
    num = pd.to_numeric(d["url"].str.extract(r"-(\d+)$")[0], errors="coerce")
    base = d[ok & num.notna()]
    orden = num[base.index].sort_values().index
    f = base.loc[orden, "fecha_hora"].astype("int64")
    med = f.rolling(201, center=True, min_periods=30).median()
    vecino = ((f - med).abs() <= tolerancia_dias * 86400e9).reindex(d.index).fillna(False)
    return ok & vecino


def cargar() -> pd.DataFrame:
    d = pd.concat([pd.read_parquet(f) for f in PRENSA.glob("*.parquet") if not f.name.startswith("vectores")], ignore_index=True)
    d = d.drop_duplicates("url")
    d = d[d["medio"] == "larepublica"].dropna(subset=["fecha_hora"]).reset_index(drop=True)
    ok = fechas_confiables(d)
    print(f"fechas confiables: {ok.mean():.1%} de {len(d):,}; fechas más repetidas entre las descartadas:",
          d.loc[~ok, "fecha_hora"].dt.date.value_counts().head(5).to_dict(), flush=True)
    d = d[ok]
    d["texto"] = d["texto"].str.replace(r"[^a-z0-9ñ ]", " ", regex=True).str.replace(r"\s+", " ", regex=True).str.strip()
    d["mercado"] = d["texto"].str.contains(MERCADO)
    d["presidente"] = d["texto"].str.contains(PRESIDENTE)
    d["opinion"] = d["seccion"].isin(["analisis", "opinion"])
    return d


def ventanas(ts: pd.Series, habiles: pd.DatetimeIndex) -> pd.DataFrame:
    """Día hábil del mercado y ventana («antes» o «durante») de cada hora de publicación."""
    dia = ts.dt.normalize()
    hora = ts.dt.hour + ts.dt.minute / 60
    es_habil = dia.isin(habiles)
    durante = es_habil & (hora >= APERTURA) & (hora < CIERRE)
    mismo = es_habil & (hora < APERTURA)
    # después del cierre o en día no hábil: el siguiente día hábil
    pos = habiles.searchsorted(dia + pd.Timedelta(days=1))
    siguiente = pd.Series(habiles[np.minimum(pos, len(habiles) - 1)], index=ts.index)
    siguiente[pos >= len(habiles)] = pd.NaT
    destino = siguiente.where(~(durante | mismo), dia)
    destino[ts < habiles[0]] = pd.NaT  # antes del primer día con datos de mercado: sin día asignable
    return pd.DataFrame({"dia": destino, "ventana": np.where(durante, "durante", "antes")}, index=ts.index)


def terminos(textos: pd.Series, dias: pd.Series, minimo_titulares: int) -> pd.DataFrame:
    vec = CountVectorizer(binary=True, ngram_range=(1, 2), min_df=minimo_titulares, stop_words=sorted(VACIAS | VACIAS_EXTRA),
                          token_pattern=r"(?u)\b[a-zñ]{3,}\b")
    X = vec.fit_transform(textos)
    u, inv = np.unique(dias.to_numpy(), return_inverse=True)
    G = sparse.csr_matrix((np.ones(len(inv)), (inv, np.arange(len(inv)))), shape=(len(u), len(inv)))
    M = (G @ X).tocoo()
    return pd.DataFrame({"fecha": u[M.row], "termino": np.array(vec.get_feature_names_out())[M.col], "titulares": M.data.astype(int)})


def exposicion_habil(t: pd.DataFrame, total: pd.Series, fechas: pd.DatetimeIndex, minimo: int) -> pd.DataFrame:
    dias = t.groupby("termino")["fecha"].nunique()
    t = t[t["termino"].isin(dias[dias >= minimo].index)]
    w = t.pivot_table(index="fecha", columns="termino", values="titulares", aggfunc="sum", fill_value=0).reindex(fechas, fill_value=0)
    p = w.div(total.reindex(fechas).replace(0, np.nan), axis=0)
    anio = p.index.year
    z = (p - p.groupby(anio).transform("mean")) / p.groupby(anio).transform("std")
    return z.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def log_odds(a: pd.Series, b: pd.Series, prior: pd.Series, top=20) -> dict:
    """Monroe, Colaresi y Quinn (2008): log-odds con prior de Dirichlet informativo, en z."""
    idx = a.index.union(b.index)
    a, b = a.reindex(idx, fill_value=0), b.reindex(idx, fill_value=0)
    prior = prior.reindex(idx, fill_value=0) + 0.01
    a0, b0, p0 = a.sum(), b.sum(), prior.sum()
    l1 = np.log((a + prior) / (a0 + p0 - a - prior))
    l2 = np.log((b + prior) / (b0 + p0 - b - prior))
    z = (l1 - l2) / np.sqrt(1 / (a + prior) + 1 / (b + prior))
    z = z.sort_values()
    f = lambda s: [{"termino": k, "z": round(float(v), 2), "veces": int(a.get(k, 0) + b.get(k, 0))} for k, v in s.items()]
    return {"alza": f(z.iloc[::-1].head(top)), "baja": f(z.head(top))}


def diccionario(d: pd.DataFrame, mk: pd.DataFrame) -> dict:
    """Titulares de mercado publicados el mismo día hábil (8:00 a. m. a 8:00 a. m. del siguiente) frente al signo del día."""
    m = d[d["mercado"] & ~d["opinion"]].copy()
    m["dia_desc"] = m["fecha_hora"].dt.normalize()
    m = m[m["dia_desc"].isin(mk.index)]
    r = mk["r_pb"].reindex(m["dia_desc"]).to_numpy()
    q1, q2 = np.nanquantile(mk["r_pb"], [1 / 3, 2 / 3])
    vec = CountVectorizer(binary=True, min_df=30, stop_words=sorted(VACIAS | VACIAS_EXTRA), token_pattern=r"(?u)\b[a-zñ]{3,}\b")
    X = vec.fit_transform(m["texto"])
    voc = vec.get_feature_names_out()
    cuenta = lambda mask: pd.Series(np.asarray(X[mask].sum(0)).ravel(), index=voc)
    alza, baja = cuenta(r > q2), cuenta(r < q1)
    return {"titulares": int(len(m)), "dias_alza_umbral_pb": round(float(q2), 1), "dias_baja_umbral_pb": round(float(q1), 1),
            **log_odds(alza, baja, cuenta(np.ones(len(m), bool)) * 0.1)}


def pronostico(Z: pd.DataFrame, mk: pd.DataFrame, controles: list[str], inicio="2020-01-01", cada=60, top=400) -> dict:
    """Ridge con mercados contra ridge con mercados y palabras de antes de la apertura; origen móvil."""
    base = mk[["r_pb"] + controles].dropna()
    cols = Z.abs().sum().sort_values(ascending=False).index[:top]
    W = Z.reindex(base.index)[cols].fillna(0)
    pred = {"mercados": [], "mercados_y_palabras": []}
    reales, fechas = [], []
    puntos = base.index[base.index >= inicio]
    for i in range(0, len(puntos), cada):
        corte = puntos[i]
        tr = base.index < corte
        te = base.index.isin(puntos[i:i + cada])
        alphas = np.logspace(-1, 4, 20)
        for k, X in (("mercados", base[controles]), ("mercados_y_palabras", pd.concat([base[controles], W], axis=1))):
            m = RidgeCV(alphas=alphas).fit(X[tr], base["r_pb"][tr])
            pred[k].extend(m.predict(X[te]))
        reales.extend(base["r_pb"][te]); fechas.extend(base.index[te])
    y = np.array(reales)
    e1, e2 = y - np.array(pred["mercados"]), y - np.array(pred["mercados_y_palabras"])
    import evaluacion as ev
    dm = ev.diebold_mariano(e2, e1, h=1)
    acierto = lambda p: float(np.mean(np.sign(p) == np.sign(y)))
    return {"dias": int(len(y)), "terminos": int(len(cols)), "rmse_mercados": round(float(np.sqrt(np.mean(e1 ** 2))), 3),
            "rmse_con_palabras": round(float(np.sqrt(np.mean(e2 ** 2))), 3),
            "cambio_rmse": round(float(np.sqrt(np.mean(e2 ** 2)) / np.sqrt(np.mean(e1 ** 2)) - 1), 4),
            "dm_p": round(float(dm["p"]), 4) if dm.get("p") is not None else None,
            "acierto_direccion_mercados": round(acierto(pred["mercados"]), 4), "acierto_direccion_con_palabras": round(acierto(pred["mercados_y_palabras"]), 4)}


def temas(d: pd.DataFrame, k=30) -> tuple[pd.DataFrame, list[dict]]:
    """Temas con un modelo de lenguaje multilingüe; centros fijos en nlp/centroides_prensa.npy."""
    from sentence_transformers import SentenceTransformer
    from sklearn.cluster import MiniBatchKMeans
    ruta = RAIZ / "nlp" / "centroides_prensa.npy"
    unicos = pd.Series(d["texto"].unique())
    E = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", device="cpu").encode(
        unicos.tolist(), batch_size=256, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
    if ruta.exists():
        C = np.load(ruta)
    else:
        hasta = unicos.isin(d.loc[d["fecha_hora"] < "2026-11-29", "texto"]).to_numpy()
        C = MiniBatchKMeans(n_clusters=k, random_state=SEMILLA, batch_size=8192, n_init=5).fit(E[hasta]).cluster_centers_.astype(np.float32)
        np.save(ruta, C)
    lab = pd.Series((E @ (C / np.linalg.norm(C, axis=1, keepdims=True)).T).argmax(1), index=unicos)
    d = d.assign(tema=d["texto"].map(lab))
    docs = d.groupby("tema")["texto"].apply(" ".join)
    vec = CountVectorizer(stop_words=sorted(VACIAS | VACIAS_EXTRA), token_pattern=r"(?u)\b[a-zñ]{3,}\b", ngram_range=(1, 2), min_df=2)
    X = vec.fit_transform(docs).astype(float)
    tf = X.multiply(1 / X.sum(1))
    idf = np.log(1 + X.sum(1).mean() / np.asarray(X.sum(0)).ravel())
    ct = tf.multiply(idf).tocsr()
    nombres = vec.get_feature_names_out()
    info = [{"tema": int(t), "titulares": int((d["tema"] == t).sum()),
             "terminos": [nombres[i] for i in np.argsort(-ct[docs.index.get_loc(t)].toarray().ravel())[:12]]} for t in docs.index]
    return d, sorted(info, key=lambda x: -x["titulares"])


def main():
    mk = palabras.panel_mercado()
    controles = [c for c in palabras.CONTROLES if c in mk]
    d = cargar()
    v = ventanas(d["fecha_hora"], mk.index)
    d = d.join(v).dropna(subset=["dia"])
    d = d[d["dia"] >= pd.Timestamp(palabras.INICIO)]
    out = {"articulos": int(len(d)), "por_medio": d["medio"].value_counts().to_dict(),
           "desde": str(d["fecha_hora"].min().date()), "hasta": str(d["fecha_hora"].max().date()),
           "de_mercado": int(d["mercado"].sum()), "con_presidente": int(d["presidente"].sum()), "controles": controles}
    out["diccionario"] = diccionario(d, mk)
    print("diccionario:", [x["termino"] for x in out["diccionario"]["alza"][:10]], [x["termino"] for x in out["diccionario"]["baja"][:10]], flush=True)

    noticia = d[~d["mercado"] & (d["ventana"] == "antes")]
    total = noticia.groupby("dia").size()
    t = terminos(noticia["texto"], noticia["dia"], 80)
    Z = exposicion_habil(t, total, mk.index, MIN_DIAS)
    dias = t.groupby("termino")["fecha"].nunique()
    out["palabras"] = {}
    for y in ("tamano", "r_pb"):
        e = palabras.efectos(Z, mk, y, controles)
        res = palabras.resumen(e, Z, dias)
        res["vigilados"] = [x for x in ({"termino": k, "coef": round(float(e.loc[k, "coef"]), 4), "ee": round(float(e.loc[k, "ee"]), 4),
                                          "p": round(float(e.loc[k, "p"]), 5), "q": round(float(e.loc[k, "q"]), 4), "dias": int(dias[k])}
                                         for k in VIGILADOS if k in e.index)]
        out["palabras"][y] = res | {"placebo": palabras.placebo(Z, mk, y, controles, reps=10)}
        print("palabras", y, res["terminos"], res["significativos"], out["palabras"][y]["placebo"], flush=True)

    pres = noticia[noticia["presidente"]]
    tp = terminos(pres["texto"], pres["dia"], 30)
    Zp = exposicion_habil(tp, total, mk.index, 40)
    diasp = tp.groupby("termino")["fecha"].nunique()
    out["presidente"] = {}
    for y in ("tamano", "r_pb"):
        e = palabras.efectos(Zp, mk, y, controles)
        out["presidente"][y] = palabras.resumen(e, Zp, diasp) | {"placebo": palabras.placebo(Zp, mk, y, controles, reps=10)}
        print("presidente", y, out["presidente"][y]["terminos"], out["presidente"][y]["significativos"], flush=True)

    out["pronostico"] = pronostico(Z, mk, controles)
    print("pronóstico:", out["pronostico"], flush=True)

    con_temas, info = temas(noticia)
    tt = con_temas.groupby(["dia", "tema"]).size().rename("titulares").reset_index().rename(columns={"dia": "fecha", "tema": "termino"})
    Zt = exposicion_habil(tt, total, mk.index, 0)
    out["temas"] = {"info": info}
    for y in ("tamano", "r_pb"):
        e = palabras.efectos(Zt, mk, y, controles)
        out["temas"][y] = [{"tema": int(k), "coef": round(float(r.coef), 4), "ee": round(float(r.ee), 4), "p": round(float(r.p), 5),
                            "q": round(float(r.q), 4)} for k, r in e.iterrows()]
        print("temas", y, int((e["q"] < 0.10).sum()), flush=True)
    for i in info:
        print(i["tema"], i["titulares"], ", ".join(i["terminos"][:9]))
    SALIDA.write_text(json.dumps(out, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
