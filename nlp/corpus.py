"""Corpus de titulares para el análisis de lenguaje (corre en GitHub Actions, sobre la caché del flujo de datos).

Entrada: datos/titulares_texto/AAAAMMDD.txt.gz (un titular por línea, sacado del enlace de la noticia en GDELT).
Salidas, en datos_nlp/ (no se versionan: viajan como artefacto del flujo y alimentan nlp/palabras.py y nlp/temas.py):
- titulares.parquet: fecha, texto, idioma (un titular repetido el mismo día cuenta una vez).
- terminos_dia.parquet: para cada día y cada término (palabra o par de palabras), cuántos titulares lo contienen.
  Solo términos presentes en al menos MIN_TITULARES titulares, sin palabras vacías en español ni en inglés.
"""
import gzip
import pathlib
import sys

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer

RAIZ = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "ingesta"))
from titulares import idioma  # noqa: E402

TEXTOS = RAIZ / "datos" / "titulares_texto"
SALIDA = RAIZ / "datos_nlp"
MIN_TITULARES = 150
VACIAS_ES = set("""a al algo algunas algunos ante antes como con contra cual cuando de del desde donde durante e el ella ellas ellos en entre era
es esa esas ese eso esos esta estas este esto estos fue fueron ha hace han hasta hay la las le les lo los mas me mi mis mucho muy nada ni no
nos o otra otras otro otros para pero poco por porque que quien se ser si sin sobre son su sus tambien tan te tiene tienen todo todos tras tu un
una uno unos y ya asi segun dice dijo dicen""".split())
# Restos de enlaces que no son palabras del titular.
RUIDO = {"html", "htm", "php", "aspx", "amp", "index", "news", "noticias", "article", "articulo", "story", "www", "com", "co", "id", "nid",
         "utm", "source", "rss", "feed", "en", "es", "s", "t", "u", "d", "m"}
VACIAS = set(ENGLISH_STOP_WORDS) | VACIAS_ES | RUIDO


def leer() -> pd.DataFrame:
    filas = []
    for f in sorted(TEXTOS.glob("*.txt.gz")):
        fecha = pd.Timestamp(f.name[:8])
        with gzip.open(f, "rt", encoding="utf-8") as g:  # ingesta/titulares.py los escribe en UTF-8
            for t in set(x.strip() for x in g.read().splitlines()):
                if len(t.split()) >= 3:
                    filas.append((fecha, t))
    d = pd.DataFrame(filas, columns=["fecha", "texto"])
    d["idioma"] = [idioma(t.split()) for t in d["texto"]]
    return d.sort_values(["fecha", "texto"], ignore_index=True)


def terminos_por_dia(d: pd.DataFrame, min_titulares: int = MIN_TITULARES) -> pd.DataFrame:
    vec = CountVectorizer(binary=True, ngram_range=(1, 2), min_df=min_titulares, stop_words=sorted(VACIAS),
                          token_pattern=r"(?u)\b[a-z]{3,}\b")
    X = vec.fit_transform(d["texto"])
    dias, inv = np.unique(d["fecha"].to_numpy(), return_inverse=True)
    agrupa = sparse.csr_matrix((np.ones(len(inv)), (inv, np.arange(len(inv)))), shape=(len(dias), len(inv)))
    M = (agrupa @ X).tocoo()
    t = pd.DataFrame({"fecha": dias[M.row], "termino": np.array(vec.get_feature_names_out())[M.col], "titulares": M.data.astype(int)})
    return t


PRESIDENTES = r"\b(?:petro|duque|santos|president|presidente)\b"


def main():
    SALIDA.mkdir(exist_ok=True)
    d = leer()
    d.to_parquet(SALIDA / "titulares.parquet", index=False)
    t = terminos_por_dia(d)
    t.to_parquet(SALIDA / "terminos_dia.parquet", index=False)
    # Solo los titulares que nombran al presidente (de turno o no): ¿qué palabras junto a él mueven el dólar?
    p = d[d["texto"].str.contains(PRESIDENTES, regex=True)].reset_index(drop=True)
    terminos_por_dia(p, min_titulares=60).to_parquet(SALIDA / "terminos_presidente_dia.parquet", index=False)
    print(f"titulares que nombran al presidente: {len(p):,}")
    print(f"titulares únicos por día: {len(d):,} · días: {d.fecha.nunique():,} · términos: {t.termino.nunique():,}")
    print(d.idioma.value_counts().to_dict())


if __name__ == "__main__":
    main()
