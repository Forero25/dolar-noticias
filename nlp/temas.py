"""Temas por significado: cada titular se convierte en un vector con un modelo de lenguaje multilingüe
(sentence-transformers, paraphrase-multilingual-MiniLM-L12-v2) y los vectores se agrupan con k-medias.
Así «peso colombiano se desploma» y «Colombian peso slumps» caen en el mismo tema aunque no compartan palabras.

Cada tema se describe con sus términos más característicos (c-TF-IDF: frecuentes en el tema, raros en los demás).
Los centros de los temas se estiman una sola vez, con los titulares hasta CORTE, y se guardan en nlp/centroides.npy:
los titulares nuevos se asignan al centro más cercano, así los temas (y sus nombres) no cambian cada día.
Salidas: datos_nlp/temas_dia.parquet (titulares por día y tema) y resultados/temas.json (tamaño y términos de cada tema).
"""
import json
import pathlib

import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.feature_extraction.text import CountVectorizer

from corpus import VACIAS

RAIZ = pathlib.Path(__file__).resolve().parents[1]
DATOS = RAIZ / "datos_nlp"
MODELO = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
K = 40
SEMILLA = 2026
CORTE = "2026-11-28"
CENTROS = RAIZ / "nlp" / "centroides.npy"


def main():
    from sentence_transformers import SentenceTransformer

    d = pd.read_parquet(DATOS / "titulares.parquet")
    unicos = pd.Series(d["texto"].unique())
    modelo = SentenceTransformer(MODELO, device="cpu")
    E = modelo.encode(unicos.tolist(), batch_size=256, show_progress_bar=False, normalize_embeddings=True, convert_to_numpy=True)
    if CENTROS.exists():
        centros = np.load(CENTROS)
    else:
        hasta = d.loc[d["fecha"] <= CORTE, "texto"].unique()
        en_corte = unicos.isin(hasta).to_numpy()
        km = MiniBatchKMeans(n_clusters=K, random_state=SEMILLA, batch_size=8192, n_init=5).fit(E[en_corte])
        centros = km.cluster_centers_.astype(np.float32)
        np.save(CENTROS, centros)
    dist = 1 - E.astype(np.float32) @ (centros / np.linalg.norm(centros, axis=1, keepdims=True)).T
    tema = pd.Series(dist.argmin(1), index=unicos)
    d["tema"] = d["texto"].map(tema)
    d.groupby(["fecha", "tema"]).size().rename("titulares").reset_index().to_parquet(DATOS / "temas_dia.parquet", index=False)

    # c-TF-IDF: cada tema es un documento con todos sus titulares.
    docs = d.groupby("tema")["texto"].apply(" ".join)
    vec = CountVectorizer(stop_words=sorted(VACIAS), token_pattern=r"(?u)\b[a-z]{3,}\b", ngram_range=(1, 2), min_df=2)
    X = vec.fit_transform(docs).astype(float)
    tf = X.multiply(1 / X.sum(1))
    idf = np.log(1 + X.sum(1).mean() / np.asarray(X.sum(0)).ravel())
    ctfidf = tf.multiply(idf).tocsr()
    nombres = vec.get_feature_names_out()
    out = []
    for k in docs.index:
        fila = ctfidf[docs.index.get_loc(k)].toarray().ravel()
        out.append({"tema": int(k), "titulares": int((d["tema"] == k).sum()), "terminos": [nombres[i] for i in np.argsort(-fila)[:12]]})
    out = sorted(out, key=lambda x: -x["titulares"])
    (RAIZ / "resultados").mkdir(exist_ok=True)
    (RAIZ / "resultados" / "temas.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    for o in out:
        print(o["tema"], o["titulares"], ", ".join(o["terminos"]))
    print(f"{len(unicos):,} titulares únicos en {K} temas")


if __name__ == "__main__":
    main()
