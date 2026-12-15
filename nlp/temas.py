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
from scipy import sparse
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


def asignar(E: np.ndarray, centros: np.ndarray) -> np.ndarray:
    """Tema de cada titular: el centro más cercano por similitud coseno (E ya viene normalizada)."""
    dist = 1 - E.astype(np.float32) @ (centros / np.linalg.norm(centros, axis=1, keepdims=True)).T
    return dist.argmin(1)


def terminos_por_tema(d: pd.DataFrame, n: int = 12) -> list[dict]:
    """c-TF-IDF: cada tema es un documento con todos sus titulares; los términos frecuentes en el tema y raros en
    los demás lo describen. Devuelve los temas de mayor a menor tamaño.

    Los términos se cuentan titular por titular y luego se suman por tema. Antes se unían los titulares de un tema en
    un solo texto, y los pares de palabras cruzaban de un titular al siguiente: «colombia colombia» salía entre los
    términos de un tema porque muchos titulares terminan y empiezan con «colombia». Como antes, un término tiene que
    aparecer en al menos dos temas."""
    vec = CountVectorizer(stop_words=sorted(VACIAS), token_pattern=r"(?u)\b[a-z]{3,}\b", ngram_range=(1, 2))
    Xt = vec.fit_transform(d["texto"])
    ids, inv = np.unique(d["tema"].to_numpy(), return_inverse=True)
    agrupa = sparse.csr_matrix((np.ones(len(inv)), (inv, np.arange(len(inv)))), shape=(len(ids), len(inv)))
    X = (agrupa @ Xt).astype(float).tocsc()
    en_dos = np.asarray((X > 0).sum(0)).ravel() >= 2
    X = X[:, en_dos].tocsr()
    tf = X.multiply(1 / X.sum(1))
    idf = np.log(1 + X.sum(1).mean() / np.asarray(X.sum(0)).ravel())
    ctfidf = tf.multiply(idf).tocsr()
    nombres = vec.get_feature_names_out()[en_dos]
    out = []
    for i, k in enumerate(ids):
        fila = ctfidf[i].toarray().ravel()
        out.append({"tema": int(k), "titulares": int((inv == i).sum()), "terminos": [nombres[j] for j in np.argsort(-fila)[:n]]})
    return sorted(out, key=lambda x: -x["titulares"])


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
    tema = pd.Series(asignar(E, centros), index=unicos)
    d["tema"] = d["texto"].map(tema)
    d.groupby(["fecha", "tema"]).size().rename("titulares").reset_index().to_parquet(DATOS / "temas_dia.parquet", index=False)

    out = terminos_por_tema(d)
    (RAIZ / "resultados").mkdir(exist_ok=True)
    (RAIZ / "resultados" / "temas.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    for o in out:
        print(o["tema"], o["titulares"], ", ".join(o["terminos"]))
    print(f"{len(unicos):,} titulares únicos en {K} temas")


if __name__ == "__main__":
    main()
