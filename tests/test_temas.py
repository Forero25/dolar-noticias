"""Asignación de temas y términos característicos (nlp/temas.py), sin el modelo de lenguaje."""
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "nlp"))
import temas  # noqa: E402


def test_asignar_usa_el_centro_mas_cercano_por_coseno():
    centros = np.array([[10.0, 0.0], [0.0, 0.5]])          # normas distintas: solo cuenta la dirección
    E = np.array([[0.9, 0.1], [0.2, 0.98], [0.6, 0.8]])
    E = E / np.linalg.norm(E, axis=1, keepdims=True)
    assert temas.asignar(E, centros).tolist() == [0, 1, 1]


def test_cada_tema_se_describe_con_lo_que_lo_distingue():
    filas = ([(0, "dolar sube fuerte mercado")] * 30 + [(0, "petroleo mercado")] * 2
             + [(1, "petroleo brent cae mercado")] * 20 + [(1, "dolar mercado")] * 2
             + [(2, "banco republica tasas mercado")] * 10 + [(2, "petroleo dolar mercado")])
    d = pd.DataFrame(filas, columns=["tema", "texto"])
    out = temas.terminos_por_tema(d, n=3)
    assert [o["tema"] for o in out] == [0, 1, 2] and [o["titulares"] for o in out] == [32, 22, 11]
    t = {o["tema"]: o["terminos"] for o in out}
    assert t[0][0] == "dolar" and t[1][0] == "petroleo"
    # «sube» y «brent» solo están en un tema: como antes, un término tiene que aparecer en al menos dos.
    assert not {"sube", "brent"} & set(sum(t.values(), []))


def test_los_pares_de_palabras_no_cruzan_de_un_titular_a_otro():
    d = pd.DataFrame([(0, "mercado colombia")] * 5 + [(0, "colombia dolar")] * 5
                     + [(1, "mercado colombia")] * 2 + [(1, "colombia dolar")] * 2, columns=["tema", "texto"])
    terminos = set(sum((o["terminos"] for o in temas.terminos_por_tema(d, n=20)), []))
    assert {"mercado colombia", "colombia dolar"} <= terminos
    assert not {"colombia colombia", "dolar mercado", "dolar colombia"} & terminos
