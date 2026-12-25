"""Corpus de titulares (nlp/corpus.py): qué titulares entran y cómo se cuentan los términos por día. Sin red."""
import gzip
import pathlib
import sys

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "nlp"))
import corpus  # noqa: E402


def escribir(carpeta: pathlib.Path, dia: str, lineas: list[str]):
    with gzip.open(carpeta / f"{dia}.txt.gz", "wt", encoding="utf-8") as g:
        g.write("\n".join(lineas))


def test_leer_cuenta_cada_titular_una_vez_por_dia_y_descarta_los_cortos(tmp_path, monkeypatch):
    monkeypatch.setattr(corpus, "TEXTOS", tmp_path)
    escribir(tmp_path, "20261201", ["dolar sube con el petroleo", "dolar sube con el petroleo ", "dolar sube", ""])
    escribir(tmp_path, "20261202", ["dolar sube con el petroleo", "peso colombiano se fortalece hoy"])
    d = corpus.leer()
    assert d["fecha"].dt.strftime("%Y-%m-%d").tolist() == ["2026-12-01", "2026-12-02", "2026-12-02"]
    assert d["texto"].tolist() == ["dolar sube con el petroleo", "dolar sube con el petroleo", "peso colombiano se fortalece hoy"]
    assert set(d.columns) == {"fecha", "texto", "idioma"}


def test_leer_decodifica_en_utf8(tmp_path, monkeypatch):
    """Quitar tildes no deja todo en ASCII (ß, ø, œ siguen); el archivo se lee en UTF-8 en cualquier sistema."""
    monkeypatch.setattr(corpus, "TEXTOS", tmp_path)
    with gzip.open(tmp_path / "20261203.txt.gz", "wb") as g:
        g.write("bundesbank straße dolar sube\nkrone øre pierde fuerza".encode("utf-8"))
    assert corpus.leer()["texto"].tolist() == ["bundesbank straße dolar sube", "krone øre pierde fuerza"]


def test_terminos_por_dia_cuenta_titulares_no_repeticiones():
    d = pd.DataFrame({"fecha": pd.to_datetime(["2026-12-01"] * 3 + ["2026-12-02"] * 2),
                      "texto": ["dolar dolar sube fuerte", "dolar baja news html", "petroleo sube",
                                "dolar sube", "peso cae"]})
    t = corpus.terminos_por_dia(d, min_titulares=2).set_index(["fecha", "termino"])["titulares"]
    dia1, dia2 = pd.Timestamp("2026-12-01"), pd.Timestamp("2026-12-02")
    assert t[(dia1, "dolar")] == 2          # dos titulares, aunque uno repita la palabra
    assert t[(dia1, "sube")] == 2 and t[(dia2, "dolar")] == 1
    assert t[(dia1, "dolar sube")] == 1 and t[(dia2, "dolar sube")] == 1   # pares de palabras
    terminos = set(t.index.get_level_values("termino"))
    assert not terminos & {"news", "html"}                       # restos de enlaces fuera
    assert "petroleo" not in terminos and "peso" not in terminos  # aparecen en un solo titular: bajo el mínimo
