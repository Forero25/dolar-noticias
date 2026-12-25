"""La tabla de la guía de eventos del README (nlp/tabla_readme.py). Sin red."""
import json
import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "nlp"))
import tabla_readme as tr  # noqa: E402


def tipo(es, n, media, veces, pd_, qd, pt, qt):
    return {"es": es, "n": n, "media_pb": media, "veces_lo_normal": veces, "p_direccion": pd_, "q_direccion": qd,
            "p_tamano": pt, "q_tamano": qt}


EV = {"titulares": 265775, "candidatos": 1052, "clasificados": 309, "tipos": {
    "b": tipo("Sube la tasa", 25, 4.6, 1.27, 0.8345, 0.9183, 0.2571, 0.3982),
    "a": tipo("Elección", 3, -76.4, 4.31, 0.301, 0.7311, 0.0002, 0.0068),
    "c": tipo("Paro", 8, 23.0, 1.4, 0.5134, 0.9183, 0.0832, 0.2357)}}


def test_ordena_por_el_valor_p_del_tamano_con_signo_y_coma_decimal():
    s = tr.seccion(EV)
    filas = [l for l in s.splitlines() if l.startswith("| ") and not l.startswith("| Tipo")]
    assert filas == ["| Elección | 3 | -76 | 4,3 | 0,301 / 0,731 | 0,000 / 0,007 |",
                     "| Paro | 8 | +23 | 1,4 | 0,513 / 0,918 | 0,083 / 0,236 |",
                     "| Sube la tasa | 25 | +5 | 1,3 | 0,835 / 0,918 | 0,257 / 0,398 |"]
    assert "Titulares con día de mercado asignado: 265.775; candidatos por tema y acción: 1.052" in s
    assert "Solo «Elección» pasa la corrección completa (q < 0,1)." in s


def test_la_frase_cambia_con_lo_que_pasa_la_correccion():
    ninguno = {**EV, "tipos": {k: {**t, "q_tamano": 0.5, "q_direccion": 0.5} for k, t in EV["tipos"].items()}}
    assert "Ningún tipo pasa la corrección completa" in tr.seccion(ninguno)
    dos = {**EV, "tipos": {**EV["tipos"], "c": {**EV["tipos"]["c"], "q_direccion": 0.04}}}
    assert "Pasan la corrección completa (q < 0,1): «Elección» y «Paro»." in tr.seccion(dos)


def test_actualizar_reemplaza_solo_la_seccion_marcada():
    texto = f"antes\n{tr.INICIO}\nvieja\n{tr.FIN}\ndespués\n"
    nuevo = tr.actualizar(texto, EV)
    assert nuevo.startswith("antes\n" + tr.INICIO) and nuevo.endswith(tr.FIN + "\ndespués\n") and "vieja" not in nuevo
    assert tr.actualizar(nuevo, EV) == nuevo
    with pytest.raises(SystemExit, match="una sola sección"):
        tr.actualizar("sin marcas", EV)


def test_el_readme_coincide_con_resultados_eventos_json():
    """La tabla publicada es la que sale del JSON publicado; si no, corre python nlp/tabla_readme.py."""
    ev = json.loads(tr.EVENTOS.read_text(encoding="utf-8"))
    texto = tr.README.read_text(encoding="utf-8")
    assert tr.actualizar(texto, ev) == texto
