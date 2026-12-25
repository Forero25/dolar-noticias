"""Escribe en el README la tabla de la guía de eventos a partir de resultados/eventos.json.

El flujo «Guía de eventos» recalcula resultados/eventos.json cada semana, pero la tabla del README se copiaba a mano y
se quedaba atrás: el 25-dic-2026 todavía mostraba la corrida del 7-dic (15 eventos de aranceles en vez de 16, valores
p distintos). Ahora el flujo corre este script después de la guía y guarda el README junto con el JSON.

    python nlp/tabla_readme.py            # reescribe la sección marcada del README
    python nlp/tabla_readme.py --revisar  # sale con error si el README no coincide con el JSON
"""
from __future__ import annotations

import json
import pathlib
import re
import sys

RAIZ = pathlib.Path(__file__).resolve().parents[1]
README = RAIZ / "README.md"
EVENTOS = RAIZ / "resultados" / "eventos.json"
INICIO, FIN = "<!-- eventos:inicio -->", "<!-- eventos:fin -->"
Q = 0.1   # umbral de la corrección por pruebas múltiples (Benjamini-Hochberg)


def co(x: float, decimales: int) -> str:
    return f"{x:.{decimales}f}".replace(".", ",")


def miles(n: int) -> str:
    return f"{n:,}".replace(",", ".")


def lista(nombres: list[str]) -> str:
    return nombres[0] if len(nombres) == 1 else ", ".join(nombres[:-1]) + " y " + nombres[-1]


def seccion(ev: dict) -> str:
    """Corpus, tabla ordenada por el valor p del tamaño y la frase de qué pasa la corrección."""
    tipos = sorted(ev["tipos"].values(), key=lambda t: (t["p_tamano"], t["p_direccion"], t["es"]))
    filas = [f"| {t['es']} | {t['n']} | {t['media_pb']:+.0f} | {co(t['veces_lo_normal'], 1)} | "
             f"{co(t['p_direccion'], 3)} / {co(t['q_direccion'], 3)} | {co(t['p_tamano'], 3)} / {co(t['q_tamano'], 3)} |"
             for t in tipos]
    pasan = [f"«{t['es']}»" for t in tipos if min(t["q_direccion"], t["q_tamano"]) < Q]
    if not pasan:
        frase = f"Ningún tipo pasa la corrección completa (q < {co(Q, 1)})."
    elif len(pasan) == 1:
        frase = f"Solo {pasan[0]} pasa la corrección completa (q < {co(Q, 1)})."
    else:
        frase = f"Pasan la corrección completa (q < {co(Q, 1)}): {lista(pasan)}."
    return "\n".join([
        f"{INICIO}",
        f"Titulares con día de mercado asignado: {miles(ev['titulares'])}; candidatos por tema y acción: "
        f"{miles(ev['candidatos'])}; clasificados en un tipo: {miles(ev['clasificados'])}.",
        "",
        "| Tipo | Eventos | Cambio (pb) | Tamaño vs. normal | p / q dirección | p / q tamaño |",
        "|---|---|---|---|---|---|",
        *filas,
        "",
        frase,
        FIN,
    ])


def actualizar(texto: str, ev: dict) -> str:
    patron = re.compile(re.escape(INICIO) + r".*?" + re.escape(FIN), re.S)
    if len(patron.findall(texto)) != 1:
        raise SystemExit(f"README: se esperaba una sola sección entre {INICIO} y {FIN}")
    return patron.sub(lambda _: seccion(ev), texto)


def main(argv: list[str]) -> int:
    ev = json.loads(EVENTOS.read_text(encoding="utf-8"))
    actual = README.read_text(encoding="utf-8")
    nuevo = actualizar(actual, ev)
    if "--revisar" in argv:
        if nuevo != actual:
            print("La tabla de eventos del README no coincide con resultados/eventos.json: corre python nlp/tabla_readme.py",
                  file=sys.stderr)
            return 1
        return 0
    if nuevo != actual:
        README.write_text(nuevo, encoding="utf-8")
        print("README actualizado")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
