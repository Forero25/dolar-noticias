"""Titulares de la prensa económica colombiana, desde los mapas del sitio (sitemaps) que los propios medios
publican para los buscadores: La República (desde 2012) y Portafolio (desde 2016).

Cada entrada trae el enlace del artículo, cuyo último tramo es el titular («dolar-cierra-al-alza-por-...»), la
sección y la hora de publicación con minutos y zona horaria. Eso permite algo que GDELT no permitía: separar lo que
se publicó antes de que abriera el mercado de lo que se publicó después.

Se leen solo los mapas del sitio que robots.txt anuncia, con pausas entre peticiones; no se visitan los artículos.
Los textos quedan en la caché del flujo (datos/prensa/), no en el repositorio; se publican solo conteos diarios.
"""
import gzip
import json
import pathlib
import re
import sys
import time
from urllib.parse import unquote, urlparse

import pandas as pd
import requests

RAIZ = pathlib.Path(__file__).resolve().parents[1]
CARPETA = RAIZ / "datos" / "prensa"
ESTADO = CARPETA / "estado.json"
RESUMEN = RAIZ / "datos_publicos" / "prensa_resumen.csv"
UA = {"User-Agent": "Mozilla/5.0 (compatible; dolar-noticias/1.0; +https://github.com/Forero25/dolar-noticias)"}
PAUSA = 2.0
MESES = {m: i for i, m in enumerate(["January", "February", "March", "April", "May", "June", "July", "August", "September",
                                     "October", "November", "December"], 1)}
FUENTES = {
    "larepublica": {"indice": "https://www.larepublica.co/sitemapindex",
                    "mapa": re.compile(r"articles_([A-Za-z]+)_(\d{4})\.xml\.gz$")},
    "portafolio": {"indice": "https://www.portafolio.co/sitemap-index.xml",
                   "mapa": re.compile(r"sitemap-articles-(\d{4})-(\d{2})\.xml\.gz$")},
}


def bajar(u: str, s: requests.Session) -> str:
    for intento in range(3):
        try:
            r = s.get(u, headers=UA, timeout=60)
            if r.status_code == 200:
                b = r.content
                return (gzip.decompress(b) if b[:2] == b"\x1f\x8b" else b).decode("utf-8", "replace")
            if r.status_code in (403, 429):
                sys.exit(f"{u} respondió {r.status_code}: se detiene la descarga, sin insistir.")
        except requests.RequestException:
            pass
        time.sleep(10 * (intento + 1))
    raise RuntimeError(f"No se pudo bajar {u}")


def mes_de(fuente: str, url: str) -> str | None:
    m = FUENTES[fuente]["mapa"].search(url)
    if not m:
        return None
    if fuente == "larepublica":
        return f"{m.group(2)}-{MESES[m.group(1)]:02d}" if m.group(1) in MESES else None
    return f"{m.group(1)}-{m.group(2)}"


def titular(url: str) -> tuple[str, str]:
    """Sección y texto del titular a partir del enlace: el último tramo, sin el número del artículo."""
    partes = [p for p in unquote(urlparse(url).path).split("/") if p]
    seccion = partes[0] if partes else ""
    ultimo = re.sub(r"-\d+$", "", partes[-1]) if partes else ""
    return seccion, " ".join(w for w in ultimo.lower().split("-") if w)


def entradas(xml: str) -> list[tuple[str, str]]:
    out = []
    for bloque in re.findall(r"<url>(.*?)</url>", xml, flags=re.S):
        loc = re.search(r"<loc>\s*([^<]+?)\s*</loc>", bloque)
        fecha = (re.search(r"<news:publication_date>\s*([^<]+?)\s*</news:publication_date>", bloque)
                 or re.search(r"<lastmod>\s*([^<]+?)\s*</lastmod>", bloque))
        if loc and fecha:
            out.append((loc.group(1), fecha.group(1)))
    return out


def a_bogota(x: pd.Series) -> pd.Series:
    t = pd.to_datetime(x, utc=True, errors="coerce", format="mixed")
    return t.dt.tz_convert("America/Bogota").dt.tz_localize(None)


def main(limite_segundos: float = 60 * 60 * 4):
    t0 = time.time()
    CARPETA.mkdir(parents=True, exist_ok=True)
    estado = json.loads(ESTADO.read_text(encoding="utf-8")) if ESTADO.exists() else {}
    s = requests.Session()
    actual = pd.Timestamp.now(tz="America/Bogota").strftime("%Y-%m")
    for fuente, cfg in FUENTES.items():
        idx = re.findall(r"<loc>\s*([^<]+?)\s*</loc>", bajar(cfg["indice"], s))
        mapas = sorted({(mes_de(fuente, u), u) for u in idx if mes_de(fuente, u)})
        hechos = set(estado.get(fuente, []))
        for mes, u in mapas:
            # El mes en curso y el anterior se vuelven a leer: siguen llegando artículos.
            if mes in hechos and mes < (pd.Period(actual) - 1).strftime("%Y-%m"):
                continue
            if time.time() - t0 > limite_segundos:
                break
            time.sleep(PAUSA)
            filas = []
            for loc, fecha in entradas(bajar(u, s)):
                seccion, texto = titular(loc)
                if len(texto.split()) >= 3:
                    filas.append({"medio": fuente, "url": loc, "seccion": seccion, "fecha_hora": fecha, "texto": texto})
            d = pd.DataFrame(filas)
            if len(d):
                d["fecha_hora"] = a_bogota(d["fecha_hora"])
                d.to_parquet(CARPETA / f"{fuente}_{mes}.parquet", index=False)
            hechos.add(mes)
            estado[fuente] = sorted(hechos)
            ESTADO.write_text(json.dumps(estado), encoding="utf-8")
            print(fuente, mes, len(d), flush=True)
    todo = pd.concat([pd.read_parquet(f) for f in CARPETA.glob("*.parquet")], ignore_index=True).drop_duplicates("url")
    r = todo.assign(fecha=todo["fecha_hora"].dt.normalize()).groupby(["fecha", "medio"]).size().unstack(fill_value=0)
    RESUMEN.parent.mkdir(exist_ok=True)
    r.to_csv(RESUMEN)
    print("artículos:", len(todo), "·", todo.groupby("medio").size().to_dict())


if __name__ == "__main__":
    main()
