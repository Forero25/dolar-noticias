"""Prueba de acceso (solo lectura, una petición por sitio): ¿se pueden leer las transcripciones de discursos
publicadas por la Presidencia? Si un sitio pide captcha o bloquea, no se insiste."""
import re

import requests

SITIOS = {
    "petro": "https://petro.presidencia.gov.co/prensa/Paginas/default.aspx",
    "duque": "https://idm.presidencia.gov.co/prensa/Paginas/default.aspx",
    "santos": "https://es.presidencia.gov.co/discursos",
}
UA = {"User-Agent": "dolar-noticias (proyecto de investigación; github.com/Forero25/dolar-noticias)"}
for nombre, url in SITIOS.items():
    base = re.match(r"https://[^/]+", url).group(0)
    for u in (base + "/robots.txt", url):
        try:
            r = requests.get(u, headers=UA, timeout=30)
            cuerpo = r.text
            print(f"--- {nombre} {u} -> {r.status_code}, {len(cuerpo):,} caracteres, captcha={'captcha' in cuerpo.lower()}")
            if u.endswith("robots.txt"):
                print(cuerpo[:600])
            else:
                enlaces = sorted(set(re.findall(r'href="([^"]*(?:Discurso|discurso|Palabras|palabras)[^"]*)"', cuerpo)))
                print(len(enlaces), "enlaces con 'discurso' o 'palabras':", enlaces[:8])
        except Exception as e:  # noqa: BLE001
            print(f"--- {nombre} {u} -> error {type(e).__name__}: {e}")
