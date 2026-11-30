"""Sondeo (una petición por recurso): ¿qué medios económicos colombianos publican mapas del sitio (sitemaps)
con el historial de sus artículos? Solo se lee robots.txt y el índice de sitemaps que el propio robots.txt anuncia."""
import re

import requests

MEDIOS = ["https://www.larepublica.co", "https://www.portafolio.co", "https://www.valoraanalitik.com", "https://www.eltiempo.com",
          "https://www.elespectador.com", "https://www.semana.com", "https://www.dinero.com", "https://www.bloomberglinea.com"]
UA = {"User-Agent": "Mozilla/5.0 (compatible; dolar-noticias/1.0; +https://github.com/Forero25/dolar-noticias)"}
for m in MEDIOS:
    try:
        r = requests.get(m + "/robots.txt", headers=UA, timeout=30)
        mapas = re.findall(r"(?im)^sitemap:\s*(\S+)", r.text)
        dis = [l for l in r.text.splitlines() if l.lower().startswith("disallow")][:6]
        print(f"=== {m} robots {r.status_code} · sitemaps: {mapas[:6]} · {dis}")
        for s in mapas[:2]:
            q = requests.get(s, headers=UA, timeout=30)
            locs = re.findall(r"<loc>\s*([^<]+?)\s*</loc>", q.text)
            print(f"   {s} -> {q.status_code}, {len(locs)} entradas; primeras: {locs[:4]}; últimas: {locs[-3:]}")
    except Exception as e:  # noqa: BLE001
        print(f"=== {m} -> error {type(e).__name__}")
