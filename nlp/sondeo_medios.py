"""Sondeo (pocas peticiones): estructura de los mapas del sitio de La República y Portafolio."""
import gzip
import re

import requests

UA = {"User-Agent": "Mozilla/5.0 (compatible; dolar-noticias/1.0; +https://github.com/Forero25/dolar-noticias)"}


def get(u):
    r = requests.get(u, headers=UA, timeout=60)
    b = r.content
    if b[:2] == b"\x1f\x8b":
        b = gzip.decompress(b)
    return r.status_code, b.decode("utf-8", "replace")


st, idx = get("https://www.larepublica.co/sitemapindex")
locs = re.findall(r"<loc>\s*([^<]+?)\s*</loc>", idx)
print("LR índice:", st, len(locs), locs[-5:])
for u in (locs[1], locs[-1]):
    st, x = get(u)
    n = len(re.findall(r"<url>", x))
    print(f"LR {u} -> {st}, {n} urls\n{x[:1500]}\n")
st, idx = get("https://www.portafolio.co/sitemap-index.xml")
locs = re.findall(r"<loc>\s*([^<]+?)\s*</loc>", idx)
print("PF índice:", st, len(locs), [l for l in locs if "tag" not in l][:30])
art = [l for l in locs if "tag" not in l and "news" not in l and "images" not in l and "videos" not in l]
if art:
    st, x = get(art[-1])
    print(f"PF {art[-1]} -> {st}, {len(re.findall('<url>', x))} urls\n{x[:1500]}")
