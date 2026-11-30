"""Lo que mueve el dólar: una guía de eventos.

La palabra no es la unidad correcta («reforma» puede ser tributaria o de la salud; «ministro» puede renunciar o dar
una entrevista). La unidad es el evento. El procedimiento:

1. Tipos de evento fijados de antemano, los que según la economía deberían mover el peso (TIPOS, abajo). Cada tipo
   tiene frases semilla que describen el evento y un filtro de palabras que el titular debe contener.
2. Búsqueda por significado: cada titular de La República que pasa algún filtro se convierte en un vector con un
   modelo de lenguaje multilingüe; su parecido con un tipo es la mayor similitud de coseno con sus frases semilla.
   Es del tipo si supera el umbral. Así se separa «radican la reforma tributaria» de «columna sobre la reforma».
3. Un evento es el primer titular de una racha: los titulares del mismo tipo en los 10 días hábiles siguientes se
   tratan como cobertura del mismo hecho.
4. Reacción: cambio de la TRM entre el día hábil anterior al evento y el siguiente (ventana de dos días, que cubre
   el evento publique a la hora que publique), menos lo que explican ese mismo día el dólar global, las monedas de
   México, Brasil, Chile y Perú, el petróleo y el VIX (regresión estimada en todos los días).
5. Inferencia por placebo: para cada tipo, 5.000 conjuntos de días al azar del mismo tamaño y de los mismos años.
   Se pregunta si el promedio de los eventos (dirección) o su tamaño promedio (|reacción|) son raros frente a eso,
   y se corrige por pruebas múltiples (Benjamini-Hochberg) entre tipos.
6. Antes del evento: la misma medida entre el tercer y el primer día hábil previos, para ver si el mercado ya lo
   sabía (o si el evento fue consecuencia del movimiento y no su causa).
"""
import json
import pathlib
import re
import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

RAIZ = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "nlp"))
sys.path.insert(0, str(RAIZ / "analisis"))
import palabras  # noqa: E402
import prensa_nlp  # noqa: E402

SALIDA = RAIZ / "resultados" / "eventos.json"
VECTORES = RAIZ / "datos" / "prensa" / "vectores_eventos.npz"
MODELO = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
UMBRAL = 0.62
RACHA = 10
SEMILLA = 2026

# Cada tipo: frases semilla (el evento contado de varias formas) y filtro de palabras (regex sobre el titular sin tildes).
TIPOS = {
    "calificacion_baja": {
        "es": "Rebajan la calificación de Colombia", "en": "Colombia's credit rating is cut",
        "semillas": ["rebajan la calificacion crediticia de colombia", "colombia pierde el grado de inversion",
                     "moodys baja la calificacion de colombia", "standard and poors rebaja la nota de la deuda de colombia",
                     "fitch degrada la calificacion soberana de colombia", "calificadora cambia a negativa la perspectiva de colombia"],
        "filtro": r"calific|grado de inversion|moody|fitch|standard|\bs p\b|nota soberana|perspectiva negativa"},
    "calificacion_sube": {
        "es": "Mejoran la calificación de Colombia", "en": "Colombia's credit rating is raised",
        "semillas": ["mejoran la calificacion crediticia de colombia", "colombia recupera el grado de inversion",
                     "calificadora sube la nota de colombia", "perspectiva de la calificacion de colombia pasa a estable"],
        "filtro": r"calific|grado de inversion|moody|fitch|standard|\bs p\b|nota soberana"},
    "minhacienda_sale": {
        "es": "Sale el ministro de Hacienda", "en": "Finance minister leaves",
        "semillas": ["renuncia el ministro de hacienda", "nuevo ministro de hacienda de colombia", "sale el ministro de hacienda del gobierno",
                     "presidente designa nuevo ministro de hacienda"],
        "filtro": r"hacienda|minhacienda"},
    "regla_fiscal": {
        "es": "Se flexibiliza o suspende la regla fiscal", "en": "Fiscal rule is loosened or suspended",
        "semillas": ["gobierno suspende la regla fiscal", "activan la clausula de escape de la regla fiscal",
                     "gobierno modifica la regla fiscal para gastar mas", "se incumple la meta de la regla fiscal"],
        "filtro": r"regla fiscal|clausula de escape|carf"},
    "deficit_mayor": {
        "es": "Déficit o deuda mayores de lo previsto", "en": "Deficit or debt above plan",
        "semillas": ["deficit fiscal sera mayor de lo previsto", "gobierno eleva la meta de deficit fiscal",
                     "marco fiscal de mediano plazo preve mas deuda", "recaudo de impuestos cae por debajo de la meta"],
        "filtro": r"deficit|deuda publica|marco fiscal|recaudo|hueco fiscal"},
    "tributaria_radicada": {
        "es": "Radican una reforma tributaria", "en": "Tax reform bill is filed",
        "semillas": ["gobierno radica la reforma tributaria en el congreso", "presentan el proyecto de reforma tributaria",
                     "minhacienda radico la ley de financiamiento"],
        "filtro": r"tributari|ley de financiamiento|impuest"},
    "tributaria_cae": {
        "es": "Se hunde o retiran una reforma tributaria", "en": "Tax reform fails or is withdrawn",
        "semillas": ["se hunde la reforma tributaria en el congreso", "gobierno retira la reforma tributaria",
                     "congreso archiva la ley de financiamiento"],
        "filtro": r"tributari|ley de financiamiento"},
    "banrep_sube": {
        "es": "El Banco de la República sube tasas", "en": "Central bank raises rates",
        "semillas": ["banco de la republica sube las tasas de interes", "emisor aumenta su tasa de interes", "junta del banrep eleva la tasa"],
        "filtro": r"banco de la republica|banrep|emisor|junta directiva"},
    "banrep_baja": {
        "es": "El Banco de la República baja tasas", "en": "Central bank cuts rates",
        "semillas": ["banco de la republica recorta las tasas de interes", "emisor baja su tasa de interes", "junta del banrep reduce la tasa"],
        "filtro": r"banco de la republica|banrep|emisor|junta directiva"},
    "fed_sube": {
        "es": "La Fed sube tasas", "en": "Fed raises rates",
        "semillas": ["la reserva federal sube las tasas de interes", "la fed aumenta su tasa de interes"],
        "filtro": r"\bfed\b|reserva federal"},
    "fed_baja": {
        "es": "La Fed baja tasas", "en": "Fed cuts rates",
        "semillas": ["la reserva federal recorta las tasas de interes", "la fed baja su tasa de interes"],
        "filtro": r"\bfed\b|reserva federal"},
    "exploracion_petrolera": {
        "es": "Se frena la exploración de petróleo o gas", "en": "Oil and gas exploration is halted",
        "semillas": ["gobierno no firmara nuevos contratos de exploracion de petroleo y gas", "fin de la exploracion petrolera en colombia",
                     "gobierno prohibe el fracking", "ministra de minas anuncia que no habra nuevas rondas de exploracion"],
        "filtro": r"exploraci|fracking|contratos petroleros|nuevos contratos|rondas"},
    "ecopetrol_cupula": {
        "es": "Cambio en la cúpula de Ecopetrol", "en": "Ecopetrol leadership change",
        "semillas": ["renuncia el presidente de ecopetrol", "nuevo presidente de ecopetrol", "cambio en la junta directiva de ecopetrol"],
        "filtro": r"ecopetrol"},
    "riesgo_institucional": {
        "es": "Constituyente, expropiación o emergencia económica", "en": "Constituent assembly, expropriation or economic emergency",
        "semillas": ["petro propone una asamblea nacional constituyente", "gobierno plantea expropiaciones", "presidente decreta la emergencia economica",
                     "gobierno convoca consulta popular"],
        "filtro": r"constituyente|expropi|emergencia economica|consulta popular|conmocion"},
    "crisis_gabinete": {
        "es": "Crisis de gabinete", "en": "Cabinet crisis",
        "semillas": ["presidente pide la renuncia protocolaria a todo su gabinete", "crisis ministerial en el gobierno", "salen varios ministros del gabinete"],
        "filtro": r"gabinete|ministros|ministerial|renuncia protocolaria"},
    "paro_nacional": {
        "es": "Paro nacional o protestas masivas", "en": "National strike or mass protests",
        "semillas": ["paro nacional en colombia", "bloqueos y protestas en todo el pais", "manifestaciones masivas contra el gobierno"],
        "filtro": r"paro|protest|bloqueo|manifestac"},
    "eleccion_presidencial": {
        "es": "Resultado de elección presidencial", "en": "Presidential election result",
        "semillas": ["resultados de la primera vuelta presidencial", "gana la segunda vuelta y sera el nuevo presidente de colombia",
                     "candidato pasa a segunda vuelta presidencial"],
        "filtro": r"vuelta|presidencial|elecci|gana la presidencia|presidente electo"},
    "eeuu_castigo": {
        "es": "Aranceles, sanciones o descertificación de EE. UU.", "en": "US tariffs, sanctions or decertification",
        "semillas": ["estados unidos impone aranceles a colombia", "trump anuncia aranceles a los productos colombianos",
                     "estados unidos descertifica a colombia en la lucha antidrogas", "estados unidos sanciona al presidente de colombia"],
        "filtro": r"arancel|descertific|sancion|ofac|lista clinton"},
}


def candidatos(d: pd.DataFrame) -> pd.DataFrame:
    """Titulares que pasan el filtro de algún tipo (sin opinión y sin reportes del propio mercado)."""
    d = d[~d["opinion"] & ~d["mercado"]].copy()
    for k, t in TIPOS.items():
        d[f"f_{k}"] = d["texto"].str.contains(t["filtro"], regex=True)
    return d[d[[f"f_{k}" for k in TIPOS]].any(axis=1)].reset_index(drop=True)


def vectores(textos: list[str]) -> np.ndarray:
    """Con caché: solo se calculan los vectores de titulares nuevos."""
    from sentence_transformers import SentenceTransformer
    viejos = {}
    if VECTORES.exists():
        z = np.load(VECTORES, allow_pickle=True)
        viejos = dict(zip(z["textos"], z["vectores"]))
    faltan = [t for t in dict.fromkeys(textos) if t not in viejos]
    modelo = SentenceTransformer(MODELO, device="cpu")
    if faltan:
        E = modelo.encode(faltan, batch_size=128, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
        viejos.update(zip(faltan, E.astype(np.float16)))
        np.savez(VECTORES, textos=np.array(list(viejos), dtype=object), vectores=np.stack(list(viejos.values())))
    return np.stack([viejos[t] for t in textos]).astype(np.float32), modelo


def clasificar(c: pd.DataFrame) -> pd.DataFrame:
    E, modelo = vectores(c["texto"].tolist())
    for k, t in TIPOS.items():
        S = modelo.encode(t["semillas"], normalize_embeddings=True, convert_to_numpy=True)
        c[f"s_{k}"] = np.where(c[f"f_{k}"], (E @ S.T).max(1), 0.0)
    s = c[[f"s_{k}" for k in TIPOS]].to_numpy()
    c["tipo"] = np.where(s.max(1) >= UMBRAL, np.array(list(TIPOS))[s.argmax(1)], None)
    c["similitud"] = s.max(1)
    return c


def eventos(c: pd.DataFrame, habiles: pd.DatetimeIndex) -> pd.DataFrame:
    """Primer titular de cada racha; los del mismo tipo en los RACHA días hábiles siguientes son el mismo hecho."""
    pos = pd.Series(np.arange(len(habiles)), index=habiles)
    c = c.dropna(subset=["tipo"]).sort_values("fecha_hora")
    c["i"] = c["dia"].map(pos)
    filas = []
    for k, g in c.groupby("tipo"):
        ultimo = -10**9
        for r in g.itertuples():
            if r.i - ultimo > RACHA:
                filas.append({"tipo": k, "dia": r.dia, "i": r.i, "texto": r.texto, "url": r.url, "similitud": r.similitud,
                              "cobertura": int(((g["i"] >= r.i) & (g["i"] <= r.i + RACHA)).sum())})
            if r.i - ultimo > RACHA:
                ultimo = r.i
    return pd.DataFrame(filas)


def anormal(mk: pd.DataFrame, controles: list[str], desde: int, hasta: int) -> pd.Series:
    """Cambio de la TRM entre t+desde y t+hasta (puntos básicos), menos lo que explican los mercados globales en la
    misma ventana. Índice: el día t del evento."""
    l = np.log(mk["trm"])
    y = (l.shift(-hasta) - l.shift(-desde)) * 1e4
    X = pd.DataFrame({c: mk[c].rolling(hasta - desde).sum().shift(-hasta) for c in controles})
    base = pd.concat([y.rename("y"), X], axis=1).dropna()
    m = sm.OLS(base["y"], sm.add_constant(base[controles])).fit()
    return (base["y"] - m.predict(sm.add_constant(base[controles]))).reindex(mk.index)


def placebo(a: pd.Series, dias: pd.DatetimeIndex, reps=5000) -> dict:
    """Días al azar de los mismos años; ¿qué tan raro es el promedio de los eventos?"""
    rng = np.random.default_rng(SEMILLA)
    a = a.dropna()
    ev = a.reindex(dias).dropna()
    if len(ev) == 0:
        return {}
    por_anio = {y: a[a.index.year == y].to_numpy() for y in set(ev.index.year)}
    anios = ev.index.year.to_numpy()
    sims = np.array([[rng.choice(por_anio[y]) for y in anios] for _ in range(reps)])
    m, s = ev.mean(), np.abs(ev).mean()
    pm = float((np.abs(sims.mean(1)) >= abs(m)).mean())
    ps = float((np.abs(sims).mean(1) >= s).mean())
    tipico = float(np.abs(a).mean())
    boot = np.array([rng.choice(ev.to_numpy(), len(ev)).mean() for _ in range(2000)])
    return {"n": int(len(ev)), "media_pb": round(float(m), 1), "ic95": [round(float(x), 1) for x in np.quantile(boot, [0.025, 0.975])],
            "p_direccion": round(pm, 4), "tamano_pb": round(float(s), 1), "tamano_tipico_pb": round(tipico, 1),
            "veces_lo_normal": round(float(s / tipico), 2), "p_tamano": round(ps, 4),
            "debilita": round(float((ev > 0).mean()), 3)}


def main():
    mk = palabras.panel_mercado()
    mk["trm"] = pd.read_csv(RAIZ / "datos_publicos" / "trm.csv", parse_dates=["fecha"]).set_index("fecha")["trm"].reindex(mk.index)
    controles = [c for c in palabras.CONTROLES if c in mk and c != "r_ayer"]
    d = prensa_nlp.cargar()
    d = d.join(prensa_nlp.ventanas(d["fecha_hora"], mk.index)).dropna(subset=["dia"])
    d = d[d["dia"] >= pd.Timestamp(palabras.INICIO)]
    c = clasificar(candidatos(d))
    ev = eventos(c, mk.index)
    reac = anormal(mk, controles, -1, 1)
    antes = anormal(mk, controles, -3, -1)
    despues = anormal(mk, controles, 1, 5)
    out = {"titulares": int(len(d)), "candidatos": int(len(c)), "clasificados": int(c["tipo"].notna().sum()), "umbral": UMBRAL,
           "modelo": MODELO, "racha_dias": RACHA, "controles": controles, "tipos": {}}
    for k, t in TIPOS.items():
        e = ev[ev["tipo"] == k]
        dias = pd.DatetimeIndex(e["dia"])
        r = placebo(reac, dias)
        if not r:
            continue
        r["antes"] = placebo(antes, dias, reps=1000)
        r["despues"] = placebo(despues, dias, reps=1000)
        eva = e.assign(reaccion=reac.reindex(dias).to_numpy()).dropna(subset=["reaccion"])
        top = eva.reindex(eva["reaccion"].abs().sort_values(ascending=False).index).head(3)
        r["mayores"] = [{"fecha": str(x.dia.date()), "titular": x.texto, "url": x.url, "reaccion_pb": round(float(x.reaccion), 1)} for x in top.itertuples()]
        r["titulares_clasificados"] = int((c["tipo"] == k).sum())
        out["tipos"][k] = {"es": t["es"], "en": t["en"]} | r
        # Muestra para revisar a mano la precisión: los más parecidos y los que apenas pasan el umbral.
        g = c[c["tipo"] == k].sort_values("similitud")
        print(f"\n### {k} · {len(e)} eventos · {len(g)} titulares · media {r['media_pb']} pb {r['ic95']} p={r['p_direccion']} · tamaño x{r['veces_lo_normal']} p={r['p_tamano']}")
        for x in pd.concat([g.head(6), g.sample(min(6, len(g)), random_state=1)]).drop_duplicates("texto").itertuples():
            print(f"   {x.similitud:.2f} {x.dia.date()} {x.texto}")
    tipos = list(out["tipos"])
    for clave in ("p_direccion", "p_tamano"):
        q = multipletests([out["tipos"][k][clave] for k in tipos], method="fdr_bh")[1]
        for k, v in zip(tipos, q):
            out["tipos"][k][clave.replace("p_", "q_")] = round(float(v), 4)
    SALIDA.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")


if __name__ == "__main__":
    main()
