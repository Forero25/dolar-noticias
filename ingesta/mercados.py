"""Variables de mercado que la literatura asocia al peso colombiano.

FRED (sin clave, archivo fredgraph.csv): petróleo Brent, dólar amplio, tasas del Tesoro, VIX, tasa de la Fed,
expectativas de inflación y monedas de pares (peso mexicano, real brasileño).
Yahoo Finance: peso chileno, sol peruano, el ETF de bonos emergentes (EMB) y el cierre diario del peso
colombiano (COP=X), que se usa solo para comparar con la TRM, no como variable del modelo.
Los precios no se publican en el repositorio: viven en la caché del flujo.
"""
import io, pathlib, sys, time

import pandas as pd
import requests
import yfinance as yf

RAIZ = pathlib.Path(__file__).resolve().parents[1]
FRED = {"DCOILBRENTEU": "brent", "DTWEXBGS": "dolar_amplio", "DGS10": "tesoro_10a", "DGS2": "tesoro_2a",
        "VIXCLS": "vix", "DFF": "tasa_fed", "T5YIE": "inflacion_esperada_5a", "DEXMXUS": "usd_mxn", "DEXBZUS": "usd_brl"}
YAHOO = {"CLP=X": "usd_clp", "PEN=X": "usd_pen", "EMB": "bonos_emergentes", "COP=X": "usd_cop_cierre"}


INTENTOS = 6


def _leer_fred(texto: str, serie: str) -> pd.Series:
    """Lee el CSV de FRED; si la respuesta no tiene la forma esperada (por ejemplo, una página de mantenimiento
    con estado 200), lanza ValueError para que cuente como intento fallido y no como datos."""
    d = pd.read_csv(io.StringIO(texto), na_values=".")
    if d.shape[1] != 2 or d.columns[1] != serie or d.empty:
        raise ValueError(f"respuesta de FRED sin la forma esperada para {serie}")
    return d.set_index(pd.to_datetime(d.iloc[:, 0])).iloc[:, 1].astype(float)


def fred(serie: str) -> pd.Series | None:
    """Baja una serie de FRED con reintentos (errores HTTP, de red o de formato). Devuelve None si no lo logra."""
    for intento in range(INTENTOS):
        try:
            r = requests.get("https://fred.stlouisfed.org/graph/fredgraph.csv", params={"id": serie}, timeout=60)
            if r.ok:
                return _leer_fred(r.text, serie)
            motivo = f"HTTP {r.status_code}"
        except (requests.RequestException, ValueError) as e:
            motivo = type(e).__name__
        print(f"FRED {serie}: intento {intento + 1} de {INTENTOS} falló ({motivo})")
        if intento < INTENTOS - 1:
            time.sleep(min(2 ** intento * 5, 120))
    return None


def con_respaldo(nuevas: dict, anterior: pd.DataFrame | None) -> dict:
    """Si una serie de FRED no se pudo bajar, usa la de la corrida anterior (la caché del flujo) y lo avisa.
    Sin copia anterior no hay respaldo honesto posible: se detiene en vez de guardar una columna vacía."""
    salida = {}
    for nombre, s in nuevas.items():
        if s is not None:
            salida[nombre] = s
        elif anterior is not None and nombre in anterior and anterior[nombre].notna().any():
            print(f"::warning::FRED no respondió para {nombre}: se conserva la serie de la corrida anterior "
                  f"(hasta {anterior[nombre].last_valid_index().date()})")
            salida[nombre] = anterior[nombre]
        else:
            sys.exit(f"FRED no respondió para {nombre} y no hay copia anterior")
    return salida


def yahoo(t: str) -> pd.Series:
    d = yf.download(t, start="2016-01-01", interval="1d", auto_adjust=True, progress=False, multi_level_index=False)
    if d.empty:
        sys.exit(f"Yahoo no devolvió {t}")
    return d["Close"]


def main():
    previo = RAIZ / "datos" / "mercados.parquet"
    anterior = pd.read_parquet(previo) if previo.exists() else None
    cols = con_respaldo({nombre: fred(s) for s, nombre in FRED.items()}, anterior)
    cols |= {nombre: yahoo(t) for t, nombre in YAHOO.items()}
    d = pd.DataFrame(cols).sort_index()
    d.index.name = "fecha"
    d = d.loc["2016-01-01":]
    (RAIZ / "datos").mkdir(exist_ok=True)
    d.to_parquet(RAIZ / "datos" / "mercados.parquet")
    print("mercados:", d.shape, d.index.min().date(), "a", d.index.max().date())


if __name__ == "__main__":
    main()
