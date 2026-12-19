"""TRM diaria (Superintendencia Financiera) desde datos.gov.co, conjunto 32sa-8pi3.

La TRM vigente un día se calcula con las operaciones del día hábil anterior. Aquí cada fila se fecha
por el día de las operaciones (el día hábil anterior a la vigencia), que es cuando se conoce el precio:
así el modelo nunca usa información del futuro.
"""
import pathlib, sys, time

import pandas as pd
import requests

RAIZ = pathlib.Path(__file__).resolve().parents[1]
URL = "https://www.datos.gov.co/resource/32sa-8pi3.json"
SALIDA = RAIZ / "datos_publicos" / "trm.csv"
INTENTOS = 6


class SinRespuesta(Exception):
    """datos.gov.co no respondió tras todos los intentos (caída del portal, no un error de la consulta)."""


def pagina(salto: int) -> list:
    """Una página de la API de datos.gov.co. Reintenta con espera creciente los errores de red, los 429 y los 5xx
    (el 19-dic-2026 un 503 pasajero tumbó la corrida diaria); un 4xx distinto es un error de la consulta y se
    detiene de una vez, igual que una respuesta que no sea una lista de filas."""
    params = {"$limit": 50000, "$offset": salto, "$order": "vigenciadesde"}
    for intento in range(INTENTOS):
        try:
            r = requests.get(URL, params=params, timeout=120)
        except requests.RequestException as e:
            motivo = type(e).__name__
        else:
            if r.ok:
                lote = r.json()
                if not isinstance(lote, list):
                    sys.exit(f"datos.gov.co devolvió algo que no es una lista de filas (salto {salto})")
                return lote
            if r.status_code != 429 and r.status_code < 500:
                sys.exit(f"datos.gov.co rechazó la consulta de la TRM: HTTP {r.status_code}")
            motivo = f"HTTP {r.status_code}"
        print(f"TRM: intento {intento + 1} de {INTENTOS} falló ({motivo})")
        if intento < INTENTOS - 1:
            time.sleep(min(2 ** intento * 5, 120))
    raise SinRespuesta(f"datos.gov.co no respondió para la TRM tras {INTENTOS} intentos")


def descargar() -> pd.DataFrame:
    filas, salto = [], 0
    while True:
        lote = pagina(salto)
        if not lote:
            break
        filas += lote
        salto += len(lote)
        time.sleep(1)
    return pd.DataFrame(filas)


def preparar(crudo: pd.DataFrame) -> pd.DataFrame:
    d = pd.DataFrame({"vigencia": pd.to_datetime(crudo["vigenciadesde"]).dt.normalize(), "trm": pd.to_numeric(crudo["valor"])})
    d = d.drop_duplicates("vigencia").sort_values("vigencia")
    # Cada fila es una publicación: la que rige sábado, domingo y lunes empieza el sábado y se calculó con
    # las operaciones del viernes. Se fecha en el día hábil anterior al inicio de su vigencia.
    d["fecha"] = d["vigencia"] - pd.offsets.BDay(1)
    d = d.drop_duplicates("fecha", keep="last")
    return d[["fecha", "vigencia", "trm"]].reset_index(drop=True)


def main(salida=SALIDA, descargar=descargar):
    """Si datos.gov.co está caído, conserva la TRM publicada (datos_publicos/trm.csv) con un aviso que dice hasta
    qué fecha llega, para que el resto de la corrida (mercados, noticias, modelo) no se pierda por la caída; el
    19-dic-2026 el portal respondió 503 a todos los intentos durante horas. Sin TRM publicada se detiene."""
    try:
        d = preparar(descargar())
    except SinRespuesta as e:
        if not salida.exists():
            sys.exit(f"{e} y no hay TRM publicada")
        anterior = pd.read_csv(salida, parse_dates=["fecha"])
        print(f"::warning::{e}: se conserva la TRM publicada (hasta {anterior['fecha'].max().date()})")
        return
    salida.parent.mkdir(exist_ok=True)
    d.to_csv(salida, index=False)
    print("TRM:", len(d), "días,", d["fecha"].min().date(), "a", d["fecha"].max().date())


if __name__ == "__main__":
    main()
