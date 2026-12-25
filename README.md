# ¿Las noticias ayudan a pronosticar el dólar en Colombia?

Este repositorio pronostica la TRM (la tasa de cambio oficial del peso colombiano frente al dólar) a 1, 5 y 20 días hábiles, y responde una pregunta concreta: **¿las noticias le agregan algo a un pronóstico hecho con variables de mercado?**

El punto de partida es incómodo y conocido: desde Meese y Rogoff (1983), casi ningún modelo le gana de forma consistente al paseo aleatorio, es decir, a pronosticar que mañana la tasa será igual a la de hoy. Todo aquí se mide contra ese rival.

## Resultado

Las noticias no mueven el dólar de una forma que se pueda anticipar. Con eventos codificados por GDELT y más de 230.000 titulares sobre Colombia (temas y tono extraídos del texto de los enlaces, en español e inglés):

- **Dirección:** a un día solo un modelo con la propia historia de la TRM le gana al paseo aleatorio, por el efecto Working (la TRM es un promedio del día: sus cambios tienen memoria y los del cierre no). A 5 y 20 días nadie le gana. Ni los eventos ni los titulares le agregan algo al mercado.
- **Volatilidad:** el HAR explica parte del tamaño del movimiento de mañana; agregar noticias empeora el pronóstico fuera de muestra.
- **Movimientos grandes:** las noticias no mejoran el AUC de un modelo de mercado.
- **Adelanto y rezago:** con las sorpresas de cada variable (residuo de un AR(5)), las correlaciones cruzadas fuera de la banda son menos que las que daría el azar, y ninguna prueba de Granger sobrevive a la corrección de Holm.
- **Días extremos y gobiernos:** comparando dentro de cada año, ninguna variable de noticias cambia en la víspera de los días extremos; la relación tampoco aparece en ningún gobierno.

Artículo: [ES](https://nicolasforero.pages.dev/escritos/dolar-noticias/) · [EN](https://nicolasforero.pages.dev/en/writing/dollar-news/). Las cifras actualizadas están en `resultados/evaluacion.json`.

## Datos

| Fuente | Qué | Desde |
|---|---|---|
| [datos.gov.co](https://www.datos.gov.co/Econom-a-y-Finanzas/Tasa-de-Cambio-Representativa-del-Mercado-TRM/32sa-8pi3) (Superintendencia Financiera) | TRM diaria | 1991 |
| [FRED](https://fred.stlouisfed.org/) | Brent, dólar amplio, Tesoro a 2 y 10 años, VIX, tasa de la Fed, inflación esperada, peso mexicano, real brasileño | 2016 |
| Yahoo Finance | Peso chileno, sol peruano, bonos emergentes (EMB) | 2016 |
| [GDELT 1.0, archivos diarios de eventos](http://data.gdeltproject.org/events/index.html) | Hechos que reportan las noticias del mundo, codificados por GDELT: actores, lugar, tipo de hecho (CAMEO), tono de la cobertura y menciones | 2017 |
| Enlaces de esos eventos (columna SOURCEURL) | Titulares sobre Colombia: el texto del enlace, con temas y tono por diccionarios propios en español e inglés (`ingesta/titulares.py`) | 2017 |

La TRM que rige un día se calcula con las operaciones del día hábil anterior; aquí cada valor se fecha el día de las operaciones, para que el modelo nunca use información que no se conocía.

**Si una fuente falla.** La TRM y las series de FRED se piden con reintentos y espera creciente (FRED a veces responde 403 a las corridas de GitHub Actions y un reintento puede pasar). Si aun así no responden, la corrida no se pierde: conserva la TRM publicada en `datos_publicos/trm.csv` o la serie de FRED de la corrida anterior (caché del flujo), y el registro avisa hasta qué fecha llega ese dato. Sin copia anterior, la corrida se detiene. En la TRM, un error de la consulta (un 4xx distinto de 429) o una respuesta que no es una lista de filas también la detienen: no se toman como datos.

Temas: Colombia (como actor o lugar), el gobierno colombiano, Venezuela, Estados Unidos y el mundo entero. Para cada tema y día: tono de la cobertura y escala de Goldstein (cooperación frente a conflicto) ponderados por menciones, participación del tema en todas las menciones del día, y participación de hechos de conflicto, protesta y violencia. Se usan promedios de 7 días y la desviación del tono frente a los 90 días previos.

Primero se intentó con la API de búsqueda de GDELT (tono por tema en texto libre), pero dejó de responder: devuelve "limite sus consultas" incluso a la consulta más pequeña, desde cualquier conexión. Los archivos diarios de eventos siguen publicándose y cubren todo el periodo.

## Método

- **Origen móvil:** desde 2020, el modelo se reentrena cada 20 días hábiles solo con resultados ya conocidos en la fecha del pronóstico.
- **Modelos:** paseo aleatorio, media histórica, regresión ridge y gradient boosting; cada uno con tres conjuntos de variables: solo la TRM, más mercado y más noticias.
- **Pruebas:** Diebold-Mariano con corrección de Harvey, Leybourne y Newbold frente al paseo aleatorio y de "con noticias" frente a "sin noticias"; Pesaran-Timmermann para la dirección; intervalos conformales del 90 % y su cobertura real; errores por año.
- **Choques de noticias:** proyecciones locales (Jordà, 2005) del cambio de la TRM en los 20 días siguientes a un tono una desviación estándar más negativo que lo normal, con errores de Newey-West.
- **Validación del código:** pruebas con datos sintéticos donde la respuesta se conoce. Con una señal de noticias plantada, el modelo la encuentra; con ruido puro, ningún modelo le gana al paseo aleatorio; los intervalos del 90 % cubren cerca del 90 %.

GitHub Actions baja los datos y corre todo cada día hábil (`.github/workflows/datos.yml`). Los resultados quedan en `resultados/evaluacion.json`.

## Qué mueve el dólar: guía de eventos (`nlp/guia_eventos.py`)

Corpus: los titulares de La República con hora de publicación, tomados de los mapas del sitio que el medio publica para los buscadores (`ingesta/prensa.py`, flujo «Prensa»). Los textos quedan en la caché de GitHub Actions; el repositorio publica solo resultados.

1. **Tipos de evento fijados de antemano** (17): calificación, ministro de Hacienda, regla fiscal, reformas tributarias, Banco de la República, Fed, exploración petrolera, Ecopetrol, constituyente o emergencia, gabinete, paros, elecciones y castigos de EE. UU.
2. **Detección por significado.** Filtro de tema y de acción con exclusiones (pronósticos, opiniones, otros países) y similitud de coseno con frases semilla en `sentence-transformers/paraphrase-multilingual-mpnet-base-v2` (umbral 0,66). Un evento es el primer titular de una racha de 10 días hábiles.
3. **Validación manual** (`nlp/validacion_manual.json`): 138 de 165 titulares revisados eran el evento correcto (84 %).
4. **Fechas confiables.** El mapa del sitio trae la última modificación: se descartan los días de actualización masiva y los artículos cuya fecha se aleja de la de sus vecinos en número; los titulares anteriores a los datos de mercado no se asignan a ningún día.
5. **Reacción.** Cambio de la TRM entre el día hábil anterior y el siguiente, menos lo que explican los mercados globales en la misma ventana; placebo de 5.000 grupos de días al azar de los mismos años; Benjamini-Hochberg entre tipos; ventanas antes y después.

<!-- eventos:inicio -->
Titulares con día de mercado asignado: 265.775; candidatos por tema y acción: 1.052; clasificados en un tipo: 309.

| Tipo | Eventos | Cambio (pb) | Tamaño vs. normal | p / q dirección | p / q tamaño |
|---|---|---|---|---|---|
| Resultado de elección presidencial | 3 | -76 | 4,3 | 0,301 / 0,731 | 0,000 / 0,007 |
| Aranceles, sanciones o descertificación de EE. UU. a Colombia | 16 | -34 | 1,4 | 0,181 / 0,513 | 0,031 / 0,169 |
| Crisis de gabinete | 11 | +85 | 1,6 | 0,008 / 0,129 | 0,034 / 0,169 |
| Sale el ministro de Hacienda | 8 | +62 | 1,8 | 0,111 / 0,379 | 0,040 / 0,169 |
| Rebajan la calificación de Colombia | 17 | +8 | 1,2 | 0,678 / 0,918 | 0,077 / 0,236 |
| Paro nacional o protestas masivas | 8 | +23 | 1,4 | 0,513 / 0,918 | 0,083 / 0,236 |
| El Banco de la República baja tasas | 20 | -12 | 1,0 | 0,513 / 0,918 | 0,186 / 0,374 |
| Radican una reforma tributaria | 21 | +36 | 1,1 | 0,087 / 0,371 | 0,205 / 0,374 |
| Cambio en la cúpula de Ecopetrol | 3 | +15 | 1,5 | 0,823 / 0,918 | 0,208 / 0,374 |
| Se suspende o flexibiliza la regla fiscal | 4 | +89 | 1,2 | 0,040 / 0,226 | 0,220 / 0,374 |
| El Banco de la República sube tasas | 25 | +5 | 1,3 | 0,834 / 0,918 | 0,257 / 0,398 |
| La Fed baja tasas | 6 | -74 | 1,0 | 0,033 / 0,226 | 0,355 / 0,489 |
| Se frena la exploración petrolera o el fracking | 10 | -12 | 1,1 | 0,719 / 0,918 | 0,374 / 0,489 |
| Mejoran la calificación o la perspectiva | 2 | -2 | 0,6 | 0,958 / 0,958 | 0,538 / 0,587 |
| Se hunde o retiran una reforma tributaria | 7 | +6 | 0,9 | 0,864 / 0,918 | 0,544 / 0,587 |
| La Fed sube tasas | 10 | +14 | 0,9 | 0,653 / 0,918 | 0,552 / 0,587 |
| Constituyente, expropiación o emergencia económica | 26 | -7 | 1,0 | 0,735 / 0,918 | 0,604 / 0,604 |

Solo «Resultado de elección presidencial» pasa la corrección completa (q < 0,1).
<!-- eventos:fin -->

Resultados en `resultados/eventos.json`, que el flujo «Guía de eventos» recalcula cada semana con los titulares nuevos; la tabla de arriba la escribe `nlp/tabla_readme.py` desde ese archivo en la misma corrida; el placebo tiene semilla fija, pero sortea entre días que siguen sumándose, así que los valores p pueden moverse en el segundo o tercer decimal de una semana a otra.

Antes de los eventos se probó palabra por palabra (`nlp/palabras.py`, `nlp/prensa_nlp.py`, resultados en `resultados/prensa_nlp.json`; corrida con titulares hasta el 4 de diciembre de 2026). De 1.883 palabras y pares de palabras, ninguna se asocia con movimientos más grandes del dólar: 0 pasan la corrección por pruebas múltiples, frente a 1,5 en promedio con fechas barajadas al azar. En la dirección pasa una sola («ministro», q = 0,051), y con fechas barajadas también llega a pasar una por azar: no alcanza para hablar de una señal. Los discursos del presidente no se incluyeron: los sitios de la Presidencia no responden desde los servidores de GitHub Actions.

## Lo que este proyecto no hace

- **No es una recomendación de inversión ni de cobertura cambiaria.** Mide qué tan bien se habría pronosticado en el pasado.
- **No promete ganarle al paseo aleatorio.** Si las noticias no ayudan, el resultado lo dice.
- **Lee una sola fuente de prensa colombiana, y solo sus titulares.** La guía de eventos y el análisis palabra por palabra usan los titulares de La República; otros medios podrían cubrir otros hechos o fecharlos distinto. En los titulares que vienen de GDELT, el 98 % de los que tienen texto son enlaces en inglés: es la mirada de la prensa internacional, y ahí los temas y el tono salen de diccionarios propios (listas de palabras), no de un modelo de lenguaje.
- **No lee los artículos completos.** Usa la codificación que GDELT hace de las noticias (tipo de hecho, tono, menciones); los errores de esa codificación pasan al modelo.
- **No publica precios de mercado ni textos de prensa.** Solo la TRM (dato abierto oficial), las series de noticias de GDELT y el conteo diario de titulares por medio (`datos_publicos/prensa_resumen.csv`) quedan en el repositorio; los titulares de La República viven en la caché de GitHub Actions y el resto se descarga en cada corrida.
- **El cierre de Yahoo no es oficial.** Se usa solo para la comparación con la TRM; Yahoo lo fecha un día después de la sesión y el código corrige ese desfase.
- **No garantiza el dato del día.** Cuando datos.gov.co o FRED no responden, la corrida sigue con el último dato disponible de esa fuente (ver «Si una fuente falla»); el aviso queda en el registro de GitHub Actions.
- **No explica causas.** Un tono negativo que antecede a una devaluación puede reflejar lo que ya estaba pasando.

## Reproducir

```
pip install -r requirements.txt
pytest
python ingesta/trm.py && python ingesta/mercados.py && python ingesta/noticias.py
python analisis/correr.py

# Prensa colombiana (titulares de La República; el modelo de lenguaje necesita torch y sentence-transformers)
python ingesta/prensa.py
python nlp/corpus.py && (cd nlp && python temas.py) && python nlp/palabras.py && python nlp/prensa_nlp.py
python nlp/guia_eventos.py
```

## Licencias

TRM: datos abiertos del Gobierno de Colombia. Eventos de noticias: The GDELT Project, uso libre con atribución. Titulares: La República; no se redistribuyen, solo se publican resultados agregados. FRED: Federal Reserve Bank of St. Louis. Código bajo licencia MIT.
