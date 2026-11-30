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

Temas: Colombia (como actor o lugar), el gobierno colombiano, Venezuela, Estados Unidos y el mundo entero. Para cada tema y día: tono de la cobertura y escala de Goldstein (cooperación frente a conflicto) ponderados por menciones, participación del tema en todas las menciones del día, y participación de hechos de conflicto, protesta y violencia. Se usan promedios de 7 días y la desviación del tono frente a los 90 días previos.

Primero se intentó con la API de búsqueda de GDELT (tono por tema en texto libre), pero dejó de responder: devuelve "limite sus consultas" incluso a la consulta más pequeña, desde cualquier conexión. Los archivos diarios de eventos siguen publicándose y cubren todo el periodo.

## Método

- **Origen móvil:** desde 2020, el modelo se reentrena cada 20 días hábiles solo con resultados ya conocidos en la fecha del pronóstico.
- **Modelos:** paseo aleatorio, media histórica, regresión ridge y gradient boosting; cada uno con tres conjuntos de variables: solo la TRM, más mercado y más noticias.
- **Pruebas:** Diebold-Mariano con corrección de Harvey, Leybourne y Newbold frente al paseo aleatorio y de "con noticias" frente a "sin noticias"; Pesaran-Timmermann para la dirección; intervalos conformales del 90 % y su cobertura real; errores por año.
- **Choques de noticias:** proyecciones locales (Jordà, 2005) del cambio de la TRM en los 20 días siguientes a un tono una desviación estándar más negativo que lo normal, con errores de Newey-West.
- **Validación del código:** pruebas con datos sintéticos donde la respuesta se conoce. Con una señal de noticias plantada, el modelo la encuentra; con ruido puro, ningún modelo le gana al paseo aleatorio; los intervalos del 90 % cubren cerca del 90 %.

GitHub Actions baja los datos y corre todo cada día hábil (`.github/workflows/datos.yml`). Los resultados quedan en `resultados/evaluacion.json`.

## Lenguaje: qué palabras mueven el dólar (`nlp/`)

- **Corpus.** 348,287 titulares de La República (2012-2026), tomados de los mapas del sitio que el medio publica para los buscadores (`ingesta/prensa.py`, flujo «Prensa»), con hora de publicación. También los 217.000 titulares internacionales de GDELT. Los textos quedan en la caché de GitHub Actions; el repositorio publica solo resultados agregados.
- **Reloj del mercado.** La TRM promedia lo negociado entre las 8:00 a. m. y la 1:00 p. m. Cada titular se asigna al primer día cuya negociación aún no empezaba; los titulares que reportan el propio mercado se separan (su cierre anticipa mecánicamente el promedio del día siguiente).
- **Diccionario del dólar.** Log-odds con prior de Dirichlet (Monroe, Colaresi y Quinn, 2008): palabras de los titulares de mercado en días de alza frente a días de baja.
- **Palabra por palabra.** Una regresión por término (1.901 en La República) con controles de mercados globales, errores de Newey-West, Benjamini-Hochberg y un placebo de fechas barajadas dentro de cada año.
- **Palabras vigiladas** fijadas de antemano (Petro, reforma tributaria, fracking, calificación…), reportadas siempre.
- **Temas por significado.** sentence-transformers (`paraphrase-multilingual-MiniLM-L12-v2`) y k-medias en 30 temas, con centros fijos en `nlp/centroides_prensa.npy`.
- **Pronóstico.** Ridge con mercados del día contra ridge con mercados y palabras, origen móvil desde 2020, Diebold-Mariano.

Resultado: ninguna palabra pasa la corrección por pruebas múltiples para el tamaño del movimiento (el placebo deja pasar 1.0 en promedio), y una para la dirección (placebo: 0.3). Agregar palabras al pronóstico sube el error 15.5 %. La única señal es el tema de elecciones y política, asociado a movimientos algo más grandes. Resultados en `resultados/prensa_nlp.json` y `resultados/nlp.json`.

Los discursos del presidente no se incluyeron: los sitios de la Presidencia no responden desde los servidores de GitHub Actions.

## Lo que este proyecto no hace

- **No es una recomendación de inversión ni de cobertura cambiaria.** Mide qué tan bien se habría pronosticado en el pasado.
- **No promete ganarle al paseo aleatorio.** Si las noticias no ayudan, el resultado lo dice.
- **No lee la prensa colombiana.** El 98 % de los titulares con texto vienen de enlaces en inglés: es la mirada de la prensa internacional. Los diccionarios de temas y tono son listas de palabras, no un modelo de lenguaje.
- **No lee los artículos completos.** Usa la codificación que GDELT hace de las noticias (tipo de hecho, tono, menciones); los errores de esa codificación pasan al modelo.
- **No publica precios de mercado.** Solo la TRM (dato abierto oficial) y las series de noticias de GDELT quedan en el repositorio; el resto se descarga en cada corrida.
- **El cierre de Yahoo no es oficial.** Se usa solo para la comparación con la TRM; Yahoo lo fecha un día después de la sesión y el código corrige ese desfase.
- **No explica causas.** Un tono negativo que antecede a una devaluación puede reflejar lo que ya estaba pasando.

## Reproducir

```
pip install -r requirements.txt
pytest
python ingesta/trm.py && python ingesta/mercados.py && python ingesta/noticias.py
python analisis/correr.py
```

## Licencias

TRM: datos abiertos del Gobierno de Colombia. Eventos de noticias: The GDELT Project, uso libre con atribución. FRED: Federal Reserve Bank of St. Louis. Código bajo licencia MIT.
