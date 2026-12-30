# Investigación: qué funciona en otros sitios y qué se puede probar aquí

Tres rondas, el 30-12-2026: dos en S-18 y otra en [T-08](#tercera-ronda-redes-con-muchas-estrellas). Se buscó lo que aún no se había probado en este proyecto. La columna «Leído» dice cuánto se
leyó de cada fuente: de varias, solo el resumen o las primeras páginas. Las cifras son las que dan sus autores y no se han
comprobado. Las de la revisión anterior están en el [README](../README.md#fase-6-seguir-mejorando) y en [tareas.md](tareas.md).

## En siete líneas

1. **Lo que más ayuda es copiar lo que sabe la casa sobre cada jugador**, no una red más complicada. Aquí pasó lo mismo: la mayor
   mejora reciente es el nivel sacado de cuotas pasadas (R-07). Calcularlo mejor ya no añadió nada (S-22).
2. **Casi nadie demuestra que gana a las casas.** Un trabajo que lo decía se repitió, y casi toda la ganancia venía de una sola cuota
   equivocada; otro ya no habla de ganancias en el resumen de su última versión.
3. **Que el modelo no esté de acuerdo con el precio no prueba nada**: un modelo mal ajustado tampoco lo está. Hay que medir si añade
   algo al precio, y a qué hora (S-26).
4. **Practicar antes con el historial** ayuda en varios campos, pero las mejoras son pequeñas y dependen de los datos (S-12).
5. **Nuestras pruebas tienen mucho ruido**: una mejora pequeña no se distingue del azar. Se probó a quitar la suerte
   con la cuota de cierre (S-20), pero esa medida se queda corta.
6. **Los ajustes de una red se eligen mirando lo que se usa:** la media de las copias, ya calibrada. Mirando otra cosa se elige mal (S-31). Aquí
   pasó con S-21.
7. **Ganar al precio de cierre suele ser ganar dinero, pero menos de lo que parece.** En fútbol se esperaba un 4,3 % y se ganó un 3,5 %. Falta
   comprobarlo en el tenis (S-28).

## Fuentes

### Tenis y niveles de jugadores

| Fuente | Qué demuestra | Leído | ¿Se puede probar aquí? |
|---|---|---|---|
| [Penn, Michael y Bhatt, 2025](https://arxiv.org/abs/2508.15956) | Un nivel por jugador y superficie, sacado solo de cuotas pasadas y con más peso a lo reciente, acierta 1.237 de 1.684 partidos de torneos grandes; las casas, 1.249 | Casi entero | Sí: S-22 |
| [Yushkov, 2026](https://arxiv.org/abs/2612.08019) | Pronósticos guardados antes de jugarse, en 5.498 mercados de tenis de Polymarket: el precio está bien ajustado y ningún plan de compra gana de forma demostrada, aunque no descarta un 5 %. Su modelo adivina parte del movimiento un día antes, sobre todo cuando casi no hay negocio | Resumen y primeras páginas | Sí: S-26 |
| [Clegg y Cartlidge, 2024](https://arxiv.org/abs/2306.01740) | Repite un estudio que decía ganar en la WTA: casi todo venía de una sola cuota equivocada, y después de 2020 no queda ganancia | Resumen y primeras páginas | Ya hecho en S-01 |
| [Clegg y Cartlidge, 2025, versión de noviembre de 2026](https://arxiv.org/abs/2510.20454) | Su red de grafos acierta el 65,7 %. La primera versión decía ganar un 3,26 %; el resumen de la última ya no lo dice, y según Yushkov la revisión reconoce que las cuotas de Pinnacle ya contienen lo que sabe el modelo | La primera, casi entera; la última, el resumen | Ya probado en K-12 |
| [Sánchez Catalina y Cantwell, 2025](https://arxiv.org/abs/2512.15269) | Aprende la fórmula que pasa de nivel a probabilidad en vez de darla por hecha. Dice ganar a Pinnacle en 2023–2024, pero solo lo enseña en un gráfico | Casi entero | Ya lo hace la red |
| [Niveles que cambian poco a poco, 2019](https://arxiv.org/abs/1902.07378) | Un nivel con memoria y con las superficies relacionadas entre sí: log-loss de 0,631 en la ATP de 2018, frente a 0,639 del Elo | Casi entero | En parte, en S-22 |
| [Partidos de Grand Slam, 2025](https://arxiv.org/abs/2502.01613) | En Grand Slam ayudan los puntos, el ranking, el Elo y la distancia a los 30 años. Lo prueba solo en 2022 | Parte | En parte, en S-23 |
| [Niveles de equipos e individuos, 2026](https://arxiv.org/abs/2612.04891) | En dobles, repartir el nivel de la pareja entre los dos jugadores baja el error del 39,4 % al 36,8 % | Parte | No: hacen falta datos de dobles al día |
| [Schwaderer y otros, 2026](https://arxiv.org/abs/2607.23509) | Con la forma de la red de partidos llega a un log-loss de 0,655 en 2023–2025, peor que el nuestro. Su cifra más alta mezcla años al azar | Casi entero | No: peor que lo que hay |
| [Shorewala y Yang, 2025](https://arxiv.org/abs/2506.00348) | En la NBA, mover el nivel según lo que el margen se aparta de lo esperado sube el acierto del 62,8 % al 63,3 % | Casi entero | Poco: el Elo ya usa el margen (H-01) |
| [Holý y Černý, 2026](https://arxiv.org/abs/2604.09143) | Teoría: el Elo es un caso de una familia mayor de niveles. Solo simulaciones | Parte | No de forma directa |
| [Cutmore y Knottenbelt, 2013](https://www.doc.ic.ac.uk/~wjk/publications/cutmore-knottenbelt-mis-2013.pdf) | Un 3,9 % de los partidos de Grand Slam acabó en retirada entre 2000 y 2009, y cada casa la paga de una forma | Primeras páginas | Sí: S-21 |

### Precios y mercados

| Fuente | Qué demuestra | Leído | ¿Se puede probar aquí? |
|---|---|---|---|
| [De cuotas a probabilidades, 2026](https://arxiv.org/abs/2604.17194) | Con 90.014 partidos de fútbol, el mejor modo de quitar el margen cambia según la casa | Parte | Sí: S-25 |
| [Hubáček y Šír, 2020](https://arxiv.org/abs/2010.12508) | Un modelo peor que la casa puede ganar si se equivoca en cosas distintas | Resumen | Ya probado en R-03 |
| [Bürgi, Deng y Whelan, 2026](https://www2.gwu.edu/~forcpgm/2026-001.pdf) | En Kalshi, quien pone la orden gana más que quien acepta el precio, y los contratos baratos salen mal | Resumen y primeras páginas | Ya en K-09; sigue en S-16 |
| [Kim y Sandholm, 2026](https://arxiv.org/abs/2605.14261) | En póker, quitar la parte de suerte ahorra un 43 % de las manos necesarias para decidir. Avisa: la corrección se fija antes de mirar los datos, o se puede hacer trampa sin querer | Resumen | Sí: S-20 |
| [Jeunen, 2026](https://arxiv.org/abs/2603.08370) | Teoría: una predicción hecha antes sirve para quitar ruido sin sesgo, si no depende de lo que se compara | Casi entero | Sí: S-20 |

### Redes neuronales

| Fuente | Qué demuestra | Leído | ¿Se puede probar aquí? |
|---|---|---|---|
| [HT-Transformer, 2025](https://arxiv.org/abs/2508.01474) | Practicar adivinando lo siguiente de cada historial mejora entre 2 y 5 puntos de AUC en tres de cinco bases de datos | Casi entero | Sí: S-12 |
| [Generar o comparar, 2024](https://arxiv.org/abs/2401.15935) | Con una GRU como la nuestra, practicar reconstruyendo el historial mejora en tres bases de datos y no en todas | Parte | Sí: S-12 |
| [Practicar con jugadas de fútbol, 2026](https://arxiv.org/abs/2606.09327) | Practica tapando el 15 % de los datos de cada jugada. Luego mejora en unas medidas y empeora en otras | Casi entero | Sí: S-12 |
| [Ejercicios previos para historiales, 2024](https://arxiv.org/abs/2402.10392) | Distinguir historiales reales de otros revueltos ayuda, a veces muy poco | Parte | Sí: S-12 |
| [Números con codificación, 2022](https://arxiv.org/abs/2203.05556) | Pasar cada número a varias señales antes de la red la lleva del puesto medio 8,5 al 3,0 en 11 bases de datos | Casi entero | Sí: S-24 |
| [RealMLP, 2024](https://arxiv.org/abs/2407.04491) | Los trucos que más pesan: codificar los números, recortar los raros, y cómo sube y baja el ritmo de aprendizaje | Parte | Sí: S-24 |
| [TabR, 2023](https://arxiv.org/abs/2307.14338) | Mirar los casos más parecidos de otras veces ayuda, pero cuesta mucho y no siempre | Parte | De momento no: TabICL, que hace algo parecido, no mejoró en R-03 |
| [Cai y Ye, 2025](https://arxiv.org/abs/2502.20260) | Con datos que cambian con los años, entrenar hasta lo más reciente mejora un 2 %, y añadir la fecha, un 0,5 % | Casi entero | En S-08 |

### Segunda ronda: precios

| Fuente | Qué demuestra | Leído | ¿Se puede probar aquí? |
|---|---|---|---|
| [Pinho, 2025](https://networked.substack.com/p/a-view-from-the-pinnacle) (un blog) | En fútbol, apostar donde una casa paga más de lo justo según el cierre de Pinnacle: 23.418 apuestas, se esperaba un 4,3 % y se ganó un 3,5 %. Desde 2023, 6.806 apuestas, un 4,2 % y un 1,9 % | Entero | Sí: S-28 |
| [Data Golf, 2020](https://datagolf.com/analyzing-betting-odds) (un blog) | En golf, con unos 106.000 emparejamientos, el cierre de Pinnacle es el que mejor predice. Donde otra casa paga más de un 2 % de más, se esperaba un 4,5 % y se ganó un 3,7 % | Entero | Sí: S-28 |
| [Cuánto tardan las casas, OddsPapi](https://oddspapi.io/blog/soft-book-lag-pinnacle/) (de quien vende los datos) | En la Premier, bet365 tarda 67 minutos de mediana en seguir un cambio de Pinnacle; 1xBet, 6 | Resumen de un buscador | Sí: S-13 |
| [Brown y Minor, 2011](https://www.nber.org/system/files/working_papers/w17639/w17639.pdf) | En el tenis, el rival que espera en la ronda siguiente cambia cuánto se esfuerza el favorito, y las cuotas ya lo tienen en cuenta | Resumen de un buscador | No: ya está en el precio |

### Segunda ronda: redes

| Fuente | Qué demuestra | Leído | ¿Se puede probar aquí? |
|---|---|---|---|
| [Elegir demasiado pronto, 2024](https://arxiv.org/abs/2404.07815) | Con datos con mucho azar, el número de vueltas que parece mejor en una red suelta no lo es en la media de varias ya calibrada: suele convenir entrenar más | Casi entero | Sí: S-31 |
| [Ajustar el equipo entero, 2025](https://arxiv.org/abs/2511.04160) | Elegir cuándo parar mirando la media de las copias iguala o mejora a elegirlo copia a copia. Con otros ajustes gana poco | Parte | Sí: S-31 |
| [Media móvil de los pesos, 2024](https://arxiv.org/abs/2411.18704) | Con respuestas equivocadas a propósito, la media móvil acierta un 65 % y la red normal un 56 %, y queda mejor calibrada. Es con fotos | Casi entero | S-09. Aquí, una versión solo del repaso final no ayudó (M-15) |
| [Vectores de quién gana a quién, 2024](https://arxiv.org/abs/2409.19325) | Describe a cada jugador con varios números, para casos en que A gana a B, B a C y C a A. Sin datos de tenis en el resumen | Resumen | Parecido a lo ya probado en M-12 y K-12 |
| [Calidad del saque, 2026](https://arxiv.org/abs/2602.08083) | Mide el saque punto a punto en Wimbledon y el US Open. No dice que mejore quién gana | Resumen | No |
| [Partido en marcha, 2026](https://arxiv.org/abs/2609.07617) | Con 8.222 partidos de Grand Slam, acierta el 76 % cuando se ha jugado un cuarto del partido | Resumen | No: predice durante el partido |
| [Por qué se hinchan los resultados, 2026](https://arxiv.org/abs/2611.27978) | En bolsa, tres trampas frecuentes; una es repetir muchas veces y contar solo la mejor | Resumen | Ya se evita: todas las copias cuentan |

### Tercera ronda: redes con muchas estrellas

Tarea T-08. Se leyó el código o los documentos de cada repositorio, no solo la portada. Las estrellas son del 30-12-2026.

| Repositorio | Estrellas | Qué hace y qué se saca | Aquí |
|---|---:|---|---|
| [KataGo](https://github.com/lightvector/KataGo) | 5.405 | Uno de los mejores programas de Go. Además de quién gana, aprende por cuánto y de quién es cada zona. Sin eso tarda 1,65 veces más en llegar al mismo nivel | T-09 |
| [Entrenador de Stockfish](https://github.com/official-stockfish/nnue-pytorch) | 523 | La red del mejor programa de ajedrez aprende de una mezcla del resultado y de una evaluación hecha antes | T-10 |
| [Muon](https://github.com/KellerJordan/Muon) | 2.989 | Otra forma de ajustar los pesos, solo para las matrices interiores | T-11 |
| [Comparación de ajustes para tablas](https://github.com/yandex-research/tabular-dl-optimizers) | | El código que dice a qué capas aplicar Muon y con qué ritmos | T-11 |
| [DeepCTR](https://github.com/shenweichen/DeepCTR) | 8.049 | Recomendadores. Al leer el historial se fijan en lo que se parece a lo que toca ahora | T-12 |
| [pyKT](https://github.com/pykt-team/pykt-toolkit) | 469 | Predice si un alumno acertará la siguiente pregunta según las anteriores: el mismo problema que el nuestro, con preguntas en vez de rivales. Avisa de fugas al evaluar | T-12 |
| [Recomendadores de Meta (HSTU)](https://github.com/meta-recsys/generative-recommenders) | 2.047 | Al leer el historial, un ajuste aprendido para cada tramo de tiempo | T-14 |
| [Guía de Google para ajustar redes](https://github.com/google-research/tuning_playbook) | 30.541 | Cada cambio se compara volviendo a ajustar lo que depende de él; cuidado con quedarse con mejoras que son azar | La regla de las 4 de 5 semillas |

| Fuente | Qué demuestra | Leído | Aquí |
|---|---|---|---|
| [KataGo, 2019](https://arxiv.org/abs/1902.10565) | El resultado es un dato con ruido y de sí o no, pero sale de otros más finos; aprenderlos también ayuda. Quitarlos baja el nivel de 1.329 a 1.139 Elo | Secciones 1 a 4 y las pruebas | T-09 |
| [Autodestilación con respuestas equivocadas, 2023](https://arxiv.org/abs/2301.13304) | Cuanto más azar hay en las respuestas, más ayuda aprender de las predicciones de otra copia: de −0,04 puntos sin ruido a +6 con un 30 % de respuestas malas. Es con fotos | Pruebas y conclusiones | T-10 |
| [Destilar en tablas, 2026](https://arxiv.org/abs/2605.18654) | Las predicciones deben salir de una red que no haya visto ese caso. Con datos limpios, aprender de ellas no ayuda o empeora | Casi la mitad | T-10 |
| [Destilación práctica, 2023](https://arxiv.org/abs/2302.12360) | Mezcla de 0,7 para la predicción y 0,3 para el resultado; sin nada del resultado empeora con las repeticiones | Más de la mitad | T-10 |
| [Comparar ajustes en tablas, 2026](https://arxiv.org/abs/2604.15297) | De 15 formas, Muon es la única que mejora siempre: gana en 12 de 17 bases de datos y pierde en 2. La media de pesos también ayuda (ya está, de S-27) | Texto principal | T-11 |
| [DIEN, de Alibaba, 2018](https://arxiv.org/abs/1809.03672) | Añadir a la GRU una mirada que depende de lo que toca ahora sube el AUC de 0,744 a 0,764 | Modelo y pruebas | T-12 |
| [AKT, 2020](https://arxiv.org/abs/2007.12324) | Describir la dificultad de cada pregunta sube el AUC entre 0,001 y 0,057. Que lo antiguo pese menos, entre 0,02 y 0,06 | Modelo; las pruebas, resumidas | T-12 y T-14 |
| [simpleKT, 2023](https://arxiv.org/abs/2302.06881) | Una red sencilla con la dificultad de cada pregunta casi iguala a las complicadas | Modelo | T-12 |
| [Cambiar el historial al entrenar, 2024](https://arxiv.org/abs/2403.11136) | De ocho formas, la mejor es usar cada partido como ejemplo (ya se hace). Después, recortar o quitar parte; tapar y sustituir empeoran | Más de la mitad | T-13 |
| [Ruido al predecir, 2025](https://arxiv.org/abs/2504.04843) | Quitar partidos al azar también al predecir, y hacer la media. Lo prueba para ordenar productos, no para dar probabilidades | Método | No por ahora |
| [HSTU, 2024](https://arxiv.org/abs/2402.17152) | El ajuste por tiempo baja el error de 0,498 a 0,494 en una de sus tareas | Modelo; las pruebas, resumidas | T-14 |
| [Reto RecSys 2025, segundo puesto](https://arxiv.org/abs/2508.07748) | Una GRU que reconstruye el historial, como nuestro ejercicio previo | Entero | Ya en S-12 |
| [Ajustar los datos según la fecha, 2025](https://arxiv.org/abs/2512.03678) | Con datos que cambian con los años, mejora un 2 % de media | Más de la mitad | De momento no: S-08 mostró que aquí lo antiguo sigue valiendo |
| [Comparación de redes de tenis, 2026](https://doi.org/10.3390/analytics5030022) | 17 redes se quedan entre el 66,15 y el 66,22 % de acierto; el mejor modelo clásico, 66,30 % | Resumen | Una red más grande no es el camino |

### Proyectos de GitHub

| Proyecto | Qué hace | ¿Sirve aquí? |
|---|---|---|
| [ANN de Kutay Koray](https://github.com/KutayKoray/ATP-Tennis-Prediction-Using-ANN) | Red de dos capas con 37 datos: 67,4 % de acierto en 2024. No da log-loss ni compara con cuotas | Nada nuevo |
| [DeepTennis](https://github.com/sven-lerner/DeepTennis) | Red que lee punto a punto, con el partido en marcha | No predice antes del partido |
| [atpPredictor](https://github.com/nathanij/atpPredictor) | Dice que sería rentable, sin ninguna cifra | No se puede comprobar |

No se pudieron leer: el estudio de Tennis Abstract sobre el Elo tras un parón, uno sobre lesiones en el tenis y un trabajo de la
Universidad de Valladolid. En la segunda ronda, uno sobre señales débiles y dos sobre las cuotas del tenis. Sus páginas no dejan pasar a programas.

## Ideas sin tarea

- **Viajes y cambio de hora.** El único estudio de tenis encontrado, con [52 jugadoras](https://pmc.ncbi.nlm.nih.gov/articles/PMC12640278),
  no ve relación con el resultado. Se deja para el final.
- **Visitas a Wikipedia.** El estudio que decía ganar con ellas es el que se corrigió.
- **Dobles.** Podrían decir algo de quien vuelve de una lesión, pero no hay una fuente gratis al día.

## Tareas que salen de aquí

De S-20 a S-27 en la primera ronda y de S-28 a S-32 en la segunda, en el [README](../README.md#fase-6-seguir-mejorando).
De T-09 a T-15 en la tercera, en la [fase 7](../README.md#fase-7-datos-nuevos-para-la-red).
