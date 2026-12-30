# Tareas de las fases 0 a 5

[Volver al README](../README.md)

Ya están hechas. El detalle de cada una está en el [registro](registro.md), y las que faltan, en el [README](../README.md#fase-6-seguir-mejorando).

## Fase 0: base fiable (1,5 h)

| ID | Tarea | Criterio de aceptación | Horas | Estado |
|---|---|---|---:|---|
| D-01 | Pasar a TennisMyLife. Copia local ya descargada en `data/raw/tennismylife/` (171 archivos, 99 MB). Usa otros identificadores de jugador y no trae las previas de Challenger | ≥ 99 % de jugadores emparejados, ≥ 99 % de ganadores iguales en 2024 – junio 2026 y sin empeorar el log-loss | 0,5 | **parcial** (real: 0,3 h). Cumple los dos primeros criterios, no el tercero: queda como opción `--live`. Kalshi ya aporta quién ganó esas previas (K-01) y la pérdida baja de 0,0031 a 0,0014. Entrenar la red sin marcadores no quita el resto (M-03b) |
| D-02 | `evaluate.py`: evaluación año a año (2015–2023) y comparación por pares con IC 95 % | Reproduce las cifras de este README y no abre la reserva sin una opción explícita | 0,25 | **aceptada** (real: 0,1 h) |
| D-03 | `market_analysis.py`: reproducir el diagnóstico frente al mercado | Coincide con las cifras de este README | 0,25 | **aceptada** (real: 0,1 h) |
| D-04 | GitHub Actions (tests y estilo), versiones fijadas y licencia del código | Pasa desde una instalación limpia | 0,25 | **aceptada** (real: 0,1 h). La primera ejecución en GitHub será al subir los commits |
| D-05 | Ampliar el test de fuga de datos al Elo y al historial (la red ya lo tiene) | Falla si se introduce una fuga a propósito | 0,25 | **aceptada** (real: 0,2 h) |

## Fase 1: mejoras del modelo (6 h)

| ID | Tarea o hipótesis | Criterio de aceptación | Horas | Estado |
|---|---|---|---:|---|
| M-01 | El historial aprende de las rondas previas | Mejora con IC 95 % que excluya el 0 | | **aceptada** |
| M-02 | Red neuronal frente a logística, XGBoost y LightGBM | Ídem | | **aceptada** (secuencias) |
| M-03 | Ampliar la red: más historial, transformer, representación de cada rival. Entrenarla para tolerar partidos sin marcador ni estadísticas (previas de D-01) | Mejora a la red actual con IC 95 % que excluya el 0 | 1 | **aceptada** (real: 1,4 h): 96 partidos y red más grande. Descartado lo demás, incluido entrenar sin marcadores |
| M-04 | Fechas reales de cada partido, minutos jugados y descanso | Ídem | 0,5 | **descartada** (real: 0,25 h). La red ya acierta con los jugadores cansados |
| M-05 | Pista cubierta, altitud y velocidad de la pista | Ídem | 0,5 | **descartada** (real: 0,35 h), cerca del umbral |
| M-06 | Jugadores con poco historial o que vuelven de lesión | Ídem, medido también en ese grupo | 0,5 | **aceptada** (real: 1 h): los Futures entran en el historial. Ayuda mucho con poco historial; con los que vuelven, no cambia |
| M-07 | Modelo punto a punto para sets, juegos y hándicaps | Calibrado en sets y juegos sin empeorar en ganador | 1,25 | **descartada** (real: 0,1 h). Al mejor de 3 se queda cerca; al mejor de 5 no: da demasiados 3–0 |
| M-08 | Una sola red con varias salidas: ganador, primer set, sets, total de juegos y diferencia de juegos | Mejor que el modelo punto a punto en esos mercados, calibrada y sin empeorar en ganador | 1 | **descartada** (real: 1 h): gana al modelo punto a punto, pero se desvía más de un punto en tres mercados |
| M-09 | Memoria de cuotas: la red recibe la cuota que tuvieron los partidos anteriores de cada jugador, nunca la del que predice | Mejora a la red actual con IC 95 % que excluya el 0 | 0,75 | **no integrada** (real: 1 h): cumple, pero un control muestra que la mejora viene del marcador |
| M-10 | Confirmar con partidos nuevos si aprender el marcador ayuda a acertar el ganador | Mejora en 2024 – 7 jun. 2026 con IC 95 % corregido por comparaciones que excluya el 0 | 0,5 | **aceptada** (real: 1 h): mejora pequeña, pero se repite en todos los periodos. La memoria de cuotas se queda a las puertas |
| M-11 | Entrenar también con los Futures y las previas como ejemplos, no solo como historial | Mejora a la red actual con IC 95 % por torneos que excluya el 0 en 2022–2023, y se confirma en 2024 – 7 jun. 2026 | 1,0 | **descartada** (real: 1 h): cumple en 2022–2023, pero no se confirma en 2024–2026 |
| M-12 | La red reconoce a los rivales: enfrentamientos directos y rivales comunes dentro del historial | El de M-11 | 0,5 | **descartada** (real: 0,4 h): mejoraba en 2019–2021, pero no en 2022–2023 |
| M-13 | Enseñar primer set, sets, hándicap y total de juegos, y medir cuánto se desvían con la red de hoy | Desviación media de un punto como mucho, o con IC 95 % que incluya el 0, en cada mercado. El que no cumpla se enseña diciendo cuánto se desvía | 0,5 | **hecho** (real: 0,5 h). Cumplen los siete mercados; al mejor de 5, por poco |
| M-14 | Separar la red: una aparte para el marcador, o una por mercado, en vez de una para todo; y la media de la de hoy con las especializadas | Mejora la media de los cuatro mercados en 2022–2023 con IC 95 % por torneos que excluya el 0, sin empeorar claramente ninguno, y se confirma en 2024 – 7 jun. 2026 | 0,5 | **descartada** (real: 0,75 h). Separar no mejora. Juntar la de hoy con una por mercado, 25 redes en vez de 5, mejora 0,0002: no más que repetir la de hoy |
| M-15 | Un equipo de redes distintas para quién gana: la media de la de hoy con otras de memoria corta, más anchas o de tipo transformer | Mejora a la red de hoy en 2022–2023 con IC 95 % por torneos que excluya el 0, también frente a la de hoy con las mismas copias, y se confirma en 2024 – 7 jun. 2026 | 0,75 | **descartada** (real: 1 h, más 4 h de ordenador): la media de las cuatro mejora +2,0 ± 2,9 diezmilésimas, que puede ser azar |
| M-16 | ¿Se fía demasiado la red de quien vuelve de un parón largo? Y poner la web al día, porque sus datos acaban en junio de 2026 | Se corrige si la desviación tiene un IC 95 % por torneos que excluya el 0 en 2010–2023 y se repite, con el mismo signo, en 2024 – 7 jun. 2026 | 0,75 | **hecho** (real: 1 h). La red acierta de media con quien vuelve y no se corrige. La web ya usa los partidos hasta hoy |
| M-17 | Los torneos que empiezan el mismo día se ordenan por su código, no por la hora real, así que la red puede leer partidos de otra ciudad que aún no se habían jugado (un 2 % de los partidos, sobre todo Challenger) | No se lee nada de otro torneo con la misma fecha, se entrena otra vez y se dice cuánto cambia el log-loss. Se corrige aunque empeore | 0,5 | **aceptada** (real: incluida en R-07): el log-loss casi no cambia (0,0000 ± 0,0001), así que no inflaba los resultados |

## Fase 2: mercado (6 h)

| ID | Tarea o hipótesis | Criterio de aceptación | Horas | Estado |
|---|---|---|---:|---|
| K-01 | Descargar los precios históricos de Kalshi (ATP, Challenger y WTA) y seguir guardándolos a diario. Usar solo precios anteriores al inicio. Sacar también quién ganó las previas de Challenger, para completar D-01 | ≥ 95 % de partidos emparejados y precio previo en ≥ 90 % | 1,5 | **aceptada** (real: 0,9 h, 0,75 de descarga) |
| K-02 | Quitar el margen con los métodos de potencia o Shin | Mejora el log-loss de la casa año a año | 0,25 | **aceptada** (real: 0,05 h): Shin |
| K-03 | Combinar cuota y red en dos etapas, con regularización | Supera a la cuota sola con IC 95 % que excluya el 0 | 0,5 | **descartada** (real: 0,15 h), cerca del umbral |
| K-04 | Hay segmentos menos eficientes, sobre todo en Challenger. Máximo cinco, escritos antes de mirar | Se mantiene al corregir por comparaciones múltiples | 0,5 | **descartada** (real: 0,05 h). Dos se quedan cerca: jugadores fuera del top 100 y jugadores que vienen de la previa |
| K-05 | El precio de apertura es peor que el de cierre y deja margen si se entra pronto | CLV simulado positivo con IC 95 % que excluya el 0 | 0,5 | **aceptada con reservas** (real: 0,1 h): cumple, pero depende de precios que duran minutos. Decide B-04 |
| K-06 | Entrenar la red con WTA y repetir K-03 | Mismo criterio que K-03 | 1 | **aceptada en parte** (real: 1,4 h): la red de ATP mejora al aprender también de la WTA. En WTA no se supera a la cuota |
| K-07 | Repetir las apuestas simuladas con la mejor cuota del mercado y con Betfair Exchange, que opera en España | ROI positivo con IC 95 % corregido por comparaciones que excluya el 0 | 0,5 | **descartada** (real: 0,2 h): el mejor precio quita casi toda la pérdida, pero no se demuestra ganancia |
| K-08 | Ganador del primer set en Kalshi: ¿añade algo la red al precio? | Mejora al precio solo con IC 95 % corregido por comparaciones que excluya el 0 | 0,5 | **descartada** (real: 0,4 h): no mejora al precio |
| K-09 | Poner órdenes y esperar en Kalshi, en vez de aceptar el precio que haya | CLV simulado positivo con IC 95 % que excluya el 0 y ROI no negativo | 0,25 | **aceptada con reservas** (real: 0,3 h): cumple por poco y sobre precios ya usados. Falta confirmarla con la reserva final |
| K-10 | Poner órdenes en primer set, hándicap y total de juegos | ROI positivo con IC 95 % corregido por comparaciones que excluya el 0 | 0,25 | **aceptada en parte** (real: 0,3 h): primer set y hándicap, con reservas. Hay muy poco volumen y la red no hace falta |
| K-11 | Sin modelo: apostar cuando bet365 o la mejor casa paga más que la cuota justa de Pinnacle | ROI positivo con IC 95 % corregido por comparaciones que excluya el 0 | 0,25 | **descartada** (real: 0,25 h): no se demuestra ganancia ni en bet365 ni con la mejor cuota |
| K-12 | Partidos entre rivales con historial «piedra, papel o tijera» (A gana a B, B a C y C a A): ¿los calcula peor la casa? | Cuota + red mejora a la cuota sola en ese grupo, con IC 95 % por torneos que excluya el 0 | 0,25 | **descartada** (real: 0,1 h): positiva los cinco años, pero dentro del azar |

## Fase 3: simulación (1,5 h)

| ID | Tarea | Criterio de aceptación | Horas | Estado |
|---|---|---|---:|---|
| B-01 | Registro de apuestas en papel que solo admite añadir: hora, precio, probabilidad y versión del modelo | Ninguna fila se puede modificar después | 0,5 | **aceptada** (real: 0,1 h): cualquier cambio se detecta |
| B-02 | CLV frente al cierre sin margen e informe semanal | Se genera solo | 0,25 | **aceptada** (real: 0,1 h): busca solo el cierre y el resultado |
| B-03 | Kelly fraccionado (máximo ¼) con topes por apuesta y por día | Riesgo de ruina simulado inferior al 1 % | 0,25 | **aceptada** (real: 0,1 h): como mucho un 0,25 % del capital por apuesta y un 5 % por día |
| B-04 | Simulador realista: comisión, diferencial, retraso, límites y retiradas | ROI con y sin costes en el mismo informe | 0,5 | **aceptada** (real: 0,1 h). Con él, la puerta 3 no se supera |

## Fase 4: dónde y con qué dinero

| ID | Tarea | Criterio de aceptación | Horas | Estado |
|---|---|---|---:|---|
| V-02 | Buscar cómo guardar cuotas con hora de casas con licencia en España: ganador, sets, juegos y Challenger | Una fuente permitida, con el coste escrito. Si pide cuenta o pago, lo decide el responsable | 0,5 | **aceptada** (real: 0,4 h). [OddsPapi](https://oddspapi.io/en/docs), gratis: 250 consultas al mes, y el histórico no gasta cupo. Hay histórico en 2026 y no en las dos semanas de 2025 probadas. En una muestra de 32 partidos, bwin España está en 31; Pinnacle, en 2 de 16 en enero y 16 de 16 en mayo (de febrero a abril, 7 de 9 mirados); Codere, en 3; de bet365, Betfair y 888sport en versión española no salió nada. Con cuota actual sí hay siete casas españolas en un partido de la United Cup: bet365, bwin, Codere, 888sport, LeoVegas, Paf y Winamax. El 98 % de los partidos se empareja con los del proyecto |
| V-05 | Probar la red contra bwin España con los partidos de enero al 7 de junio de 2026, ATP y Challenger: ganador y primer set. Pinnacle, sin su margen, sirve de referencia | ROI positivo con el precio de bwin España e IC 95 % por torneos, corregido por los mercados probados, que excluya el 0. La hipótesis se escribe en el registro antes de descargar las cuotas | 1,0 | **descartada** (real: 0,8 h, más 3 de descarga): ninguna de las cuatro pruebas da ganancia (`reports/spain_report.txt`). bwin se queda un 7,9 % en el ganador y un 8,8 % en el primer set, y lo que elige la red se paga un 9 % por debajo de lo justo |
| V-06 | Otras puertas en bwin España: los primeros precios, «gana al menos un set» y juegos del primer set | Los de V-05, corregidos para tres pruebas | 0,25 | **descartada** (real: 0,2 h): ninguna de las tres da ganancia demostrada |
| V-07 | El mejor precio entre cinco casas con licencia en España (bwin, Betway, LeoVegas, Winamax y Codere) frente a lo justo según Pinnacle | Los de V-05, corregidos para dos pruebas, y que aguante sin los precios que parecen un error | 0,5 | **descartada** (real: 0,3 h, más 11 de descarga): 1.776 apuestas al ganador, ROI −0,2 % ± 6,1 (`reports/best_price_report.txt`) |

Las que faltan (V-01, V-03, V-04 y V-08) están en el [README](../README.md#fase-4-lo-que-falta).

## Fase 5: camino a la rentabilidad

La red sola no gana a la casa y cambiarla por otra más grande ya casi no ayuda (M-14, M-15). Lo que queda es **buscar el error de la casa**:
juntar red y cuota, entrar pronto y comprar al mejor precio. Antes no se podía medir bien, porque solo había 5.891 partidos con cuota. Desde
el 29-12-2026 hay unos 96.000 partidos ATP y Challenger de 2014 a 2026 con **cuota de apertura y de cierre** de cuatro casas (R-01).

**Qué ha salido** (29-12-2026). La regla que mejor funciona es sencilla: se mezcla lo que dicen las demás casas con lo que dice la red y se
entra si una casa paga más de un 10 % por encima.

| Dónde | Apuestas | ROI | ¿Se podía coger el precio? |
|---|---:|---:|---|
| Apertura de bet365, 2022–2023 | 939 | +23,6 % ± 10,3 | No se sabe |
| Apertura de bet365, 2024 – junio de 2026 | 2.014 | +22,8 % ± 6,1 | No se sabe |
| Cinco casas españolas, enero – junio de 2026, precio de 15 minutos después | 431 | +3,5 % ± 15,3 | Sí, y la ganancia no se demuestra |

**El camino, paso a paso.** Cada paso se prueba con varias opciones y solo pasa al siguiente la mejor:

```text
R-01 juntar partidos y cuotas
  ├─ ganador ────── R-02 ¿la red sabe algo que la cuota no? ── R-03 red que corrige la cuota ── R-07 red mejor, con la memoria de las cuotas
  ├─ momento ────── R-04 ¿hacia dónde se moverá la cuota?
  ├─ precio ─────── R-05 una casa que paga más de lo justo, según las demás
  └─ otras cuotas ─ R-06 total de juegos y hándicap
                       └── R-08 juntar lo que funcione en una sola estrategia ── R-09 ¿se podía apostar de verdad? ── V-04 en papel, en vivo
```

**Lo que se copia de otros proyectos**

| De dónde | Qué enseña | Dónde se usa |
|---|---|---|
| [Hubáček y Šír, 2023](https://arxiv.org/abs/2010.12508) | Una red algo peor que la casa puede ganar si no la imita. Al entrenar se castiga parecerse a la cuota: en 9.093 partidos de la NBA pasó de perder a ganar un poco | R-03 |
| [Yushkov, 2026](https://arxiv.org/abs/2612.08019) | 5.498 partidos de tenis en vivo: el modelo adivina hacia dónde va el precio un día antes, pero no gana dinero. Hay que comparar siempre con el precio delante, y su autor encontró una fuga en sus datos | R-02, R-04 |
| [Kaunitz y otros, 2017](https://arxiv.org/abs/1710.02824) | Sin modelo: apostar cuando una casa paga más que la media de las demás. Ganaron, y las casas les limitaron las cuentas | R-05 |
| [Penn y otros, 2025](https://arxiv.org/abs/2508.15956) | Sacar el nivel de cada jugador de las cuotas de sus partidos pasados: 73,5 % de aciertos en Grand Slams, y la casa, 74,1 % | R-07 |
| [Clegg y Cartlidge, 2025](https://arxiv.org/abs/2510.20454) | Rivales «piedra, papel o tijera». Aquí ya se probó y no se confirmó (K-12) | |
| [TabM](https://github.com/yandex-research/tabm) (1.160 estrellas) | Muchas redes pequeñas dentro de una: de lo mejor para tablas de datos | R-03 |
| [TabICL](https://github.com/soda-inria/tabicl) (1.565 estrellas) | Red ya entrenada con millones de tablas inventadas; no hay que ajustarla | R-03 |
| [NBA-Machine-Learning-Sports-Betting](https://github.com/kyleskom/NBA-Machine-Learning-Sports-Betting) (1.822 estrellas) | Predicción, cuotas de varias casas, valor esperado y Kelly. Ya está todo aquí | |
| [sports-betting-customloss](https://github.com/charlesmalafosse/sports-betting-customloss) (95 estrellas) | Entrenar la red para ganar dinero en vez de para acertar. Lo prueba con solo 200 partidos | R-03 |
| [tennis-xgboost-autoresearch](https://github.com/buildoak/tennis-xgboost-autoresearch) (24 estrellas) | Lo que más le ayudó en ATP: Elo de saque y de resto, historial al mejor de 5 y país. Y una lección: su buscador automático acabó haciendo trampas con la nota | R-07 |

| ID | Tarea | Criterio de aceptación | Horas | Estado |
|---|---|---|---:|---|
| R-01 | Juntar nuestros partidos con las cuotas de apertura y cierre de bet365, Betfair, Ladbrokes y Unibet | ≥ 95 % de los partidos ATP y Challenger de 2015 – 7 jun. 2026 que están en las dos fuentes, y ≥ 99,5 % con el mismo ganador | 0,5 | **aceptada** (real: 0,3 h) |
| R-02 | ¿Sabe la red algo que la cuota no recoge? K-03 otra vez, con unas diez veces más partidos | Red + cuota mejora a la cuota sola con IC corregido para dos pruebas (apertura y cierre) que excluya el 0 | 0,5 | **aceptada** (real: 0,1 h) |
| R-03 | Red que corrige la cuota. Opciones: árboles, red pequeña, TabM y TabICL; y tres formas de entrenarla: acertar, no imitar a la casa y ganar dinero | Mejora a la mezcla simple de R-02 en 2022–2023 con IC 95 % que excluya el 0, y se confirma en 2024–2026 | 1,5 | **aceptada en parte**, sobre el papel (real: 1,5 h): los árboles eligen mejor qué apostar en la apertura de bet365, pero no se demuestra que acierten más que la mezcla simple: `reports/correction_report.txt` |
| R-04 | Adivinar el cierre desde la apertura y apostar pronto | CLV y ROI positivos con IC 95 % que excluya el 0 | 0,5 | **aceptada** en bet365, sobre el papel (real: 0,5 h): `reports/early_report.txt` |
| R-05 | Buscar la casa que paga más de lo justo según las demás, en la apertura y en el cierre, con y sin la red | ROI positivo con IC 95 % corregido por comparaciones que excluya el 0 | 0,5 | **aceptada** en la apertura con la red, sobre el papel (real: 0,2 h) |
| R-06 | Lo mismo en total de juegos y hándicap de juegos, con lo que la red espera del marcador | Los de R-05 | 0,5 | **descartada** (real: 0,6 h): la única prueba que cumplía, con 80 apuestas, pierde al confirmarla |
| R-07 | Mejorar la red: nivel sacado de las cuotas pasadas, también de Challenger; Elo de saque y de resto; jugar en casa | Mejora a la red de hoy en 2022–2023 con IC 95 % que excluya el 0, y se confirma en 2024–2026 | 1,5 | **aceptada** (real: 1,5 h, con M-17 y el entrenamiento): entra el nivel sacado de las cuotas; el saque y jugar en casa no ayudan |
| R-08 | Juntar lo que haya funcionado en una estrategia: qué se apuesta, dónde, cuándo y cuánto | ROI positivo con IC 95 % que excluya el 0 en 2022–2023 y otra vez en 2024–2026, con y sin retiradas | 0,5 | **cumple sobre el papel** (real: 0,3 h), pero no se da por utilizable: `reports/strategy_report.txt` |
| R-09 | ¿Se podía apostar a ese precio? Cuánto dura la cuota de apertura y qué casas operan en España | La ventaja se mantiene pagando el precio de 15 minutos después, con las cuotas con hora de OddsPapi | 0,5 | **no cumple** (real: 0,3 h): el precio aguanta, pero la ganancia no se demuestra en las casas españolas (`reports/first_hours_report.txt`) |
| R-10 | ¿Sale rentable Betfair con cuota + red, pagando comisión y con datos con retraso? | ROI después de comisión positivo con IC 95 % que excluya el 0 en 2022–2023 y otra vez en 2024–2026, y un retraso que no se coma la ventaja | 0,3 | **descartada** (real: 0,3 h): el retraso no estorba, pero cerca del partido no se demuestra ganancia |
| R-11 | Pantalla «Cuotas» en la web: los próximos partidos, lo que paga cada casa y un aviso cuando una paga más de un 10 % por encima del precio justo (la regla de R-05). Solo avisa | Funciona con cuotas reales y no avisa con precios viejos | 0,75 | **hecho** (real: 1 h). Probada el 29-12-2026 con la United Cup: 6 partidos, ningún aviso |

**Reglas de esta fase.** Las opciones se comparan con 2015–2021. La elegida se prueba una vez con 2022–2023 y, si pasa, otra con 2024 – 7 de junio
de 2026. Todas las probabilidades de la red son de redes que no habían visto ese año. Los partidos reservados siguen cerrados.

**Cuidado con la cuota de apertura.** El archivo no dice a qué hora se publicó y cada casa abre a una distinta: sirve para saber si hay una
ventaja, no para asegurar que se pudiera aprovechar. Eso lo decide R-09.
