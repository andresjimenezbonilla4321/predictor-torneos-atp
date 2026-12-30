# Predictor ATP

Sistema de predicción de partidos ATP y Challenger, construido como los proyectos profesionales de apuestas
deportivas: un modelo propio, una combinación con el precio del mercado y un control estricto que decide si
hay ventaja real.

**Objetivo:** encontrar una ventaja demostrable sobre las cuotas, o descartarla con datos.
**Hoy todavía no la hay en un sitio donde se pueda usar.** La red ya acierta casi igual que la casa (0,0006 ± 0,0031 de distancia) y le
añade algo a la cuota (R-02). Sobre el papel, con los precios de salida de bet365, habría ganado un **+21,9 % ± 6,3** sin contar
los precios que parecen un error (S-01), y la misma regla repite en el tenis femenino, que no se usó para elegirla: **+17,8 % ± 6,2** (S-02).
Esos precios suelen durar lo bastante para cogerlos, pero con precios con hora la ganancia **no se demuestra**: +6,4 % ± 15,7 en la bet365
internacional (R-12) y +3,5 % ± 15,3 en cinco casas españolas (R-09). Ahí, entrando antes de que baje el precio, se compra más barato que el cierre también en
mujeres (S-29); falta ver si eso se convierte en dinero.

**La otra pista:** en Kalshi, poner una orden algo más barata y esperar, en vez de aceptar el precio que haya (K-09).
Con precios de 2026, 927 compras simuladas dan un **+9,3 % ± 6,0**, y compran un 1,4 % ± 1,2 más barato que el cierre. Sin la red, la
ganancia desaparece. **Todavía no está confirmado:** cumple por poco y con precios que ya se habían usado en otras pruebas. Falta
repetirlo con la reserva final. Además, la web de Kalshi está bloqueada en España, así que allí solo sirve para investigar
([riesgos](#datos-licencias-y-riesgos)).

**Cabe poco dinero.** Esa simulación compra como mucho 100 contratos por jugador (unos 38 $ de mediana). Con un tope de 500, y con la red anterior, la ventaja en el
precio baja a +0,2 % ± 1,6 y con 2.000 es negativa. La reserva final tendría unas 1.250 compras: si la ventaja real es del 1,3 %, la
demostraría unas 6 de cada 10 veces.

| Estado | 30-12-2026 |
|---|---|
| Modelo en uso | Red neuronal que lee los últimos 96 partidos de cada jugador, incluidos los Futures, aprende también de partidos WTA y de cómo queda el marcador, y sabe cómo han visto las casas a cada jugador en sus partidos anteriores (`neural.py`) |
| Fase actual | **Fase 7: datos nuevos para la red,** terminada: mejora la red femenina y la masculina se queda igual. Ahora, buscar dónde se podría usar legalmente en España. La puerta 2 no se supera y la 3 está pendiente de confirmar: no hay ventaja demostrada en un sitio donde se pueda usar |
| Siguiente tarea | P-04, en la [fase 8](#fase-8-un-producto-para-clientes): enviar los correos de permiso de los datos, que hace el responsable. Después, V-01, en enero de 2027: medir cuánto dinero hay en el tenis de Betfair España durante el Open de Australia. Las fases [6](#fase-6-seguir-mejorando) y [7](#fase-7-datos-nuevos-para-la-red) están terminadas |
| Trabajo pendiente | Cuatro tareas de la fase 4: V-01, V-03, V-04 y V-08. La reserva final sigue cerrada; las pruebas en papel con partidos nuevos duran unos 8 meses en Betway (V-04) y unos 10 en Kalshi (V-08) |
| Dinero real | No. Solo simulación hasta superar la puerta 3 |

![Animación de la red neuronal prediciendo un partido entre Alcaraz y Sinner con los datos hasta diciembre de 2026: lee los últimos partidos de cada jugador y la señal avanza de neurona en neurona hasta la probabilidad final](docs/red_neuronal.webp)

*La red en un partido como si se jugara el 29-12-2026, con los datos hasta ese día. Sinner no juega desde Wimbledon y Alcaraz es el
favorito, con un 58 %. Es una probabilidad, no una certeza.* [Cómo está hecha la animación](docs/visual.md).

**Contenido:** [Resultados](#resultados) · [Método](#método) · [Diagnóstico](#diagnóstico-frente-al-mercado) ·
[Hoja de ruta](#hoja-de-ruta) · [Tareas y horas](#tareas-y-horas) · [Cómo se itera](#cómo-se-itera) ·
[Registro](#registro-de-experimentos) · [Uso](#instalación-y-uso) · [Arquitectura](#arquitectura) ·
[Datos y riesgos](#datos-licencias-y-riesgos)

---

## Resultados

Partidos de 2024 – junio de 2026, con modelos entrenados solo hasta 2023. Log-loss: menor es mejor.

| Predictor | Acierto | Log-loss (23.134 partidos) |
|---|---:|---:|
| Elo | 64,5 % | 0,6273 |
| Regresión logística | 65,2 % | 0,6190 |
| **Red neuronal con secuencias** | **66,4 %** | **0,6080** |

La red mejora a la logística en 0,0110 ± 0,0017, tanto en el circuito principal como en Challenger.

| Frente a la casa (5.891 partidos con cuota) | Acierto | Log-loss | Distancia con la casa |
|---|---:|---:|---:|
| **Casa de apuestas** (sin su margen, método de Shin) | **68,8 %** | **0,5855** | |
| **Red neuronal** | 68,6 % | 0,5861 | 0,0006 |
| Regresión logística | 67,3 % | 0,5982 | 0,0127 |
| Modelo anterior (noviembre de 2026) | 66,9 % | 0,6011 | 0,0156 |

- **Año a año (2015–2023):** entrenando cada vez solo con los años anteriores, la red gana a la logística en los nueve
  años: 0,5993 frente a 0,6085 en 68.242 partidos, una mejora de 0,0092 ± 0,0011.
- **Calibración:** cuando la red da entre un 70 y un 75 % al favorito, gana el 71,6 % de las veces.
- **Torneos:** en 678 torneos reales, el log-loss del campeón es 2,704, frente a 2,810 con solo Elo.
- **Apuestas simuladas:** ROI de −0,9 % ± 4,6. Con el modelo de noviembre era de −8,4 % ± 4,5.

Todo sale de un solo comando, `python -m predictor.model.evaluate --yearly` (unos 30 min con GPU). Informes completos: `reports/evaluate_report.txt`, `reports/train_neural_report.txt`, `reports/train_best_report.txt`, `reports/odds_report.txt`, `reports/clv_report.txt`, `reports/simulator_report.txt`, `reports/backtest_report.txt`.

---

## Método

Un sistema profesional separa cinco capas. Esta tabla dice en qué se basa cada una y cómo está aquí.

| Capa | Qué hacen los profesionales | Aquí |
|---|---|---|
| 1. Datos | Fuentes vivas y todo fechado: qué se sabía y cuándo | Parcial: `live.py` trae los partidos hasta hoy; de las previas de Challenger y de los Futures solo se sabe quién ganó (D-01, M-06) |
| 2. Modelo propio | Probabilidades calibradas sin mirar la cuota | **Hecho:** red neuronal, con la logística como referencia |
| 3. Mercado | Combinar modelo y cuota en una segunda etapa, como [Benter (1994)](https://econpapers.repec.org/RePEc:wsi:wschap:9789812819192_0019) | Hecha y probada, pero su mejora sobre la cuota no se distingue del azar (K-03) |
| 4. Apuesta | Mejor precio disponible y Kelly fraccionado | **Hecho, en papel:** un cuarto de Kelly con topes (B-03). Falta comparar el precio entre varias casas |
| 5. Control | Comparar cada apuesta con la cuota de cierre (CLV) y registrar todo | **Hecho, en papel:** registro que no se puede alterar sin que se note (B-01) y CLV e informe semanal (B-02) |

Tres ideas que guían las decisiones:

- **Se elige por calibración, no por acierto.** En apuestas de la NBA, elegir así dio mejores resultados que
  elegir por acierto ([Walsh y Joshi, 2024](https://arxiv.org/abs/2303.06021)).
- **La red tuvo que ganarse el sitio.** En tenis se han publicado resultados muy parecidos con redes y con
  otros modelos ([Wilkens, 2021](https://doi.org/10.3233/JSA-200463)). Aquí ocurre lo mismo si todos usan los
  mismos datos resumidos.
- **El precio es parte del modelo.** Una buena probabilidad a mal precio pierde dinero.

### Qué modelo es mejor

Validación 2022–2023 (17.157 partidos), entrenando hasta 2021:

| Modelo | Qué ve | Log-loss |
|---|---|---:|
| Regresión logística, XGBoost, LightGBM o una red simple | Un resumen de cada jugador | 0,6217–0,6222 |
| Red que lee los últimos 96 partidos | Los partidos uno a uno | 0,6143 |
| La misma, con los Futures en el historial | Ídem | 0,6116 |
| **La de hoy:** aprende además de la WTA y del marcador, sabe cómo ven las casas a cada jugador y practica antes con 400.000 historiales | Ídem | **0,6082** |

La ventaja no viene de usar una red, sino de **leer los partidos uno a uno**: contra quién, en qué superficie, con qué margen y hace
cuánto. Los transformers, las redes más grandes y las medias de varias redes no han ayudado. Todo lo probado, las dos fugas de datos que
se encontraron y lo bien que cuadran los pronósticos de sets y juegos: [docs/modelo.md](docs/modelo.md).

---

## Diagnóstico frente al mercado

- **La cuota ya contiene casi todo lo que sabe la red, pero no todo.** En 39.000 partidos de 2022 – junio de 2026, sumar la red mejora a la
  cuota de cierre en 0,0019 ± 0,0007 y a la de apertura en 0,0048 ± 0,0010 (R-02).
- **Con una sola casa no está demostrado que se gane.** Apostando en bet365 a todo lo que la red ve bien pagado, se pierde un 0,9 % ± 4,6. Buscar siempre el mejor
  precio quita casi toda la pérdida, pero no demuestra ganancia (K-07).
- **La mejor pista es entrar pronto.** La regla: comprar en la casa que acaba de abrir si paga más de un 10 % por encima de lo que dicen las
  demás casas y la red (R-08).
- **El precio dura poco.** En Kalshi, la ventaja de la apertura casi desaparece a los 15 minutos (K-05).
- **Demostrar una ventaja exige muchas apuestas:** con un ROI real del 5 % hacen falta unas 2.800, y con un 2 %, unas 17.600. Por eso en vivo
  se mirará el **CLV**: si la cuota tomada era mejor que la de cierre.

| La regla de R-08, sobre el papel | Apuestas | ROI |
|---|---:|---:|
| Apertura de bet365, 2024 – junio de 2026, sin precios raros (S-01) | 2.116 | +21,9 % ± 6,3 |
| Lo mismo en el tenis femenino (S-02) | 2.128 | +17,8 % ± 6,2 |
| Con la red femenina de T-05, en esos mismos partidos ya vistos (T-16) | 1.939 | +20,5 % ± 6,4 |
| Cinco casas españolas con precios con hora, enero – junio de 2026 (R-09) | 431 | +3,5 % ± 15,3: no se demuestra |
| bet365 internacional con precios con hora, marzo – junio de 2026 (R-12) | 326 | +6,4 % ± 15,7: no se demuestra |

La primera fila es con la red de hoy, y la segunda, con la de S-27. Cuando se probó la regla, con la anterior, salieron +19,4 % ± 6,4 y +20,8 % ± 6,6.

El archivo de aperturas no dice a qué hora se publicó cada precio. En R-12, cuando se vio ese precio, duró más de 15 minutos 9 de cada 10 veces. Con todos los números: [docs/diagnostico.md](docs/diagnostico.md).

---

## Hoja de ruta

Cada fase termina en una puerta. **Si no se supera, no se pasa a la siguiente.**

| Fase | Qué se construye | Puerta de salida | Horas | Estado |
|---|---|---|---:|---|
| **0. Base fiable** | Datos vivos, evaluación única, integración continua | Datos de la última semana y un comando que reproduce todas las métricas | 1,5 | En curso |
| **1. Modelo** | Red neuronal y rondas previas; quedan mejoras | Distancia con la casa menor de 0,010 | 6 | **Superada** (0,0025 en 2022–2023; 0,0006 en 2024–2026) |
| **2. Mercado** | Precios con hora y combinación en dos etapas | Cuota + modelo supera a la cuota sola, con IC 95 % que excluya el 0 | 6 | **No superada** en el circuito principal (K-03), ni por segmentos (K-04), ni en WTA (K-06), ni con mejores precios (K-07, K-11), ni en el primer set (K-08). Con el precio de apertura de Kalshi sí mejora (K-05) |
| **3. Simulación** | Apuestas en papel, CLV y tamaño de apuesta | 1.000 apuestas simuladas con precios históricos de Kalshi anteriores al partido, restando comisión y diferencial: CLV medio positivo con IC 95 % que excluya el 0 y ROI no negativo | 1,5 | **Pendiente de confirmar** (K-09): 1.091 compras, CLV +1,6 % ± 1,1, ROI +8,9 % ± 5,6, pero sobre precios ya usados. Aceptando el precio que haya, no se supera (B-04) |
| **4. Confirmación y decisión** | Prueba en vivo (4–7 meses), búsqueda de un operador con licencia en España (margen, límites a quien gana y precios) e informe final con riesgos | La toma el responsable del proyecto. Ningún script apuesta dinero | | |
| **8. Producto** | Una web para clientes: comparador de cuotas, pronósticos por suscripción y, solo si se demuestra, avisos de valor. [Detalle](#fase-8-un-producto-para-clientes) | Permiso para usar los datos cobrando, historial público y revisión de un abogado, antes del primer cliente | 5 | En curso |

**Orden de lo que queda:** P-04 (los correos los envía el responsable), y cuando toquen por fecha, V-01, V-03, V-04 y V-08.
Las tareas marcadas como bloqueadas por una puerta también se hacen en este orden, porque son solo simulación.

**Cuándo parar.** Si diez experimentos seguidos de la fase 2 no mejoran a la cuota, se da por descartada la ventaja
en ese mercado. Quedarían dos salidas: probar otro (sets y juegos; WTA ya se probó en K-06) o convertir el proyecto en una herramienta
de análisis y simulación de torneos, donde ya funciona.

---

## Tareas y horas

Las horas son de trabajo del agente (programar, ejecutar y medir), no de una persona. Son estimaciones: cada
iteración anota el tiempo real para corregirlas. **Total pendiente: unas 3,5 horas** (1 de V-01 y V-03 y 2,5 de la fase 8, sin contar P-07), más la espera de la confirmación en vivo.

Estados: `pendiente`, `en curso`, `aceptada`, `descartada`, `bloqueada`.

Las tareas de las fases 0 a 5, ya hechas, están en [docs/tareas.md](docs/tareas.md).

### Fase 4: lo que falta

| ID | Tarea | Criterio de aceptación | Horas | Estado |
|---|---|---|---:|---|
| V-01 | Medir en enero de 2027, con el Open de Australia, cuánto dinero hay en el tenis de Betfair España, la bolsa de apuestas a la que se accede desde aquí | Al menos 100 € a cada lado, 3 horas antes de empezar, en la mitad de los partidos ATP mirados (mínimo 30) | 0,5 | `pendiente`. Primer vistazo el 28-12-2026: un solo partido, una exhibición en juego, con entre 1 € y 45 € por cuota |
| V-03 | Repetir K-09 en la reserva final, una sola vez y sin cambiar nada | El escrito en el registro | 0,5 | `pendiente`. No se abre hasta terminar V-01 y con permiso del responsable. Según [S-30](docs/reserva.md), solo la demostraría unas 6 de cada 10 veces. La red con la que se escribió la regla se guarda en `models/antes_de_R-07/`, solo en el ordenador del proyecto |
| V-04 | Apuestas en papel con partidos nuevos en Betway España, y las demás casas españolas para comparar (`forward.py`) | El escrito en el registro: precio a las 200 apuestas y ganancia a las 1.160 | | `en curso` desde el 1 de enero de 2027 (unos 8 meses). Primeros resultados, a partir del 11 de enero |
| V-08 | Órdenes en papel en Kalshi con partidos nuevos, por si algún día hay una vía legal (`forward_kalshi.py`). Desde España no se puede usar | El escrito en el registro: precio a las 200 compras y ganancia a las 600 | 1 | `en curso` desde el 1 de enero de 2027 (unos 10 meses) |

### Fase 6: seguir mejorando

Terminada: no quedan tareas. Se hicieron en orden de lo que más puede cambiar las cosas: primero saber si la ganancia de R-08 es de verdad,
después empezar a guardar pruebas reales y después mejorar la red.

| ID | Tarea | Criterio de aceptación | Horas | Estado |
|---|---|---|---:|---|
| S-01 | **Auditar las cuotas de apertura.** ¿La ganancia de R-08 sale de precios de verdad o de errores del archivo: jugadores cambiados de lado, cifras mal copiadas, cuotas imposibles? Se compara la apertura de bet365 con las otras tres casas y con su propio cierre | Se escribe antes qué es sospechoso. Sin esas apuestas, el ROI de R-08 sigue por encima de 0 con IC 95 % en 2022–2023 y en 2024–2026 | 0,5 | **aceptada** (real: 0,2 h): la ganancia aguanta sin los precios raros, +19,4 % ± 6,4: `reports/audit_report.txt` |
| R-12 | **¿Dura el precio de salida de bet365?** La regla de R-08 con precios con hora de la bet365 internacional | El escrito en el registro | 0,25 | **no cumple** (real: 0,3 h, sin contar la descarga): el precio se podía coger y es un 6,4 % ± 2,3 mejor que el cierre de Pinnacle, pero el ROI no se distingue de 0: +6,4 % ± 15,7. `reports/bet365_report.txt` |
| S-02 | **La misma regla en el tenis femenino.** El archivo trae unos 66.000 partidos femeninos de 2014 a 2026 con la apertura de bet365, que nunca se han mirado. Es la prueba más limpia que queda de R-08, y además otro mercado | R-08 sin cambiar nada, con una red que no haya visto ese año: ROI, con y sin retiradas, por encima de 0 con IC 95 % en 2022–2023 y en 2024–2026 | 1 | **aceptada** (real: 0,4 h): +25,9 % ± 11,8 y +20,8 % ± 6,6 sin precios raros, en partidos nunca mirados: `reports/women_report.txt`. Ya está en la web (S-19) |
| S-19 | **Llevar S-02 a la web.** Los avisos de «Cuotas» también para partidos femeninos. Los datos femeninos acaban en junio de 2026: hace falta una fuente gratis que llegue hasta hoy, con licencia que lo permita, y una red femenina lista para predecir | Los datos llegan hasta la última semana jugada y coinciden con los de siempre en los partidos que tienen los dos. La pantalla enseña partidos femeninos con su aviso, y dice hasta qué fecha llegan los datos | 1 | **hecho** (real: 0,3 h): datos femeninos hasta esta semana, red propia y pantalla probada con cuotas reales de la United Cup |
| S-03 | **Apuntar solos los avisos.** Cada aviso de la pantalla «Cuotas» entra en el registro de papel (B-01), y su cierre y resultado se buscan después. Hoy hay 0 predicciones guardadas antes de un partido | Un aviso de prueba recorre todo el camino, no se apunta dos veces y no se puede cambiar sin que se note | 0,75 | **hecho** (real: 0,2 h): 14 pronósticos reales guardados el 30-12-2026, y los avisos se apuntan y se cierran solos |
| S-04 | **Cuándo gastar las 250 consultas del mes.** Con los precios con hora de 2026, a qué horas conviene mirar para ver más avisos a tiempo | Un horario que vea más avisos que mirar siempre a la misma hora, con IC 95 % que excluya el 0 | 0,5 | **descartada** (real: 0,1 h): un horario especial no ve más que mirar cada mañana, que ya ve la mitad de los avisos |
| S-05 | **Aprender también de la cuota de cierre.** Hoy la red aprende de quién ganó: un 1 o un 0 con mucho azar. El cierre dice cuánto favorito era cada uno. Se entrena con una mezcla de los dos, solo en partidos pasados | Regla de modelo | 1,25 | **descartada** (real: 0,3 h): +1,9 ± 2,5 diezmilésimas en 2022–2023, no se distingue de cero |
| S-06 | **La red entera, mirando el precio.** Parte de la cuota de apertura y aprende solo cuánto se equivoca, leyendo los 96 partidos. En R-03 solo veía datos resumidos | Mejora a la mezcla de R-02 en log-loss, con la regla de modelo | 1,25 | **descartada** (real: 0,2 h): en 2019–2021 ninguna de las tres formas mejora a la mezcla de cuota y red |
| S-07 | **Cuánto duda la red.** Si sus cinco copias no se ponen de acuerdo, ¿se equivoca más? Si es así, se acerca a la cuota o se apuesta menos | Mejor log-loss de cuota + red, o más ROI con el mismo dinero, con la regla de modelo | 0,5 | **descartada** (real: 0,1 h): la duda entre copias no dice dónde se equivoca la red, ni sirve para apostar mejor |
| S-08 | **Dar más peso a los partidos recientes** al entrenar, y probar cada cuánto conviene entrenarla otra vez | Regla de modelo | 0,5 | **descartada** (real: 0,35 h): dar más peso a lo reciente empeora. Dar más a lo antiguo mejora muy poco (+0,9 ± 1,0 en 2022–2023) y pasa a S-27. Entrenar cada enero, +3,0 ± 4,3: sin demostrar |
| S-09 | **Media de pesos** (EMA y SWA) durante el entrenamiento: una red más estable por el mismo precio | Regla de modelo | 0,5 | **descartada** (real: 0,25 h): la mejor de tres formas da +0,6 ± 1,4 diezmilésimas en 2022–2023, no se distingue de cero |
| S-10 | **Cómo entró cada jugador en el torneo:** previa, invitación, repescado o ranking protegido, que delata a quien vuelve de una lesión. El dato ya está en las tablas; antes se comprueba que no se rellenó después | Regla de modelo | 0,5 | **descartada** (real: 0,15 h): el dato es de antes del partido, pero no ayuda (−2,4 ± 4,2 diezmilésimas en 2019–2021 la mejor) |
| S-11 | **Un repaso final por circuito:** una copia afinada con ATP y otra con Challenger, en vez de una para los dos | Regla de modelo, en cada circuito | 0,5 | **descartada** (real: 0,2 h): en 2022–2023 no mejora ni en ATP (−1,1 ± 3,9 diezmilésimas) ni en Challenger (−0,6 ± 2,6) |
| S-12 | **Ejercicio previo sin resultado.** Antes de aprender quién gana, la red practica adivinando partidos tapados del historial, con los 700.000 disponibles, Futures incluidos. Dos formas: adivinar datos tapados o el partido siguiente | Regla de modelo | 1 | **descartada** (real: 0,3 h): practicar antes suma un poco (+2,4 y +1,6 diezmilésimas), pero en 2022–2023 no se distingue de cero (± 4,0). Pasa a S-27 |
| S-13 | **La casa lenta.** Cuando Pinnacle mueve su precio, ¿qué casa española tarda más en seguirla? Se entra en la que aún no se ha movido | ROI y precio frente al cierre de Pinnacle por encima de 0, con IC 95 % corregido por casas | 0,5 | **descartada** (real: 0,15 h): la más lenta es LeoVegas, que tarda unas 6 horas en seguir a Pinnacle. Entrar ahí da +7,4 % ± 12,8: no se demuestra ganancia en ninguna casa |
| S-14 | **Dos señales a la vez:** valor frente a las demás casas (R-05) y cierre estimado a favor (R-04) | Más extremo bajo del ROI que R-08 en 2022–2023, y se confirma en 2024–2026 | 0,4 | **descartada** (real: 0,1 h): exigir las dos deja menos de la mitad de las apuestas (225 frente a 544 en 2019–2021) y gana parecido en cada una, así que el capital crece mucho menos (+13 % frente a +45 %) |
| S-15 | **El campeón del torneo.** El simulador frente al precio de campeón de Kalshi, un mercado con menos ojos encima. Solo para investigar | Simulador + precio mejora al precio solo, con IC 95 % por torneos que excluya el 0 | 0,75 | **cerrada sin medir** (real: 0,1 h): solo hay unos 15 torneos con precio de campeón y harían falta unos 290 para demostrar una mejora razonable |
| S-16 | **A qué precio poner la orden.** En Kalshi, cuánto por debajo y hasta cuándo esperar según el partido, para que no compren solo cuando uno se equivoca (sigue a K-09) | Mejor CLV que K-09 en los mismos partidos, con IC 95 % que excluya el 0 | 0,5 | **cumple, solo en Kalshi** (real: 0,15 h): esperar un precio 10 centavos más barato en vez de 6 sube la ventaja en el precio de +1,4 % ± 1,3 a +7,5 % ± 4,0, con un tercio de las compras. No se integra: allí no se puede apostar desde España |
| S-17 | **Dejarlo listo para publicar.** README más corto, con el registro en su propio archivo, y repaso de que no se sube ninguna clave ni dato ajeno. **Se hace antes del primer push**, le toque o no | Tests y estilo pasan en un clon nuevo; nada privado en ningún commit pendiente | 0,75 | **hecho** (real: 0,2 h): README de 147 a 43 KB, un clon nuevo pasa los tests y el estilo, y no hay claves ni datos ajenos en ningún commit |
| S-18 | **Investigación a fondo.** Leer papers de redes neuronales con éxito y proyectos parecidos, y sacar ideas nuevas. **Se hace cuando fallen cuatro tareas seguidas o no quede ninguna**, dos veces como mucho | `docs/investigacion.md` con al menos 15 fuentes leídas, qué demuestra cada una y si aquí se puede probar; y cinco tareas nuevas o más, con umbral y horas | 1 | **hecha, las dos rondas** (real: 0,4 h, 30-12-2026): 39 fuentes en [docs/investigacion.md](docs/investigacion.md) y trece tareas nuevas, de S-20 a S-32 |
| S-20 | **Medir con menos ruido.** Un 6-4 en el tercero cuenta igual que un paseo: el resultado trae mucha suerte. La cuota de cierre dice cuánta, y se puede restar. Solo cambia la forma de medir, no la red | En las comparaciones de R-07, ya decididas, el margen de error baja al menos un 25 % y el resultado no cambia más de lo que da el azar. Si cumple, sirve para elegir con 2019–2021; se sigue decidiendo como hasta ahora | 0,4 | **descartada** (real: 0,1 h): el margen de error baja un 76 %, pero da la mitad de la mejora que de verdad hubo |
| S-21 | **Aprender también de las retiradas.** Hoy se quitan al entrenar, y son un 3 % de los partidos: justo aquellos en los que alguien estaba lesionado | Regla de modelo | 0,3 | **descartada** (real: 1 h): mejora a la red sin calibrar, pero no a la que se usa, que va calibrada: +0,1 ± 2,2 diezmilésimas en 2024 – jun. 2026 |
| S-22 | **El nivel según la casa, mejor hecho.** En R-07 ayudó un nivel sacado de cuotas pasadas, pero no mira la superficie ni cuánto hace de cada partido. Se calcula otra vez con las dos cosas | Regla de modelo | 1 | **descartada** (real: 0,3 h): +1,2 ± 3,9 diezmilésimas en 2022–2023, no se distingue de cero |
| S-23 | **La historia del ranking:** el de hace un año, el mejor que ha tenido y si sube o baja. Un 150 que fue 20 no es un 150 cualquiera | Regla de modelo | 0,5 | **descartada** (real: 0,2 h): en 2019–2021 ninguna de las dos formas mejora a la red en uso (−1,2 ± 3,1 la mejor) |
| S-24 | **Darle los números más masticados.** Cada dato pasa a varias señales antes de entrar en la red, que así ve mejor los escalones | Regla de modelo | 0,5 | **descartada** (real: 0,15 h): las tres formas empeoran la red en 2019–2021 (entre −2,4 y −6,3 diezmilésimas) |
| S-25 | **No todas las casas valen lo mismo.** El precio justo es hoy la media de las casas; se aprende cuánto pesa cada una y cómo quitar el margen de cada una | Mejora a la mezcla de R-02 en log-loss, con la regla de modelo | 0,4 | **descartada** (real: 0,15 h): con pesos por casa se acierta igual que con la media simple, en la apertura (−0,4 ± 2,0 diezmilésimas en 2022–2023) y en el cierre (−0,2 ± 3,8) |
| S-26 | **¿Hasta qué hora sabe la red algo que el precio no?** Cuánto añade a 24, 12, 6 y 1 horas del partido, con los precios con hora de 2026 | Se dice en qué horas mejora al precio solo, con IC 95 % por torneos corregido para las cuatro | 0,3 | **hecha** (real: 0,15 h): no se demuestra en ninguna hora. Lo que añade la red parece bajar de 24 horas a 1 (+17, +11, +6 y +3 diezmilésimas), pero hay pocos partidos con precios con hora |
| S-27 | **Sumar mejoras pequeñas.** Las que se queden cerca (la de M-15, las 9 vueltas de S-31, los 12 años de S-08, el tramo final de S-09, la práctica de S-12 y las que salgan de aquí) se prueban juntas, después de las demás. La de S-05 ya no cuenta: con la red calibrada no mejora nada | Regla de modelo. En 2022–2023 ya se han visto por separado, así que lo que cuenta es 2024 – 7 jun. 2026 | 0,75 | **aceptada, paso adelante** (real: 2,5 h, casi todo entrenamiento): +7,6 ± 6,7 diezmilésimas en 2022–2023 y +12,1 ± 5,9 en 2024–2026. Sin fugas. Es la red en uso |
| S-28 | **¿Sirve el precio de cierre como vara de medir?** En R-09 y R-12 se compró más barato que el cierre de Pinnacle, pero la ganancia no se demuestra por falta de apuestas. Si quien gana al cierre acaba ganando dinero, hacen falta muchas menos para saberlo | En el archivo, hombres y mujeres, 2022–2023 y 2024 – jun. 2026: las apuestas mejores que el cierre de Betfair ganan, y no menos de lo que decía el cierre, con IC 95 % | 0,3 | **hecha, cumple** (real: 0,2 h): en los cuatro grupos se gana lo que prometía el cierre o algo más (entre +6,5 % y +9,9 %). Con esta vara hacen falta unas cien veces menos apuestas |
| S-29 | **La regla de R-09 en el tenis femenino, en casas españolas.** Unos 2.000 partidos de enero a junio de 2026 con precios con hora que nunca se han mirado. No gasta consultas | El de R-09 | 0,5 | **cumple solo el precio** (real: 0,3 h): en 493 apuestas femeninas, la regla B paga un +4,1 % ± 1,9 más que el cierre de Pinnacle. La ganancia, +8,8 % ± 10,5, no se demuestra. Con los hombres, 1.095 apuestas, +9,3 % ± 6,7: se confirma o no en la [reserva](docs/reserva.md) |
| S-30 | **Qué se mirará el día que se abra la reserva.** Elegir dos o tres reglas como mucho, escritas del todo, y calcular con cuántas apuestas se podría demostrar cada una. No se abre nada | Cada regla elegida tiene al menos un 80 % de posibilidades de demostrarse si la ventaja es la que se ha medido; si no, se dice cuánto falta | 0,3 | **hecha** (real: 0,2 h): dos reglas, en [docs/reserva.md](docs/reserva.md). Casas españolas, por precio (99 % de posibilidades si la ventaja es la medida, 52 % si es la mitad), y la apertura de bet365 con hombres y mujeres, por ganancia (92 % y 32 %) |
| S-31 | **Elegir los ajustes mirando la red que se usa:** la media de las copias, ya calibrada. Las vueltas de entrenamiento y el freno a los pesos se eligieron sin calibrar | Regla de modelo | 0,75 | **descartada** (real: 0,4 h): de siete ajustes solo mejora entrenar 9 vueltas en vez de 6, y en 2022–2023 no se distingue de cero (+1,9 ± 2,8 diezmilésimas). Pasa a S-27 |
| S-32 | **Más copias de la red:** 15 en vez de 5, que solo cuesta tiempo de entrenar | Regla de modelo | 0,3 | **descartada** (real: 0,3 h): 15 copias aciertan lo mismo que 5 (0,0 ± 1,0 diezmilésimas en 2022–2023) |

**Regla de modelo.** Las opciones se eligen con 2019–2021. La elegida tiene que mejorar el log-loss de la red en uso en 2022–2023, con IC 95 % por
torneos que excluya el 0, y otra vez en 2024 – 7 de junio de 2026. Se entrena con las mismas 5 semillas que la red en uso.
Las dos se comparan **ya calibradas**, como se usan: cada una con la calibración del periodo anterior (al elegir, con la del mismo). Sin eso, S-21 parecía una mejora y no lo era.

**Qué es un paso adelante.** Una mejora del modelo o de la estrategia que cumple su criterio en los dos periodos y pasa la búsqueda de fugas; una
comprobación, como S-01, no cuenta. Entonces se integra, se pasan todos los tests,
se actualiza este README y **se sube a GitHub**. Lo que no cumple se anota, se revierte y se queda en local hasta la siguiente subida.

**Los mismos años se han mirado muchas veces.** Por eso se piden dos periodos seguidos, y por eso valen más S-02, S-03 y R-12: usan partidos o precios
que no se han visto. La reserva final sigue cerrada.

**De dónde salen las ideas**

| Fuente | Qué dice | Dónde se usa |
|---|---|---|
| [Whelan, 2025](https://mpra.ub.uni-muenchen.de/126351/) | En una bolsa de apuestas gana más quien pone el precio y espera que quien lo acepta | S-16 |
| [TabReD, 2025](https://arxiv.org/abs/2406.19380) y [Cai y Ye, 2025](https://arxiv.org/abs/2502.20260) | Con datos que cambian con el tiempo, el orden de los mejores modelos cambia: hay que elegir y entrenar pensando en la fecha | S-08 |
| [RisingBALLER, 2024](https://arxiv.org/abs/2410.00943) | Una red de fútbol practica primero adivinando jugadores tapados, y luego predice mejor las estadísticas del partido siguiente | S-12 |
| [Ryan, 2026](https://arxiv.org/abs/2608.01494) | Apostar menos cuando el modelo duda suena bien, pero en bolsa no siempre da más dinero: hay que medirlo | S-07 |
| [Kaunitz y otros, 2017](https://arxiv.org/abs/1710.02824) | Los errores de las casas se ven comparándolas entre sí, y a quien gana le limitan la cuenta | S-13 |
| [Clegg y Cartlidge, 2025](https://arxiv.org/abs/2510.20454) | Su red de grafos acierta el 65,7 %, menos que Pinnacle. La primera versión decía ganar un 3,26 %; el resumen de la última ya no lo dice | Contexto |

De Clegg y Cartlidge se ha leído casi todo; de las demás, el resumen. Cada una se lee entera antes de hacer su tarea.
Las fuentes de S-20 a S-32, y qué demuestra cada una, están en [docs/investigacion.md](docs/investigacion.md).

**Descartado antes de empezar:** transformers, más capas y equipos de redes (M-03, M-14, M-15); TabM y TabICL (R-03); descanso, altitud y pista cubierta (M-04,
M-05); rivales comunes (M-12, K-12). Ya se probaron.

**Cuándo parar la fase 4.** Si en Betfair España no hay dinero y las casas españolas no dejan ventaja, el proyecto se queda como sistema de
predicción y análisis, no como forma de ganar dinero.

La simulación usa partidos ya jugados, así que no hay que esperar. La **confirmación en vivo** de la fase 4 sí tarda
4–7 meses: es lo que cuesta reunir 1.000 apuestas entrando en uno de cada cinco a diez partidos de los unos 17.000
al año (ATP y Challenger) que cubre Kalshi. Hace falta porque el histórico no demuestra que se pudiera apostar a ese precio.

### Fase 7: datos nuevos para la red

En S-27 funcionó juntar mejoras pequeñas. Aquí se busca información que la red aún no ve, no una red más grande. Cada idea se prueba sobre lo que ya
se ha quedado; si no ayuda, se vuelve atrás.

**Resultado:** de once ideas, una se queda: las cuotas pasadas de las jugadoras mejoran la red femenina en los tres periodos (T-05). Ninguna mejora la
masculina en partidos no vistos. Que tantas ideas buenas en otros sitios no sumen nada hace pensar que, con estos datos, esa red está cerca de su tope.

| ID | Tarea | Criterio de aceptación | Horas | Estado |
|---|---|---|---:|---|
| T-01 | **Abandonos antes de jugar.** Quien no se presentó a un partido suele estar tocado, y hoy esos partidos se borran | Mejora en 2019–2021 a la red acumulada, de media y en 4 de 5 semillas | 0,6 | **descartada** (real: 0,5 h, con la preparación): −0,1 ± 2,1 diezmilésimas la mejor de las dos formas |
| T-02 | **Cómo se movió la cuota** en los partidos anteriores de cada jugador, de la apertura al cierre | El de T-01 | 0,6 | **descartada** (real: 0,2 h): −0,7 ± 2,6 diezmilésimas la mejor de las dos formas |
| T-03 | **Hándicap y total de juegos** de los partidos anteriores: si la casa esperaba uno igualado o una paliza | El de T-01 | 0,6 | **descartada** (real: 0,2 h): el total no ayuda (−0,8 ± 2,7 diezmilésimas) y con el hándicap empeora (−4,6 ± 3,7) |
| T-04 | **Practicar adivinando cuotas,** en el ejercicio previo de S-12 | El de T-01 | 0,6 | **descartada** (real: 0,2 h): +1,4 ± 3,4 diezmilésimas, a favor en 3 de 5 semillas; hacían falta 4 |
| T-05 | **Cuotas pasadas en la red femenina,** que hoy no recibe ninguna | Regla de modelo, en partidos femeninos | 1 | **hecha: mejora la red femenina** (real: 1,2 h) en los tres periodos: +9,9 ± 6,9, +9,2 ± 7,6 y +8,0 ± 6,8 diezmilésimas de log-loss. A la masculina no le ayuda, y sigue sin ellas |
| T-06 | **Juntar las que ayuden** y compararlas con la red en uso | Regla de modelo | 1 | **no cumple** (real: 0,4 h): la única que quedaba, T-09, da −1,9 ± 3,4 en 2022–2023. La red masculina se queda como estaba |
| T-07 | **Comprobar que no memoriza** y buscar fugas | No crece la distancia entre partidos vistos y no vistos sin mejorar en los no vistos | 0,6 | **hecha** (real: 0,2 h), para la red femenina de T-05: mejora en los no vistos en los tres periodos y no hay fugas |
| T-08 | **Investigación a fondo,** salga bien o mal lo anterior: repositorios de redes neuronales con muchas estrellas y papers, buscando detalles concretos que sirvan a esta red | Código o paper leído de verdad, no solo el resumen; qué demuestra y si ya se probó aquí. Al menos cinco ideas nuevas, con umbral y horas, en `docs/investigacion.md` | 1 | **hecha** (real: 0,4 h): 8 repositorios y 16 papers nuevos, con el código mirado; salen seis ideas, de T-09 a T-14, en [docs/investigacion.md](docs/investigacion.md#tercera-ronda-redes-con-muchas-estrellas) |
| T-09 | **Aprender de los puntos,** no solo de quién gana: qué parte de los puntos al saque ganó cada uno, que tiene mucho menos azar | El de T-01 | 0,5 | **descartada en T-06** (real: 0,4 h): +1,8 ± 3,1 diezmilésimas en 2019–2021, pero −1,9 ± 3,4 en 2022–2023 |
| T-10 | **Aprender de sus propias predicciones:** mezcla del resultado con lo que decía otra copia que no había visto el partido | El de T-01 | 0,6 | **descartada** (real: 0,6 h): −1,7 ± 2,1 y −3,6 ± 4,1 |
| T-11 | **Muon,** otra forma de ajustar los pesos de la red | El de T-01 | 0,4 | **descartada** (real: 0,2 h): −6,2 ± 6,2 y −21,4 ± 8,5. Empeora |
| T-12 | **Cómo era cada rival pasado:** sacador, buen restador, joven, en forma. Hoy la red solo sabe su Elo | El de T-01 | 0,5 | **descartada** (real: 0,3 h): −6,1 ± 4,2 y −4,8 ± 4,9. Empeora |
| T-13 | **Quitar partidos al azar del historial al entrenar,** para que no pueda aprendérselos de memoria | El de T-01 | 0,4 | **descartada** (real: 0,2 h): −1,7 ± 2,7 y −3,2 ± 4,5 |
| T-14 | **Fijarse mejor en lo reciente** y en la misma superficie al leer el historial | El de T-01 | 0,4 | **descartada** (real: 0,3 h): −1,0 ± 1,6 y −1,3 ± 1,6 |
| T-15 | **Segunda vuelta** de las que se queden cerca, sobre lo que ya se haya quedado | El de T-01 | 0,4 | **descartada** (real: 0,1 h): solo quedaba repetir T-04, +1,0 ± 3,2 y 2 de 5 semillas |
| T-16 | **¿Se nota en las apuestas la red femenina nueva?** Repetir S-02 y S-29 sin cambiar nada | Solo informa: son partidos ya vistos | 0,4 | **hecha** (real: 0,5 h): apuesta menos y a mejor precio (en España, de +4,0 a +5,5 % sobre el cierre), pero la ganancia ahí sigue sin demostrarse: +6,8 % ± 10,6 |

### Fase 8: un producto para clientes

El objetivo es un proyecto profesional con varias formas de ganar dinero, para que no dependa de una sola. Lo que ya funciona es la predicción; que se gane
dinero apostando con ella no está demostrado, así que **las dos primeras vías sirven al cliente aunque la tercera falle.**

| Vía | Qué paga el cliente | Cómo está |
|---|---|---|
| **1. Comparador de cuotas** (se empieza por aquí) | Saber qué casa legal paga más en cada partido: con la misma apuesta, cobra más si acierta | Hecho en local: la mejor casa paga un 3,7 % más que la media (P-01). Para cobrar faltan cuotas que se puedan usar en un producto de pago |
| **2. Suscripción a pronósticos** | Probabilidades, análisis de cada partido y simulador de torneos | La web ya lo hace; faltan los permisos de los datos |
| **3. Avisos de valor** | Avisos cuando una casa paga de más | Solo si sale bien la prueba en papel de Betway (V-04), hacia agosto de 2027 |

| ID | Tarea | Criterio de aceptación | Horas | Estado |
|---|---|---|---:|---|
| P-01 | **Medir cuánto se gana comparando.** Con precios con hora de cinco casas españolas, cuánto más paga la mejor que la media | El escrito en el registro | 0,3 | **cumple** (real: 0,2 h): la mejor casa paga un 3,7 % ± 0,2 más que la media en hombres y un 3,6 % ± 0,3 en mujeres. De cada 100 € apostados a ciegas se pierden unos 5 € en vez de 7 a 10. Ayuda a perder menos, no a ganar. `reports/comparator_report.txt` |
| P-02 | **El comparador en la web.** Se elige un partido, se ven o se escriben las cuotas de cada casa y dice dónde se cobra más y cuánto más | Funciona con cuotas descargadas y también escritas a mano, sin gastar consultas; con tests y visto en pantalla | 0,7 | **hecho** (real: 0,3 h): pantalla «Comparador» de la web, solo en local |
| P-03 | **Historial público.** Cada pronóstico guardado antes del partido y comprobado después, con aciertos y fallos | Ninguna fila se puede cambiar sin que se note, y salen todos, no solo los acertados | 1 | **hecho** (real: 0,6 h): pantalla «Historial» y `history.py`, solo en local. Cuenta el primer pronóstico guardado antes de cada partido, desde el 1 de enero de 2027; hay 36, aún sin jugar. Para que otra persona lo pueda comprobar, `paper/bets.seal.csv` tiene que subirse a GitHub antes de los partidos |
| P-04 | **Permiso de los datos.** Las dos fuentes principales de partidos no dejan cobrar y OddsPapi no deja redistribuir. Pedir permiso por escrito o elegir otra con licencia y su precio | Una fuente de partidos y otra de cuotas que permitan un producto de pago, por escrito | 0,5 | **a la espera del responsable** (real: 0,3 h): condiciones leídas y cuatro borradores en `privado/`, que no se sube. La API de pago de Valuebetennis (89,90 € al mes) permite en [sus condiciones](https://www.valuebetennis.com/cgv.htm) entrenar modelos y vender pronósticos; falta confirmarlo por escrito y saber si trae casas españolas |
| P-05 | **La web para clientes:** usuarios, pagos, condiciones y avisos de juego responsable | Revisada por un abogado antes del primer cliente | 2 | `bloqueada` por P-04; necesita cuentas y pagos del responsable |
| P-06 | **Avisos de valor** para clientes | V-04 cumple precio y ganancia | 0,5 | `bloqueada` por V-04 |
| P-07 | **Mejorar el modelo a la vez,** con datos nuevos y otros deportes: retocar la red ya casi no la mejora | Regla de modelo, o la que se escriba para cada deporte | | `pendiente`. Primero, buscar datos de fútbol con cuotas que se puedan usar |

**Reglas con los clientes**

- **No se promete que ganen.** Lo mejor que hay en casas españolas es el tenis femenino: la cuota sale un 5,5 % ± 2,0 mejor que el cierre de Pinnacle, pero la
  ganancia es +6,8 % ± 10,6, que aún podría ser cero (T-16).
- **Sin comisión de las casas** por llevarles jugadores: a menudo pagan más cuanto más pierde el cliente.
- **Una ventaja se gasta si la usan muchos:** la cuota baja y las casas limitan a quien gana. Antes de vender avisos hay que medir a cuántos sirven.
- **Solo casas con licencia en España,** y solo para mayores de edad.

---

## Cómo se itera

Una iteración es una tarea, de principio a fin:

1. **Elegir** la primera tarea `pendiente` según el orden de la hoja de ruta.
2. **Escribir antes** la hipótesis, la métrica y el umbral en el [registro](docs/registro.md), y guardarlos. No se cambian después de ver el resultado.
3. **Implementar** el cambio mínimo, con tests.
4. **Medir** contra la versión vigente, con los mismos partidos y con IC 95 %.
5. **Sospechar** de toda mejora grande: buscar fugas quitando variables antes de aceptarla.
6. **Decidir:** si cumple el criterio, se integra; si no, se revierte el código. El resultado se anota siempre.
7. **Actualizar** el registro y este README (estado, tareas y horas reales) y hacer commit en `main`. Solo se sube a GitHub cuando hay un
   [paso adelante](#fase-6-seguir-mejorando).

### Reglas

- **Sin fuga de datos.** Cada variable usa solo lo que se sabía antes del partido. Un dato que falta también es
  información: hay que comprobar cuándo se rellenó.
- **Tres zonas de datos:**

  | Periodo | Uso |
  |---|---|
  | 2005–2023 | Desarrollo: entrenar, ajustar y elegir |
  | 2024 – 7 de junio de 2026 | Control. Ya se ha mirado varias veces. También sirve para desarrollar con precios de Kalshi, que empiezan en junio de 2025 |
  | Desde el 8 de junio de 2026 | **Reserva final.** Se abre una vez por puerta. El código la separa solo (`RESERVE_START` en `common.py`) |

- **Log-loss antes que acierto.** El ROI histórico nunca decide por sí solo.
- **Una mejora sin intervalo de confianza no es una mejora.**
- **Los experimentos fallidos se quedan en el registro.**
- **Nunca se apuesta dinero real** desde el código ni durante una iteración.

---

## Registro de experimentos

Cada prueba, con su hipótesis, su umbral escrito antes de medir, el resultado y la decisión, también las que fallaron:
[docs/registro.md](docs/registro.md).

---

## Instalación y uso

Probado con Python 3.15 en Windows, con una GPU NVIDIA RTX 5070. Sin GPU funciona, pero entrenar la red tarda bastante más.

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux/Mac: source .venv/bin/activate
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130   # solo con GPU NVIDIA
pip install -r requirements.txt
```

```bash
python -m predictor.pipeline                     # descargar, calcular y entrenar (unos 45 min con GPU, más la descarga)
python -m predictor.pipeline --backtest --odds   # añade el backtest de torneos y la comparación con cuotas
python -m predictor.data.live                    # pone los datos al día, sin entrenar: úsalo antes de predecir partidos actuales
python -m predictor.pipeline --live              # lo mismo y, después, cierra las apuestas en papel
python -m predictor.pipeline --skip-download     # usa los datos ya descargados
python -m predictor.data.wta                     # solo los partidos femeninos con los que aprenden las redes (≈ 1,5 min)
python -m predictor.model.train_neural --wta     # solo la red de los partidos femeninos (≈ 9 min con GPU)
python -m predictor.pipeline --no-neural         # sin red neuronal: predice la regresión logística
python -m streamlit run app.py                   # interfaz web en http://localhost:8501
python -m predictor.markets.market_analysis      # diagnóstico frente al mercado; con --candidate, cuánto añade otro modelo
python -m predictor.markets.kalshi               # precios de Kalshi: descarga o pone al día; con --check, los comprueba
python -m predictor.betting.clv                  # precio de apertura frente a cierre en Kalshi; la primera vez, con --train (≈ 14 min)
python -m predictor.betting.simulator            # simulación realista en Kalshi: ROI con y sin costes
python -m predictor.betting.resting_orders       # lo mismo, poniendo órdenes y esperando (K-09)
python -m predictor.betting.forward_kalshi       # órdenes en papel en Kalshi con partidos nuevos (V-08); antes que `forward`, porque baja los precios que lee la red
python -m predictor.betting.paper show           # apuestas en papel: ver, añadir (add) y comprobar (verify)
python -m predictor.betting.paper_report         # cierra las apuestas en papel y escribe el informe semanal (≈ 1 min)
python -m predictor.markets.opening              # cuotas de apertura y cierre, 2014-2026, unidas a nuestros partidos; después, repite add_features, add_serve_stats y wta
python -m predictor.betting.early                # ¿se equivoca la casa cuando abre?
python -m predictor.betting.correction           # árboles que corrigen la cuota de apertura (R-03; ≈ 5 min)
python -m predictor.betting.first_hours          # ¿aguanta el precio 15 minutos en cinco casas españolas? (R-09)
python -m predictor.betting.strategy             # la estrategia completa, sobre el papel (R-08; ≈ 5 min)
python -m predictor.betting.bet365               # ¿dura el precio de salida de la bet365 internacional? (R-12)
python -m predictor.betting.overpay              # cuotas de los próximos partidos, avisos y apuntarlos en papel (gasta unas 5 consultas)
python -m predictor.betting.history              # guarda los próximos pronósticos (gasta 1 consulta) y busca quién ganó los anteriores
python -m predictor.betting.women                # la misma estrategia en el tenis femenino (S-02; la primera vez, 10 min con GPU)
python -m predictor.betting.closing              # si comprar más barato que el cierre da dinero (S-28)
python -m predictor.betting.audit                # ¿son de verdad los precios de esa estrategia? (S-01)
python -m predictor.betting.bookmakers           # apuestas simuladas con el precio de cada casa (archivos a mano)
python -m predictor.betting.staking              # cuánto apostar: topes y riesgo de ruina (≈ 1 min)
python -m predictor.model.scores                 # cuánto se desvían los pronósticos de sets y juegos
python -m predictor.model.evaluate               # métricas del README; con --yearly, también año a año
python -m pytest -q                              # tests
python -m ruff check .                           # estilo
```

```bash
# Un partido: quién gana, primer set, sets, hándicap y total de juegos (con --logistic, solo quién gana, con la regresión logística)
python -m predictor.model.predict "Jannik Sinner" "Carlos Alcaraz" --surface Clay --best-of 5

# Apuntar una apuesta en papel, sin dinero, por el primer jugador (con los datos al día: python -m predictor.data.live)
python -m predictor.betting.paper add "Jannik Sinner" "Carlos Alcaraz" --odds 1.85 --where "Casa X" --start "2027-01-05 15:00" --surface Hard

# Un torneo: con un cuadro concreto o con los N mejores por Elo
python -m predictor.model.simulate_tournament --draw draws/ejemplo_16_clay.txt --surface Clay
python -m predictor.model.simulate_tournament --top 32 --surface Grass --best-of 5 --out wimbledon.csv
python -m predictor.model.simulate_tournament --top 32 --without "Jannik Sinner"      # sin los lesionados: el modelo no sabe quién lo está

# Un torneo real del backtest
python -m predictor.model.backtest_tournaments --show "Roland Garros" --year 2025
```

- **Cuadros (`draws/*.txt`):** un jugador por línea en el orden del cuadro, `BYE` para huecos y `#` para
  comentarios. El tamaño debe ser potencia de 2; `--seed-by-elo` lo ordena y completa solo.
- **Nombres:** valen sin tildes y solo con el apellido. Si hay varios, se elige al que más partidos tiene y se avisa.
- **Apuestas en papel:** `paper/bets.db` guarda qué se habría apostado y no se sube a GitHub. Sus huellas, en
  `paper/bets.seal.csv`, sí: una vez subidas, ni rehaciendo el registro entero se podría disimular un cambio.
- **Cuánto apostar:** `paper.py add` calcula la cantidad con un capital ficticio de 100 unidades: un cuarto de Kelly, como mucho
  un 0,25 % del capital por apuesta y un 5 % por día. Si no hay valor, no la apunta. Los topes evitan la ruina, no dan ventaja.
- **Informe semanal:** `python -m predictor.pipeline --live` lo genera al terminar si hay apuestas apuntadas. El cierre es el precio medio de
  Kalshi 5 minutos antes, aunque la apuesta se apuntara en otra casa. Lo que no esté en Kalshi se cierra a mano con
  `python -m predictor.betting.paper settle`. Solo se miran los partidos apuntados: el resto de la reserva final sigue cerrado.
- **Fecha:** `--date AAAA-MM-DD` fija la del partido. Por defecto, una semana después del último torneo de los datos.

---

## Arquitectura

```
data_set → clean_matches → compute_elo → add_features → add_serve_stats → build_model_dataset
                                                              │                    │
                                                              │                    └→ train_best    (logística, referencia)
                                                              └─────────────────────→ train_neural  (red, modelo en uso)
wta  (los mismos pasos con los partidos femeninos)  ────────────────────────────────────┘

models/ + state/  →  predict · simulate_tournament · app · backtest_tournaments · compare_odds
```

```
app.py             abre la web
predictor/         el código, una carpeta por función
  data/            descargar y preparar los datos
  model/           entrenar, predecir y medir
  markets/         precios de casas y mercados
  betting/         apuestas simuladas y en papel
  visual/          la red dibujada mientras trabaja
  web/             la interfaz, un archivo por pantalla; `style.py` lleva el aspecto
  common.py        rutas, configuración y funciones compartidas: entrenamiento y predicción usan el mismo código
  pipeline.py      ejecuta los pasos en orden
docs/estilo/       medidas y criterios de aspecto de la web, sacados de linear.app
reports/           los informes con los resultados
tests/             tests del cálculo, del mercado y de fugas de datos
draws/  docs/      cuadros de ejemplo e imágenes
```

En `docs/` están el registro, las tareas hechas, la investigación y las explicaciones largas; en `reports/`, los informes que escribe cada programa.
En tu ordenador se crean además `data/` (datos y tablas), `odds/`, `models/`, `state/`, `paper/` y `external/`. No se suben a GitHub, salvo las huellas de `paper/`.

| Carpeta de `predictor/` | Archivo | Función |
|---|---|---|
| `data/` | `data_set.py`, `tennismylife.py` | Partidos (también Futures), jugadores y rankings desde 2000, hasta junio de 2026 |
| | `live.py` | Lo mismo hasta hoy, en `data/live/` y, los femeninos, en `data/live_wta/`: es lo que usan la web, `predict` y el simulador. No cambia las tablas con las que se mide |
| | `clean_matches.py` | Limpieza, documentada en `reports/cleaning_report_matches.txt` |
| | `compute_elo.py` | Elo general y por superficie; `--tune` ajusta los parámetros con 2005–2021 |
| | `add_features.py`, `add_serve_stats.py` | Forma, descanso, cansancio, cara a cara, saque y resto |
| | `market_level.py` | Cómo han visto las casas a cada jugador en sus partidos anteriores (R-07) |
| | `build_model_dataset.py` | Diferencias entre jugadores y división por fechas, con la reserva final aparte |
| | `wta.py`, `wta_live.py` | Partidos femeninos, en su propia carpeta (`data/wta/`), y los que se han jugado desde junio de 2026 (S-19) |
| `model/` | `neural.py`, `train_neural.py` | Red con secuencias: definición, entrenamiento, calibración y comparación |
| | `scores.py` | Primer set, sets, hándicap y total de juegos a partir del marcador que aprende la red, y cuánto se desvían (M-13) |
| | `train_best.py`, `train_baseline.py` | Regresión logística y árboles, la referencia que hay que superar, y cuánto aporta cada grupo de variables |
| | `predict.py`, `simulate_tournament.py` | Predecir un partido o un torneo |
| | `evaluate.py` | Evaluación única: control, frente a la casa, año a año y candidatos. Protege la reserva final |
| | `backtest_tournaments.py` | Validación con torneos reales |
| `markets/` | `kalshi.py` | Precios de Kalshi minuto a minuto hasta el inicio, emparejados con nuestros partidos |
| | `oddspapi.py` | Cuotas con hora de Pinnacle y cinco casas españolas (hace falta una clave gratuita en `.env`) |
| | `upcoming.py` | Cuotas de los próximos partidos, casa por casa, para la pantalla «Cuotas». Gasta del cupo de 250 consultas al mes |
| | `compare_odds.py`, `market_analysis.py` | Modelo frente a la casa, combinación modelo + cuota en dos etapas y ROI por tipo de apuesta |
| `betting/` | `bookmakers.py` | Con el precio de bet365, la mejor cuota y Betfair Exchange |
| | `spain.py` | En bwin España: ganador y primer set (V-05), primeros precios y mercados secundarios (V-06) |
| | `best_price.py` | Al mejor precio de cinco casas españolas (V-07) |
| | `history.py` | Historial de pronósticos: los guarda antes del partido, busca el resultado y cuenta aciertos y fallos (P-03). Lo usa la pantalla «Historial» |
| | `comparator.py` | En qué casa se cobra más con la misma apuesta, y cuánto se gana comparando (P-01). Lo usa la pantalla «Comparador» |
| | `correction.py` | Árboles que corrigen la cuota de apertura según el partido (R-03) |
| | `early.py` | Red + cuota cuando la casa abre (R-02, R-04 y R-05) |
| | `first_hours.py` | Si el precio de las primeras horas aguanta en cinco casas españolas (R-09) |
| | `forward.py` | Prueba en papel con partidos nuevos en Betway y las demás casas españolas, con la regla y las redes fijadas antes de empezar (V-04) |
| | `forward_kalshi.py` | Lo mismo con órdenes en espera en Kalshi, solo para saber si la ventaja existe (V-08) |
| | `strategy.py` | La estrategia completa: señal, valor mínimo y cantidad (R-08) |
| | `bet365.py` | Si dura el precio de salida de la bet365 internacional (R-12) |
| | `women.py` | La misma estrategia, sin cambios, en el tenis femenino (S-02) |
| | `closing.py` | Si comprar más barato que el cierre acaba dando dinero (S-28) |
| | `audit.py` | Busca errores en las cuotas de apertura y repite la estrategia sin ellos (S-01) |
| | `overpay.py` | Qué casa paga de más en los próximos partidos (regla de R-05). Avisa y lo apunta en papel (S-03) |
| | `clv.py` | Precio de apertura frente al de cierre en Kalshi y CLV de entrar pronto |
| | `simulator.py`, `resting_orders.py` | En Kalshi, con comisión, diferencial, retraso y límites, o poniendo un precio más barato y esperando |
| | `staking.py` | Cuánto apostar en papel (un cuarto de Kelly con topes) y simulación del riesgo de ruina |
| | `paper.py`, `paper_report.py` | Registro de apuestas en papel, solo para añadir, y su informe por semanas |
| `visual/` | `python -m predictor.visual` | La red en partidos reales: imagen, página y pantalla «La red en vivo» de la web |
| | `neuralt/` | La misma red dentro de neuralT: descarga, compilación, nuestros cambios y paso de los partidos |

Nada de este proyecto puede apostar dinero: `betting/` solo simula y apunta en papel.

**Cómo es la red.** Una GRU con atención resume los últimos 96 partidos de cada jugador. Ese resumen se une a su
estado actual y se compara con el del rival. Es la media de cinco redes, y P(A gana) = 1 − P(B gana) por construcción.
Aprende de partidos masculinos y femeninos a la vez, con una señal que dice de qué circuito es cada uno, y termina con dos
pasadas solo por los masculinos (`neural_final`, la que usa la web). `neural_wta` es igual, pero esas dos pasadas son solo por
los femeninos, y conoce además las cuotas pasadas de cada jugadora (T-05), que a la masculina no le ayudan. Por ahora únicamente se usa
en la pantalla «Cuotas».

**Cómo se dibuja.** `predictor/visual/` pinta lo que la red calcula de verdad en una imagen, en una página que se puede girar
([docs/red_neuronal.html](docs/red_neuronal.html), descárgala y ábrela en el navegador), en la pantalla «La red en vivo» y dentro de
neuralT, un programa que deja apagar neuronas y ver qué cambia. Se explica en [docs/visual.md](docs/visual.md).

**Limitaciones conocidas**

- El modelo no lee noticias: no sabe quién está lesionado, operado o de baja. Solo ve los días que lleva sin jugar. En
  «Torneo» se proponen como bajas los que llevan 90 días o más, y se pueden quitar o añadir a mano.
- Desde junio de 2026 el ranking ATP de cada jugador es el de su último partido: a quien lleva meses sin jugar no se le
  descuentan los puntos que ha perdido. Influye poco: a Sinner, pasar del n.º 1 al 10 le quita 1,5 puntos ante Alcaraz.
- OddsPapi se deja a ratos casas sin contestar, sin avisar (R-11: 18 partidos con cuota de bet365 y, 16 segundos después, 1). La pantalla «Cuotas»
  recuerda cada precio 3 horas, lo marca con un asterisco y no avisa con él.
- La web predice con los partidos hasta hoy (Elo, historial), pero no se entrena ni se mide con los posteriores a junio de
  2026: son la reserva final. Predice algo peor que con los datos completos: falta el marcador de las previas de
  Challenger (D-01) y de los Futures (M-06), y no se sabe la superficie de las sedes nuevas de Futures.
- Todos los partidos de un torneo comparten la fecha de inicio, así que el descanso se mide entre torneos.
  Usar el día real no mejora la red (M-04).
- La simulación no acumula cansancio entre rondas.
- La red no se explica por factores. La web muestra el desglose de la regresión logística como orientación.
- PyTorch 2.14 con Python 3.15 en Windows falla al cerrar el programa después de entrenar. `train_neural.py` lo evita.

---

## Datos, licencias y riesgos

| Fuente | Uso | Situación (29-12-2026) |
|---|---|---|
| [Espejo de los datos de Jeff Sackmann](https://github.com/Aneeshers/tennis-sackmann-archive) | Partidos (también Futures y WTA), jugadores y rankings (en uso) | Copia fija del 25 de junio de 2026; el repositorio original devuelve 404. Licencia CC BY-NC-SA 4.0, **no comercial** |
| [TennisMyLife](https://stats.tennismylife.org/tennis-match-database) | Partidos desde junio de 2026, con `live.py` (D-01) | ATP y Challenger al día, con la fecha real de cada partido. Sin previas de Challenger y sin 25 torneos Challenger de 2024–2025. **Solo uso personal, educativo o de investigación, y sin redistribuir**: por eso `data/` no se sube a GitHub |
| [TennisMyLife, WTA](https://stats.tennismylife.org/tennis-match-database) | Partidos del circuito WTA desde junio de 2026, con `live.py` (S-19) | Con saque y con los mismos identificadores que Sackmann. Mismas condiciones que la anterior |
| [Tennis History Data](https://github.com/sumeetamin/tennis-history-data) | WTA 125, ITF y previas de la WTA desde junio de 2026, con `live.py` (S-19) | Son datos de **Valuebetennis**, con licencia CC BY 4.0 (hay que citarlo). Solo el marcador: ni ronda ni saque. Le faltan partidos entre junio y septiembre. Trae cuotas, que no se usan |
| [Kaggle: dissfya](https://www.kaggle.com/datasets/dissfya/atp-tennis-2000-2023daily-pull) | Una cuota por partido del circuito principal (en uso) | Hasta el 1 de noviembre de 2026, sin hora. Son las de bet365, sin los partidos con retirada (comprobado en K-07) |
| [OddsPapi](https://oddspapi.io/en/docs) | Cuotas con hora de unas 370 casas, 11 de ellas en versión española (V-02) | Histórico desde enero de 2026. [Sus condiciones](https://oddspapi.io/us/legal/terms) prohíben revender y redistribuir los datos; de guardarlos para uso propio no dicen nada. Necesita una clave personal, en `.env`, que no se sube |
| [Tennis-Data](http://www.tennis-data.co.uk/alldata.php) | Cuotas de bet365, Pinnacle, Betfair Exchange y la mejor del mercado (K-07) | Circuito principal, 2022–2026, sin hora. La web pide que no entren programas: se descarga a mano y no se sube a GitHub |
| [Kaggle: dissfya, WTA](https://www.kaggle.com/datasets/dissfya/wta-tennis-2007-2023-daily-update) | Cuotas WTA, solo para la prueba de K-06 | Hasta el 30 de agosto de 2026, sin hora ni casa. No hace falta para usar el proyecto |
| [Kalshi](https://docs.kalshi.com/getting_started/quick_start_market_data) | Precios con hora (K-01) y ganadores de las previas de Challenger y de los Futures | En uso. Datos públicos sin cuenta. `python -m predictor.markets.kalshi` los pone al día |

**Por qué Kalshi.** Es un mercado de predicción con precios de compra y venta fechados, y conserva el histórico:

| Partidos cerrados | Hasta el 7 de junio de 2026 | Después (reserva) |
|---|---:|---:|
| ATP, desde junio de 2025 | 3.311 | más de 1.900 |
| Challenger, desde enero de 2026 | 5.167 | más de 6.100 |

- El 99,1 % de los partidos tiene precio de compra y de venta antes de empezar, con un diferencial mediano de 1 centavo en
  ATP y 2 en Challenger. Antes de empezar se negocian de mediana unos 12.000 contratos en ATP y 1.400 en Challenger.
- La descarga completa tarda unos 45 minutos; ponerla al día, uno o dos.
- **No es gratis operar ahí.** La API confirma una comisión cuadrática; según fuentes secundarias, es de 0,07 × P × (1 − P) por contrato. Con el
  diferencial, el coste ronda el 5 % en un partido igualado y el 2–3 % con un favorito al 80 %.
- **En España no se puede contar con él.** En mayo de 2026 el Ministerio de Consumo abrió expediente a Kalshi por operar sin licencia de
  juego y [ordenó bloquear su web](https://www.dsca.gob.es/comunicacion/notas-prensa/consumo-abre-expediente-sancionador-plataformas-polymarket-kalshi-ordena)
  hasta que se resuelva. A 28-12-2026 no consta aquí ninguna resolución. Se usa solo como precio de referencia, y falta leer sus
  condiciones de uso de datos.

**Riesgos**

- **Licencias.** El código es [MIT](LICENSE); eso no cubre los datos, que tienen sus propias condiciones. Las dos fuentes de partidos excluyen el uso comercial. Antes de monetizar el proyecto o usarlo con
  dinero real hay que aclarar los permisos o contratar una fuente con licencia.
- **Límites de las casas.** Pueden restringir a quien gana. Le ocurrió a los autores de
  [Kaunitz et al. (2017)](https://arxiv.org/abs/1710.02824) a las pocas semanas de apostar con dinero real.
- **Dónde apostar.** La mejor pista está en Kalshi, que no tiene licencia en España. Que funcione en un operador autorizado está por
  demostrar: habría que medir allí precios, margen y límites. Primero se termina el modelo.
- **Sobreajuste.** Es el riesgo principal: con suficientes pruebas, alguna estrategia parecerá rentable por azar.

Las probabilidades son estimaciones estadísticas, no consejos de apuesta. Apostar puede causar pérdidas y
adicción: solo mayores de edad, con operadores autorizados en su país y con dinero que se puedan permitir perder.
