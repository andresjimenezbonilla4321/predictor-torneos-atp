# Predictor ATP

Sistema de predicción de partidos ATP y Challenger, construido como los proyectos profesionales de apuestas
deportivas: un modelo propio, una combinación con el precio del mercado y un control estricto que decide si
hay ventaja real.

**Objetivo:** encontrar una ventaja demostrable sobre las cuotas, o descartarla con datos.
**Hoy todavía no la hay en un sitio donde se pueda usar.** La red ya acierta casi igual que la casa (0,0019 ± 0,0032 de distancia) y le
añade algo a la cuota (R-02). Sobre el papel, con los precios de salida de bet365, habría ganado un **+19,4 % ± 6,4** sin contar
los precios que parecen un error (S-01), y la misma regla repite en el tenis femenino, que nunca se había mirado: **+20,8 % ± 6,6** (S-02).
Pero nadie ha comprobado que esos precios se pudieran coger, y en cinco casas españolas la ganancia **no se demuestra**: +3,5 % ± 15,3 (R-09).

**La otra pista:** en Kalshi, poner una orden algo más barata y esperar, en vez de aceptar el precio que haya (K-09).
Con precios de 2026, 932 compras simuladas dan un **+7,2 % ± 5,9**, y compran un 1,3 % ± 1,3 más barato que el cierre. Sin la red, la
ganancia desaparece. **Todavía no está confirmado:** cumple por poco y con precios que ya se habían usado en otras pruebas. Falta
repetirlo con la reserva final. Además, la web de Kalshi está bloqueada en España, así que allí solo sirve para investigar
([riesgos](#datos-licencias-y-riesgos)).

**Cabe poco dinero.** Esa simulación compra como mucho 100 contratos por jugador (unos 38 $ de mediana). Con un tope de 500, la ventaja en el
precio baja a +0,2 % ± 1,6 y con 2.000 es negativa. La reserva final tendría unas 1.250 compras: si la ventaja real es del 1,3 %, la
demostraría unas 6 de cada 10 veces.

| Estado | 30-12-2026 |
|---|---|
| Modelo en uso | Red neuronal que lee los últimos 96 partidos de cada jugador, incluidos los Futures, aprende también de partidos WTA y de cómo queda el marcador, y sabe cómo han visto las casas a cada jugador en sus partidos anteriores (`neural.py`) |
| Fase actual | **Fase 6: seguir mejorando** y buscar dónde se podría usar legalmente en España. La puerta 2 no se supera y la 3 está pendiente de confirmar: no hay ventaja demostrada en un sitio donde se pueda usar |
| Siguiente tarea | S-17, de la [fase 6](#fase-6-seguir-mejorando): ordenar el README, repasar que no se sube nada que no se deba y subirlo a GitHub. Después S-03 |
| Trabajo pendiente | La fase 6 (11,4 horas) y tres tareas de la 4: V-01, en enero de 2027, V-03 y V-04. La reserva final sigue cerrada; la confirmación en vivo cuesta 4–7 meses |
| Dinero real | No. Solo simulación hasta superar la puerta 3 |

![Animación de la red neuronal prediciendo un partido entre Alcaraz y Sinner con los datos hasta diciembre de 2026: lee los últimos partidos de cada jugador y la señal avanza de neurona en neurona hasta la probabilidad final](docs/red_neuronal.webp)

*La red en un partido como si se jugara el 29-12-2026, con los datos hasta ese día. Sinner no juega desde Wimbledon y Alcaraz es el
favorito, con un 59 %. Es una probabilidad, no una certeza.* [Cómo está hecha la animación](#cómo-está-hecha-la-animación).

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
| **Red neuronal con secuencias** | **66,2 %** | **0,6091** |

La red mejora a la logística en 0,0099 ± 0,0016, tanto en el circuito principal como en Challenger.

| Frente a la casa (5.891 partidos con cuota) | Acierto | Log-loss | Distancia con la casa |
|---|---:|---:|---:|
| **Casa de apuestas** (sin su margen, método de Shin) | **68,8 %** | **0,5855** | |
| **Red neuronal** | 68,3 % | 0,5874 | 0,0019 |
| Regresión logística | 67,3 % | 0,5982 | 0,0127 |
| Modelo anterior (noviembre de 2026) | 66,9 % | 0,6011 | 0,0156 |

- **Año a año (2015–2023):** entrenando cada vez solo con los años anteriores, la red gana a la logística en los nueve
  años: 0,6000 frente a 0,6085 en 68.242 partidos, una mejora de 0,0085 ± 0,0010.
- **Calibración:** cuando la red da entre un 70 y un 75 % al favorito, gana el 71,0 % de las veces.
- **Torneos:** en 678 torneos reales, el log-loss del campeón es 2,719, frente a 2,810 con solo Elo.
- **Apuestas simuladas:** ROI de −1,3 % ± 4,5. Con el modelo de noviembre era de −8,4 % ± 4,5.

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

Validación 2022–2023 (17.157 partidos), entrenando hasta 2021 y ajustando la configuración con 2019–2021:

| Modelo | Qué ve | Log-loss |
|---|---|---:|
| Modelo anterior (logística sin rondas previas) | Resumen de cada jugador | 0,6249 |
| Red neuronal simple | Resumen de cada jugador | 0,6222 |
| Regresión logística | Resumen de cada jugador | 0,6219 |
| XGBoost | Resumen de cada jugador | 0,6218 |
| LightGBM | Resumen de cada jugador | 0,6217 |
| Red con secuencias (GRU con atención) | Resumen y últimos 24 partidos | 0,6154 |
| La misma, más grande | Resumen y últimos 96 partidos | 0,6143 |
| La misma, con los Futures en el historial | Resumen y últimos 96 partidos | 0,6116 |
| La misma, aprendiendo también de la WTA | Resumen y últimos 96 partidos | 0,6110 |

Son cifras del experimento, sin calibrar. Los modelos integrados dan hoy 0,6174 (logística) y **0,6089** (red, que ahora aprende además el marcador y sabe cómo ven las casas a cada jugador).

La ventaja no viene de usar una red, sino de **leer los partidos uno a uno**: contra quién, en qué superficie,
con qué margen y hace cuánto. Al promediar todos los modelos, el mejor peso para los demás fue cero.

Leer 96 partidos en vez de 24 mejora otro poco; con 144 o 192, ya no. Tampoco ayudan un transformer, el perfil de cada
rival pasado ni un vector propio para cada jugador, que aprende de memoria y empeora mucho (M-03).

Lo que más ha ayudado después no es otra red, sino **más historial**: unos 420.000 partidos de Futures (M15 y M25), donde
empieza casi todo el mundo. Solo sirven para conocer a los jugadores: no se predicen ni se evalúan. La mejora está en
Challenger; en el circuito principal, donde todos tienen ya muchos partidos, no cambia nada (M-06).

Y **más ejemplos**: la red aprende también de unos 105.000 partidos femeninos (72.000 en esta validación) y al final se afina solo con los masculinos. La
mejora es pequeña (0,0006 ± 0,0005), pero sale en los ocho años medidos y sí llega al circuito principal (K-06).

Después, **enseñarle más de cada partido**: mientras entrena predice también quién gana el primer set, los sets, los juegos y la
diferencia de juegos. Un 7-6 7-6 y un 6-0 6-0 dejan de ser lo mismo. La mejora es pequeña (0,00047 ± 0,00044 en 23.134 partidos de 2024 –
junio de 2026), pero sale en todos los periodos (M-10). Esos pronósticos
se enseñan en la web y cuadran con lo que pasa de verdad (M-13, `reports/scores_report.txt`, 2024 – junio de 2026):

| Al mejor de 3 (21.067 partidos) | Previsto | Real |
|---|---|---|
| El favorito gana el primer set (también al mejor de 5) | 62,9 % | 62,5 % |
| Hay tercer set | 35,8 % | 35,5 % |
| Más de 22,5 juegos | 43,9 % | 43,9 % |
| El favorito gana 2–0 | 44,8 % | 44,9 % |
| El favorito gana por 4 juegos o más | 48,8 % | 48,8 % |

Al mejor de 5 hay solo 1.203 partidos y la red se queda algo corta: prevé más de 3 sets en el 52,6 % y ocurre en el 56,2 %. Puede ser casualidad.

Lo último ha sido **contarle cómo ven las casas a cada jugador**: cuánto más fuerte o más débil que su Elo lo han puesto las cuotas de sus
partidos anteriores, nunca la del partido que predice. Mejora 0,00091 ± 0,00043 en 2022–2023 y 0,00102 ± 0,00046 en 2024 – junio de 2026
(R-07). Para los partidos de hoy, ese dato se completa con los precios públicos de Kalshi.

**Una fuga de datos descartada.** La primera versión parecía aún mejor porque veía qué jugadores no tenían
altura registrada. Ese dato se rellenó años después y delata a quien tuvo éxito: cuando solo uno de los dos la
tiene, gana el 73,6 % de las veces, y su Elo decía 66,6 %. La versión actual no puede ver esos huecos.

**Otra corregida.** En las fases de grupos (ATP Finals, Next Gen, ATP Cup) los datos no dicen en qué orden se jugó, y a
veces se usaba un partido posterior del grupo. Ahora los partidos de una misma ronda se tratan como simultáneos. Afectaba
al 0,7 % de los partidos evaluados y el log-loss total sube 0,0001. `tests/test_leakage.py` vigila todo el cálculo.

---

## Diagnóstico frente al mercado

**1. La cuota ya contiene casi todo lo que sabe el modelo.** Peso de cada uno al combinarlos (IC 95 %):

| 2024 – junio 2026 (5.891 partidos) | Peso |
|---|---:|
| Cuota | 0,62 ± 0,21 |
| Red neuronal | 0,42 ± 0,22 |

La combinación ajustada en 2022–2023 mejora a la cuota en 0,0012 ± 0,0011: por poco, y en partidos que ya se han mirado muchas veces. La
prueba buena es R-02, con 39.000 partidos de 2022 – junio de 2026, también Challenger: la red mejora a la cuota de cierre en 0,0014 ± 0,0006 y
a la de apertura en 0,0042 ± 0,0010. **La red sabe algo que la cuota no**, sobre todo cuando la casa acaba de abrir.

Lo que sigue en este apartado y los números de Kalshi se midieron con redes anteriores.

K-03 lo examinó mejor, reajustando cada año solo con los anteriores: 0,0006 ± 0,0007 en 10.660 partidos de 2022 – junio de
2026. Es positiva los cinco años (en 2023, casi nada), así que puede que la red sepa algo, pero **no está demostrado**. Con un efecto así harían falta
unos 32.000 partidos para confirmarlo, así que hay que agrandarlo, no solo esperar. **Este es el número que hay que mover.**

Con la red de K-06 subía a 0,00081 ± 0,00076, justo por encima del límite. No cuenta como victoria: no era la prueba fijada de
antemano y esos partidos ya se han mirado varias veces. Haría falta verlo en partidos nuevos. En WTA, donde la prueba sí se fijó
antes, la mejora no está demostrada: 0,0006 ± 0,0012 en 9.832 partidos.

En Challenger la red ha avanzado más. Frente a los precios de Kalshi cinco minutos antes de empezar (3.156 partidos de 2026), la
distancia bajó de 0,0085 a 0,0030 ± 0,0047 con la red de K-06, y la red pesa 0,37 ± 0,27 junto al precio.
Pero al ajustar los pesos solo con los meses anteriores, la mejora (0,0006 ± 0,0008) tampoco está demostrada.

Tampoco hay ningún tipo de partido donde la mejora esté demostrada (K-04, con la red anterior). Lo más cercano son los partidos con algún jugador
fuera del top 100 o que viene de la previa, justo donde más ayuda conocer los Futures.

**2. No está demostrado que se apueste mejor que sin modelo.** En esos mismos partidos, la red de hoy pierde un 1,3 % ± 4,5 y apostar
siempre al favorito de la casa, un 3,3 % ± 1,7: la diferencia no se distingue del azar. Apostar a todos pierde un 6,5 % ± 2,2.

**3. El precio importa tanto como el modelo.** El margen medio de estas cuotas es del 5,2 % y no se reparte por igual: la
casa carga más a los no favoritos. Por eso se quita con el método de Shin y no en proporción (K-02). En 2022–2023, las
cuotas de 5 a 10 perdieron un 29 % y las de más de 10, un 56 %; desde 2024, un 18 % y un 20 %.

Esas cuotas son las de **bet365**. Con otros precios (K-07, `reports/bookmakers_report.txt`), en 2024 – junio de 2026 y devolviendo las
apuestas de los partidos con retirada:

| Precio | Margen | Sin modelo | Red | Cuota + red |
|---|---:|---:|---:|---:|
| bet365 | 5,2 % | −6,5 % ± 1,5 | −1,2 % ± 4,8 | +7,9 % ± 6,5 (970 apuestas) |
| Mejor cuota del mercado | 1,3 % | −2,0 % ± 1,8 | +2,3 % ± 3,9 | +3,2 % ± 3,6 |
| Betfair Exchange, con un 5 % de comisión supuesta (desde agosto de 2025) | 2,7 % | −3,3 % ± 4,1 | −0,4 % ± 8,3 | +2,9 % ± 8,0 |

Elegir la mejor cuota quita casi toda la pérdida, pero **ninguna ganancia está demostrada**: la de bet365 no cumple el umbral de K-07, porque compra un 4 % peor que Pinnacle. Y frente a Pinnacle, la casa con menos margen, los
precios pagados siguen siendo algo malos (entre −0,5 % y −2,6 % en estos dos precios). La mejor cuota incluye casas que pueden no operar en España.

**4. Demostrar una ventaja exige muchas apuestas.** Con cuota 1,90, IC del 95 % y potencia del 80 %:

| ROI real | Apuestas necesarias |
|---:|---:|
| 5 % | ≈ 2.800 |
| 3 % | ≈ 7.800 |
| 2 % | ≈ 17.600 |

Por eso la métrica principal en vivo será el **CLV** (si la cuota tomada era mejor que la de cierre), que da señal
con menos apuestas. Y por eso interesa Challenger, que tiene muchos más partidos.

**5. Entrar pronto es la mejor pista, pero aún no es dinero** (K-05, `reports/clv_report.txt`). En 5.538 partidos de Kalshi, de junio de
2025 a junio de 2026:

- El precio de apertura es peor que el de cierre: 0,0053 ± 0,0028 de log-loss.
- La red anticipa el movimiento: por cada punto que prevé, el precio se mueve 1,10 ± 0,25. Con la red barajada, nada.
- Apostando a la apertura cuando la red ve margen, el CLV es del **+5,2 % ± 3,8** con diferencial y comisión (623 apuestas).

En contra: la mitad de las apuestas no tiene CLV positivo, y sin las 10 mejores la media baja a +1,8 %. Varias de esas aperturas son
precios erróneos que duran minutos. Pagando el precio de 15 minutos después queda en +0,8 % ± 2,2, y a los 30 minutos ya es
negativo. Además, en el 51 % de las apuestas nadie negoció un solo contrato a ese precio.

El simulador realista (B-04, `reports/simulator_report.txt`) añade los costes uno a uno. Por dólar invertido:

| Simulación | Apuestas | CLV | ROI |
|---|---:|---:|---:|
| Sin costes | 584 | +8,4 % ± 1,8 | +16,5 % ± 6,0 |
| Con diferencial y comisión | 584 | +3,1 % ± 1,7 | +10,7 % ± 5,7 |
| Con retraso y orden con límite | 479 | +3,3 % ± 1,6 | +11,5 % ± 6,4 |
| Solo lo que se negoció de verdad | 262 | +2,5 % ± 2,4 | +18,5 % ± 13,1 |
| **Y con partidos que no se juegan** | **262** | **+2,2 % ± 2,3** | **+17,8 % ± 12,6** |

El ROI es mucho mayor que el CLV, y esa parte (14 puntos) puede ser suerte: cinco apuestas suman el 35 % de la ganancia. El freno
principal es que se negocia poco: la apuesta mediana es de 12 $.

**6. Esperar con una orden sale mejor que aceptar el precio** (K-09, `reports/resting_orders_report.txt`). En la apertura se pone una orden 6
centavos por debajo del cierre estimado y se retira 5 minutos antes de empezar. Solo cuenta como comprado lo que después se negoció más
barato que nuestro precio. Prueba con 2026; el margen se eligió con 2025:

| Órdenes en espera | Compras | CLV | ROI |
|---|---:|---:|---:|
| **Con la red y con partidos que no se juegan** | **932** | **+1,3 % ± 1,3** | **+7,2 % ± 5,9** |
| Retirando la orden una hora antes | 796 | +1,2 % ± 1,5 | +10,9 % ± 7,0 |
| Con la comisión completa en ATP | 932 | +0,3 % ± 1,4 | +6,3 % ± 6,1 |
| Control: solo el precio, sin la red | 955 | −1,0 % ± 1,7 | +0,5 % ± 6,4 |

Con todo el periodo son 1.098 compras, CLV +1,5 % ± 1,1 y ROI +6,3 % ± 5,5. Con la red anterior salía casi lo mismo. Son los números que pide la puerta 3, pero no se da por
superada: parte de esos datos sirvió para elegir el margen, y los precios son los de K-05 y B-04.

La misma idea en otros mercados de Kalshi (K-10) compra un 8,4 % ± 1,3 más barato que el cierre en el **primer set** y un 4,3 % ± 2,0 en
el **hándicap de juegos**. En el total de juegos no se demuestra ganancia. Ahí la red no hace falta, basta el precio del propio mercado, y
casi no hay dinero: unos 12.400 $ invertidos en cuatro meses y medio entre los dos.

---

## Hoja de ruta

Cada fase termina en una puerta. **Si no se supera, no se pasa a la siguiente.**

| Fase | Qué se construye | Puerta de salida | Horas | Estado |
|---|---|---|---:|---|
| **0. Base fiable** | Datos vivos, evaluación única, integración continua | Datos de la última semana y un comando que reproduce todas las métricas | 1,5 | En curso |
| **1. Modelo** | Red neuronal y rondas previas; quedan mejoras | Distancia con la casa menor de 0,010 | 6 | **Superada** (0,003 en 2022–2023; 0,002 en 2024–2026) |
| **2. Mercado** | Precios con hora y combinación en dos etapas | Cuota + modelo supera a la cuota sola, con IC 95 % que excluya el 0 | 6 | **No superada** en el circuito principal (K-03), ni por segmentos (K-04), ni en WTA (K-06), ni con mejores precios (K-07, K-11), ni en el primer set (K-08). Con el precio de apertura de Kalshi sí mejora (K-05) |
| **3. Simulación** | Apuestas en papel, CLV y tamaño de apuesta | 1.000 apuestas simuladas con precios históricos de Kalshi anteriores al partido, restando comisión y diferencial: CLV medio positivo con IC 95 % que excluya el 0 y ROI no negativo | 1,5 | **Pendiente de confirmar** (K-09): 1.098 compras, CLV +1,5 % ± 1,1, ROI +6,3 % ± 5,5, pero sobre precios ya usados. Aceptando el precio que haya, no se supera (B-04) |
| **4. Confirmación y decisión** | Prueba en vivo (4–7 meses), búsqueda de un operador con licencia en España (margen, límites a quien gana y precios) e informe final con riesgos | La toma el responsable del proyecto. Ningún script apuesta dinero | | |

**Orden:** D-02, D-01, D-03, D-04, D-05, K-01, M-03, M-04, M-05, M-06, K-02, K-03, K-04, K-05, B-04, K-06, M-07, B-01, B-02, B-03, K-07, M-08, M-09, K-08, K-09, K-10, M-10, K-11, V-02, V-05, M-11, M-12, K-12, V-06, M-13, M-14, M-15, M-16, M-17, R-01, R-02, R-03, R-04, R-05, R-06, R-07, R-08, R-09, R-10, R-11, V-07, S-01, R-12, S-02, S-19, S-03, S-04, S-05, S-06, S-07, S-08, S-09, S-10, S-11, S-12, S-13, S-14, S-15, S-16, S-17, S-18, V-01, V-03, V-04.
Las tareas marcadas como bloqueadas por una puerta también se hacen en este orden, porque son solo simulación.

**Cuándo parar.** Si diez experimentos seguidos de la fase 2 no mejoran a la cuota, se da por descartada la ventaja
en ese mercado. Quedarían dos salidas: probar otro (sets y juegos; WTA ya se probó en K-06) o convertir el proyecto en una herramienta
de análisis y simulación de torneos, donde ya funciona.

---

## Tareas y horas

Las horas son de trabajo del agente (programar, ejecutar y medir), no de una persona. Son estimaciones: cada
iteración anota el tiempo real para corregirlas. **Total pendiente: 12,4 horas** (11,4 de la fase 6 y 1 de V-01 y V-03), más la espera de la confirmación en vivo.

Estados: `pendiente`, `en curso`, `aceptada`, `descartada`, `bloqueada`.

### Fase 0: base fiable (1,5 h)

| ID | Tarea | Criterio de aceptación | Horas | Estado |
|---|---|---|---:|---|
| D-01 | Pasar a TennisMyLife. Copia local ya descargada en `data/raw/tennismylife/` (171 archivos, 99 MB). Usa otros identificadores de jugador y no trae las previas de Challenger | ≥ 99 % de jugadores emparejados, ≥ 99 % de ganadores iguales en 2024 – junio 2026 y sin empeorar el log-loss | 0,5 | **parcial** (real: 0,3 h). Cumple los dos primeros criterios, no el tercero: queda como opción `--live`. Kalshi ya aporta quién ganó esas previas (K-01) y la pérdida baja de 0,0031 a 0,0014. Entrenar la red sin marcadores no quita el resto (M-03b) |
| D-02 | `evaluate.py`: evaluación año a año (2015–2023) y comparación por pares con IC 95 % | Reproduce las cifras de este README y no abre la reserva sin una opción explícita | 0,25 | **aceptada** (real: 0,1 h) |
| D-03 | `market_analysis.py`: reproducir el diagnóstico frente al mercado | Coincide con las cifras de este README | 0,25 | **aceptada** (real: 0,1 h) |
| D-04 | GitHub Actions (tests y estilo), versiones fijadas y licencia del código | Pasa desde una instalación limpia | 0,25 | **aceptada** (real: 0,1 h). La primera ejecución en GitHub será al subir los commits |
| D-05 | Ampliar el test de fuga de datos al Elo y al historial (la red ya lo tiene) | Falla si se introduce una fuga a propósito | 0,25 | **aceptada** (real: 0,2 h) |

### Fase 1: mejoras del modelo (6 h)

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

### Fase 2: mercado (6 h)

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

### Fase 3: simulación (1,5 h)

| ID | Tarea | Criterio de aceptación | Horas | Estado |
|---|---|---|---:|---|
| B-01 | Registro de apuestas en papel que solo admite añadir: hora, precio, probabilidad y versión del modelo | Ninguna fila se puede modificar después | 0,5 | **aceptada** (real: 0,1 h): cualquier cambio se detecta |
| B-02 | CLV frente al cierre sin margen e informe semanal | Se genera solo | 0,25 | **aceptada** (real: 0,1 h): busca solo el cierre y el resultado |
| B-03 | Kelly fraccionado (máximo ¼) con topes por apuesta y por día | Riesgo de ruina simulado inferior al 1 % | 0,25 | **aceptada** (real: 0,1 h): como mucho un 0,25 % del capital por apuesta y un 5 % por día |
| B-04 | Simulador realista: comisión, diferencial, retraso, límites y retiradas | ROI con y sin costes en el mismo informe | 0,5 | **aceptada** (real: 0,1 h). Con él, la puerta 3 no se supera |

### Fase 4: dónde y con qué dinero

| ID | Tarea | Criterio de aceptación | Horas | Estado |
|---|---|---|---:|---|
| V-01 | Medir en enero de 2027, con el Open de Australia, cuánto dinero hay en el tenis de Betfair España, la bolsa de apuestas a la que se accede desde aquí | Al menos 100 € a cada lado, 3 horas antes de empezar, en la mitad de los partidos ATP mirados (mínimo 30) | 0,5 | `pendiente`. Primer vistazo el 28-12-2026: un solo partido, una exhibición en juego, con entre 1 € y 45 € por cuota |
| V-02 | Buscar cómo guardar cuotas con hora de casas con licencia en España: ganador, sets, juegos y Challenger | Una fuente permitida, con el coste escrito. Si pide cuenta o pago, lo decide el responsable | 0,5 | **aceptada** (real: 0,4 h). [OddsPapi](https://oddspapi.io/en/docs), gratis: 250 consultas al mes, y el histórico no gasta cupo. Hay histórico en 2026 y no en las dos semanas de 2025 probadas. En una muestra de 32 partidos, bwin España está en 31; Pinnacle, en 2 de 16 en enero y 16 de 16 en mayo (de febrero a abril, 7 de 9 mirados); Codere, en 3; de bet365, Betfair y 888sport en versión española no salió nada. Con cuota actual sí hay siete casas españolas en un partido de la United Cup: bet365, bwin, Codere, 888sport, LeoVegas, Paf y Winamax. El 98 % de los partidos se empareja con los del proyecto |
| V-05 | Probar la red contra bwin España con los partidos de enero al 7 de junio de 2026, ATP y Challenger: ganador y primer set. Pinnacle, sin su margen, sirve de referencia | ROI positivo con el precio de bwin España e IC 95 % por torneos, corregido por los mercados probados, que excluya el 0. La hipótesis se escribe en el registro antes de descargar las cuotas | 1,0 | **descartada** (real: 0,8 h, más 3 de descarga): ninguna de las cuatro pruebas da ganancia (`reports/spain_report.txt`). bwin se queda un 7,9 % en el ganador y un 8,8 % en el primer set, y lo que elige la red se paga un 9 % por debajo de lo justo |
| V-06 | Otras puertas en bwin España: los primeros precios, «gana al menos un set» y juegos del primer set | Los de V-05, corregidos para tres pruebas | 0,25 | **descartada** (real: 0,2 h): ninguna de las tres da ganancia demostrada |
| V-07 | El mejor precio entre cinco casas con licencia en España (bwin, Betway, LeoVegas, Winamax y Codere) frente a lo justo según Pinnacle | Los de V-05, corregidos para dos pruebas, y que aguante sin los precios que parecen un error | 0,5 | **descartada** (real: 0,3 h, más 11 de descarga): 1.776 apuestas al ganador, ROI −0,2 % ± 6,1 (`reports/best_price_report.txt`) |
| V-03 | Repetir K-09 en la reserva final, una sola vez y sin cambiar nada | El escrito en el registro | 0,5 | `pendiente`. No se abre hasta terminar V-01 y con permiso del responsable. La red con la que se escribió la regla se guarda en `models/antes_de_R-07/`, solo en el ordenador del proyecto |
| V-04 | Apuestas en papel con precios reales de donde se pueda usar | 1.000 apuestas, CLV positivo con IC 95 % que excluya el 0 | | `pendiente` (4–7 meses) |

### Fase 5: camino a la rentabilidad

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

### Fase 6: seguir mejorando

Quedan **11,4 horas** estimadas de trabajo autónomo. Van en orden de lo que más puede cambiar las cosas: primero saber si la ganancia de R-08 es de verdad,
después empezar a guardar pruebas reales y después mejorar la red.

| ID | Tarea | Criterio de aceptación | Horas | Estado |
|---|---|---|---:|---|
| S-01 | **Auditar las cuotas de apertura.** ¿La ganancia de R-08 sale de precios de verdad o de errores del archivo: jugadores cambiados de lado, cifras mal copiadas, cuotas imposibles? Se compara la apertura de bet365 con las otras tres casas y con su propio cierre | Se escribe antes qué es sospechoso. Sin esas apuestas, el ROI de R-08 sigue por encima de 0 con IC 95 % en 2022–2023 y en 2024–2026 | 0,5 | **aceptada** (real: 0,2 h): la ganancia aguanta sin los precios raros, +19,4 % ± 6,4: `reports/audit_report.txt` |
| R-12 | **¿Dura el precio de salida de bet365?** La regla de R-08 con precios con hora de la bet365 internacional | El escrito en el registro | 0,25 | `en curso`: regla escrita; descargando los precios |
| S-02 | **La misma regla en el tenis femenino.** El archivo trae unos 66.000 partidos femeninos de 2014 a 2026 con la apertura de bet365, que nunca se han mirado. Es la prueba más limpia que queda de R-08, y además otro mercado | R-08 sin cambiar nada, con una red que no haya visto ese año: ROI, con y sin retiradas, por encima de 0 con IC 95 % en 2022–2023 y en 2024–2026 | 1 | **aceptada** (real: 0,4 h): +25,9 % ± 11,8 y +20,8 % ± 6,6 sin precios raros, en partidos nunca mirados: `reports/women_report.txt`. Ya está en la web (S-19) |
| S-19 | **Llevar S-02 a la web.** Los avisos de «Cuotas» también para partidos femeninos. Los datos femeninos acaban en junio de 2026: hace falta una fuente gratis que llegue hasta hoy, con licencia que lo permita, y una red femenina lista para predecir | Los datos llegan hasta la última semana jugada y coinciden con los de siempre en los partidos que tienen los dos. La pantalla enseña partidos femeninos con su aviso, y dice hasta qué fecha llegan los datos | 1 | **hecho** (real: 0,3 h): datos femeninos hasta esta semana, red propia y pantalla probada con cuotas reales de la United Cup |
| S-03 | **Apuntar solos los avisos.** Cada aviso de la pantalla «Cuotas» entra en el registro de papel (B-01), y su cierre y resultado se buscan después. Hoy hay 0 predicciones guardadas antes de un partido | Un aviso de prueba recorre todo el camino, no se apunta dos veces y no se puede cambiar sin que se note | 0,75 | `pendiente` |
| S-04 | **Cuándo gastar las 250 consultas del mes.** Con los precios con hora de 2026, a qué horas conviene mirar para ver más avisos a tiempo | Un horario que vea más avisos que mirar siempre a la misma hora, con IC 95 % que excluya el 0 | 0,5 | `pendiente` |
| S-05 | **Aprender también de la cuota de cierre.** Hoy la red aprende de quién ganó: un 1 o un 0 con mucho azar. El cierre dice cuánto favorito era cada uno. Se entrena con una mezcla de los dos, solo en partidos pasados | Regla de modelo | 1,25 | `pendiente` |
| S-06 | **La red entera, mirando el precio.** Parte de la cuota de apertura y aprende solo cuánto se equivoca, leyendo los 96 partidos. En R-03 solo veía datos resumidos | Mejora a la mezcla de R-02 en log-loss, con la regla de modelo | 1,25 | `pendiente` |
| S-07 | **Cuánto duda la red.** Si sus cinco copias no se ponen de acuerdo, ¿se equivoca más? Si es así, se acerca a la cuota o se apuesta menos | Mejor log-loss de cuota + red, o más ROI con el mismo dinero, con la regla de modelo | 0,5 | `pendiente` |
| S-08 | **Dar más peso a los partidos recientes** al entrenar, y probar cada cuánto conviene entrenarla otra vez | Regla de modelo | 0,5 | `pendiente` |
| S-09 | **Media de pesos** (EMA y SWA) durante el entrenamiento: una red más estable por el mismo precio | Regla de modelo | 0,5 | `pendiente` |
| S-10 | **Cómo entró cada jugador en el torneo:** previa, invitación, repescado o ranking protegido, que delata a quien vuelve de una lesión. El dato ya está en las tablas; antes se comprueba que no se rellenó después | Regla de modelo | 0,5 | `pendiente` |
| S-11 | **Un repaso final por circuito:** una copia afinada con ATP y otra con Challenger, en vez de una para los dos | Regla de modelo, en cada circuito | 0,5 | `pendiente` |
| S-12 | **Ejercicio previo sin resultado.** Antes de aprender quién gana, la red practica adivinando partidos tapados del historial, con los 700.000 disponibles, Futures incluidos | Regla de modelo | 1 | `pendiente` |
| S-13 | **La casa lenta.** Cuando Pinnacle mueve su precio, ¿qué casa española tarda más en seguirla? Se entra en la que aún no se ha movido | ROI y precio frente al cierre de Pinnacle por encima de 0, con IC 95 % corregido por casas | 0,5 | `pendiente` |
| S-14 | **Dos señales a la vez:** valor frente a las demás casas (R-05) y cierre estimado a favor (R-04) | Más extremo bajo del ROI que R-08 en 2022–2023, y se confirma en 2024–2026 | 0,4 | `pendiente` |
| S-15 | **El campeón del torneo.** El simulador frente al precio de campeón de Kalshi, un mercado con menos ojos encima. Solo para investigar | Simulador + precio mejora al precio solo, con IC 95 % por torneos que excluya el 0 | 0,75 | `pendiente` |
| S-16 | **A qué precio poner la orden.** En Kalshi, cuánto por debajo y hasta cuándo esperar según el partido, para que no compren solo cuando uno se equivoca (sigue a K-09) | Mejor CLV que K-09 en los mismos partidos, con IC 95 % que excluya el 0 | 0,5 | `pendiente` |
| S-17 | **Dejarlo listo para publicar.** README más corto, con el registro en su propio archivo, y repaso de que no se sube ninguna clave ni dato ajeno. **Se hace antes del primer push**, le toque o no | Tests y estilo pasan en un clon nuevo; nada privado en ningún commit pendiente | 0,75 | `pendiente` |
| S-18 | **Investigación a fondo.** Leer papers de redes neuronales con éxito y proyectos parecidos, y sacar ideas nuevas. **Se hace cuando fallen cuatro tareas seguidas o no quede ninguna**, dos veces como mucho | `docs/investigacion.md` con al menos 15 fuentes leídas, qué demuestra cada una y si aquí se puede probar; y cinco tareas nuevas o más, con umbral y horas | 1 | `pendiente` |

**Regla de modelo.** Las opciones se eligen con 2019–2021. La elegida tiene que mejorar el log-loss de la red en uso en 2022–2023, con IC 95 % por
torneos que excluya el 0, y otra vez en 2024 – 7 de junio de 2026. Se entrena con las mismas 5 semillas que la red en uso.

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
| [Clegg y Cartlidge, 2025](https://arxiv.org/abs/2510.20454) | Su red de grafos acierta el 65,7 %, menos que Pinnacle. Dice ganar un 3,26 % en 1.903 apuestas elegidas | Contexto |

De Clegg y Cartlidge se ha leído casi todo; de las demás, el resumen. Cada una se lee entera antes de hacer su tarea.

**Descartado antes de empezar:** transformers, más capas y equipos de redes (M-03, M-14, M-15); TabM y TabICL (R-03); descanso, altitud y pista cubierta (M-04,
M-05); rivales comunes (M-12, K-12). Ya se probaron.

**Cuándo parar la fase 4.** Si en Betfair España no hay dinero y las casas españolas no dejan ventaja, el proyecto se queda como sistema de
predicción y análisis, no como forma de ganar dinero.

La simulación usa partidos ya jugados, así que no hay que esperar. La **confirmación en vivo** de la fase 4 sí tarda
4–7 meses: es lo que cuesta reunir 1.000 apuestas entrando en uno de cada cinco a diez partidos de los unos 17.000
al año (ATP y Challenger) que cubre Kalshi. Hace falta porque el histórico no demuestra que se pudiera apostar a ese precio.

---

## Cómo se itera

Una iteración es una tarea, de principio a fin:

1. **Elegir** la primera tarea `pendiente` según el orden de la hoja de ruta.
2. **Escribir antes** la hipótesis, la métrica y el umbral en el registro. No se cambian después de ver el resultado.
3. **Implementar** el cambio mínimo, con tests.
4. **Medir** contra la versión vigente, con los mismos partidos y con IC 95 %.
5. **Sospechar** de toda mejora grande: buscar fugas quitando variables antes de aceptarla.
6. **Decidir:** si cumple el criterio, se integra; si no, se revierte el código. El resultado se anota siempre.
7. **Actualizar** este README (estado, tareas, horas reales y registro) y hacer commit en `main`. Solo se sube a GitHub cuando hay un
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

Resultados en log-loss. "Mejora" es positiva si el cambio es mejor.

| Fecha | ID | Cambio | Medido en | Resultado | Decisión |
|---|---|---|---|---|---|
| 12-11-2026 | H-01 | Margen de victoria en el Elo y parámetros ajustados | 2005–2021 | 0,6196 → 0,6165 | Aceptado |
| 12-11-2026 | H-02 | Puntos ATP, tendencia del Elo y Elo × circuito principal | 2022–2023 | 0,6276 → 0,6256 | Aceptado |
| 12-11-2026 | H-03 | Más peso a los partidos recientes (logística) | 2022–2023 | 0,6259 → 0,6249 | Aceptado |
| 12-11-2026 | H-04 | Árboles más grandes y peso por recencia en árboles | 2022–2023 | Sin mejora | Descartado |
| 12-11-2026 | H-05 | Calibración propia para torneos | 2024 – jun. 2026 | +0,0001 ± 0,007 | Descartado |
| 12-11-2026 | H-06 | Mezclar modelo y cuota con un peso fijo | 2022–2023 | Peso óptimo del modelo: 0 | Descartado |
| 28-12-2026 | M-01 | El Elo y el historial aprenden de las rondas previas | Año a año, 2010–2023 | Mejora 0,0039 ± 0,0006; positiva en 13 de 14 años | Aceptado |
| 28-12-2026 | M-02a | XGBoost y LightGBM frente a la logística | 2022–2023 | Mejora 0,0001 ± 0,0008 y 0,0002 ± 0,0008 | Descartado |
| 28-12-2026 | M-02b | Red neuronal simple frente a la logística | 2022–2023 | Mejora −0,0003 ± 0,0011 | Descartado |
| 28-12-2026 | M-02c | Red con secuencias frente a la logística | 2022–2023 | Mejora 0,0061 ± 0,0015 | Aceptado |
| 28-12-2026 | M-02d | Confirmación de M-02c | 2024 – jun. 2026 | Mejora 0,0071 ± 0,0014 | Confirmado |
| 28-12-2026 | M-02e | Red con altura y mano de cada jugador | 2022–2023 | Mejora falsa por fuga de datos | Descartado |
| 28-12-2026 | X-01 | Tipo de entrada (previa, invitado, repescado) | 2022–2023 | Mejora 0,0001 ± 0,0005 una vez incluidas las previas | Descartado |
| 28-12-2026 | X-02 | Red combinada con la cuota | 2024 – jun. 2026 | Mejora 0,0002 ± 0,0004 | No concluyente; sigue en K-03 |
| 28-12-2026 | D-02 | Hipótesis: una sola herramienta reproduce las cifras publicadas y la red gana a la logística también año a año. Umbral: mismas cifras hasta el cuarto decimal, reserva cerrada por defecto | 2015–2023 y control | Año a año, mejora 0,0065 ± 0,0008; positiva en 9 de 9 años. Las cifras de los modelos coinciden | Aceptado |
| 28-12-2026 | D-02 | Errores encontrados en la comparación con la casa: un Challenger emparejado con una cuota de la reserva y empates de cuota contados como fallo o acierto según el orden | 2024 – jun. 2026 | Casa: 69,0 % → 68,8 % y 0,5855 → 0,5859. La distancia con la red apenas cambia (0,0066 → 0,0065) | Corregido |
| 28-12-2026 | D-01 | Hipótesis: TennisMyLife puede continuar los datos sin romper el historial. Umbral: ≥ 99 % de jugadores emparejados, ≥ 99 % de ganadores iguales en 2024 – junio 2026 y log-loss sin empeorar (IC 95 %) | 2024 – jun. 2026 | Jugadores 99,5–99,7 %, ganadores 99,99 %. Log-loss: 0,0031 ± 0,0014 peor, todo por las previas de Challenger que faltan (con ellas, +0,0001 ± 0,0005) | No cumple; queda como opción `--live` |
| 28-12-2026 | D-01 | Rellenar esas previas solo con quién ganó, como las daría Kalshi, y un marcador neutro | 2024 – jun. 2026 | Pérdida de 0,0014 ± 0,0009: recupera algo más de la mitad | Se retoma en K-01 y M-03 |
| 28-12-2026 | D-03 | Hipótesis: el diagnóstico frente al mercado se puede reproducir con un comando. Umbral: mismas conclusiones y mismas cifras al redondeo publicado, salvo lo que cambien los 10 partidos recuperados en D-02 | 2022 – jun. 2026 | Coincide todo menos una cifra: apostar al favorito pierde un 3,3 %, no un 3,6 %. Se contaban como favorito los partidos con cuotas iguales | Aceptado, cifra corregida |
| 28-12-2026 | D-04 | Hipótesis: el código funciona fuera de este ordenador. Umbral: tests y estilo pasan en un clon nuevo, con un entorno nuevo, versiones fijadas y sin datos | Clon limpio | 51 tests y estilo pasan en Windows, en un entorno nuevo, sin datos ni GPU. Las 52 dependencias existen también para Linux | Aceptado; falta verlo correr en GitHub |
| 28-12-2026 | D-05 | Hipótesis: ninguna variable del Elo, el historial o el saque usa el propio partido ni partidos posteriores. Umbral: al cambiar el resultado de un partido no cambia nada de ese partido ni de los anteriores, y el test falla con cada fuga introducida a propósito | Partidos ficticios y reales | El test detecta las 11 fugas introducidas a propósito. Además apareció una real en las fases de grupos (266 de 40.291 partidos): sin ella, el log-loss de la red pasa de 0,5649 a 0,5767 en esos partidos de validación, y el total, de 0,6152 a 0,6153 | Aceptado, fuga corregida |
| 28-12-2026 | K-01 | Hipótesis: los precios de Kalshi sirven para simular apuestas en ATP y Challenger. Umbral: ≥ 95 % de sus partidos jugados antes de la reserva encontrados en nuestros datos y ≥ 90 % con precio de compra y de venta antes de empezar. La hora de inicio se contrasta con la duración oficial del partido | Jun. 2025 – 7 jun. 2026 | 8.270 partidos: 95,4 % encontrados, 99,99 % con el mismo ganador y 99,1 % con precio previo. El inicio es posterior al real en el 0,1 %. En los mismos partidos, Kalshi supera a la red en 0,0063 ± 0,0058 (ATP) y 0,0112 ± 0,0057 (Challenger) | Aceptado |
| 28-12-2026 | K-01 | Trampa evitada: la hora prevista que da cada mercado no es la del inicio; muchos partidos ya han terminado a esa hora | Muestra de 500 partidos | El precio elegido acierta igual 4 horas antes que 5 minutos antes: no hay información del partido en juego | Se usa la hora de la ficha del partido |
| 28-12-2026 | M-03a | Hipótesis: la red mejora con más historial (48 o 96 partidos), un transformer, más tamaño, el perfil de cada rival pasado o una atención que mire al rival de hoy. Se elige una sola variante con 2019–2021 y se decide con ella. Umbral: mejora de log-loss con IC 95 % que excluya el 0 | 2022–2023 | Elegida entre 24 variantes: 96 partidos y red más grande. Mejora 0,0014 ± 0,0009, con las cinco semillas a favor | Aceptado |
| 28-12-2026 | M-03a | Confirmación, y cuánto añade a la cuota | 2024 – jun. 2026 | Mejora 0,0018 ± 0,0007, positiva los tres años y en los dos circuitos. Cuota + red frente a cuota sola: 0,0007 ± 0,0006 (antes 0,0002 ± 0,0004) | Confirmado |
| 28-12-2026 | M-03a | Búsqueda de fugas: sin estadísticas de saque en el historial, 96 partidos siguen mejorando a 24 | 2022–2023 | Mejora 0,0009 ± 0,0008. Que a un partido le falten estadísticas no anticipa nada del futuro (0,010 ± 0,013) | Sin fuga |
| 28-12-2026 | M-03b | Hipótesis: ocultar marcador y estadísticas de parte de los partidos al entrenar reduce la pérdida de `--live`. Umbral: con las previas de Challenger sin marcador, mejora con IC 95 % que excluya el 0; con los datos completos, no empeora más de 0,0002 | 2022–2023 | Sin marcador, mejora 0,0001 ± 0,0003; con los datos completos, empeora 0,0003 ± 0,0002 | Descartado |
| 28-12-2026 | M-04 | Hipótesis: el cansancio real predice algo que la red no ve. Con el día real de cada partido (TennisMyLife) y los minutos jugados se calculan descanso, minutos recientes y desgaste en el propio torneo, para la red y para el historial. Se elige una sola variante con 2019–2021 y se decide con ella. Umbral: mejora de log-loss con IC 95 % que excluya el 0 | 2022–2023 | Empeora 0,0002 ± 0,0003; con la cuota, 0,0001 ± 0,0001 peor. Los días son fiables (98 % con un margen de un día) | Descartado |
| 28-12-2026 | M-04 | Por qué no ayuda: quien ha jugado 90 minutos más que su rival en los últimos tres días gana el 42,1 % de las veces | 2019–2023 | La red ya decía 42,7 %: diferencia de −0,6 ± 0,8 puntos | La red ya lo tiene en cuenta |
| 28-12-2026 | M-05 | Hipótesis: las condiciones de la pista cambian quién gana. Se añaden pista cubierta, altitud de la sede y velocidad de la pista (puntos ganados al saque en ediciones y rondas anteriores del torneo, descontando a los jugadores), en el partido y en cada partido pasado. Se elige una sola variante con 2019–2021 y se decide con ella. Umbral: mejora de log-loss con IC 95 % que excluya el 0 | 2022–2023 | Mejora 0,0005 ± 0,0007 (0,0008 ± 0,0006 en 2019–2021, donde se eligió); con la cuota, 0,0003 ± 0,0003 | Descartado |
| 28-12-2026 | M-05 | Dónde ayuda. La velocidad estimada anticipa bien la de cada torneo (correlación de 0,80) | 2022–2023 | Circuito principal 0,0011 ± 0,0010; Challenger 0,0003 ± 0,0009 | Solo una pista: ese grupo no se eligió antes de mirar |
| 28-12-2026 | M-06 | Diagnóstico: la red infravalora a quien tiene poco historial. Con menos de 30 partidos gana el 34,5 % de las veces y la red dice 28,9 % (+5,6 ± 1,6 puntos). Tras más de 240 días de parón ocurre lo contrario (−6,2 ± 5,7) | 2019–2021 | Afecta al 15 % y al 1 % de los partidos | Se intenta corregir |
| 28-12-2026 | M-06 | Hipótesis: esos jugadores se predicen mejor si el historial incluye los torneos Futures (M15 y M25), si el Elo inicial depende del ranking o si la red ve cuánto hace que volvieron. Los Futures solo son historial: no se entrena ni se evalúa con ellos. Se elige una sola variante con 2019–2021 y se decide con ella. Umbral: mejora de log-loss con IC 95 % que excluya el 0 en todos los partidos, sin empeorar en los de jugadores con menos de 30 partidos o que vuelven tras 120 días | 2022–2023 | Con Futures, mejora 0,0031 ± 0,0014 (0,0059 ± 0,0016 en 2019–2021, donde se eligió). Con menos de 30 partidos, 0,0107 ± 0,0069; tras 120 días, −0,0001 ± 0,0144. Junto a la cuota, 0,0001 ± 0,0002 | Aceptado: Futures. Descartados el Elo inicial por ranking y las variables de regreso |
| 28-12-2026 | M-06 | Búsqueda de fugas: Futures retrasados 8 días, y Futures solo en el Elo y no en las secuencias | 2022–2023 | Mejoras de 0,0031 ± 0,0014 y 0,0026 ± 0,0011: no depende de fechas dudosas | Sin fuga |
| 28-12-2026 | M-06 | Confirmación | 2024 – jun. 2026 | Mejora 0,0039 ± 0,0012. Challenger 0,0057 ± 0,0017; circuito principal −0,0005 ± 0,0008. Año a año, 2015–2023: 0,0043 ± 0,0008, positiva los nueve años | Confirmado, pero no acerca a la casa en el circuito principal |
| 28-12-2026 | M-06 | En vivo, los Futures recientes salen de Kalshi, sin marcador | 2024 – jun. 2026 | Pérdida de 0,0006 ± 0,0003; sin ellos sería de 0,0053 ± 0,0013 | Añadidos a `--live` |
| 28-12-2026 | K-02 | Hipótesis: la casa carga más margen a los no favoritos, así que quitarlo con potencia o Shin da mejores probabilidades que repartirlo en proporción. Se elige el método con 2005–2021 y se decide con ese. Umbral: mejora del log-loss de la casa con IC 95 % que excluya el 0 en 2022 – junio de 2026 y positiva en al menos 4 de esos 5 años. El promedio del periodo ya se había visto en D-03; el desglose por años, no | 2022 – jun. 2026 | Shin mejora 0,0007 ± 0,0005 en 11.503 partidos y en los 5 años (en 2025, casi nada). En 2005–2021, donde se eligió: 0,0010 ± 0,0004 y 15 de 17 años; potencia, 0,0008 ± 0,0007 y 13 de 17 | Aceptado: Shin en todas las comparaciones. La casa queda 0,0004 más lejos en 2024 – jun. 2026 |
| 28-12-2026 | K-03 | Hipótesis: la red sabe algo que la cuota no recoge. Cada año se predice con la red y los pesos ajustados solo con los años anteriores, y los pesos se frenan hacia «solo la cuota». La forma de combinar se elige con 2016–2021 y se prueba una vez. Umbral: mejora de log-loss frente a la cuota sola (también reajustada), con IC 95 % por torneos que excluya el 0. Los dos tramos ya se habían mirado por separado y con pesos fijos en D-03. Además, sin decidir con ello: lo mismo con precios de Kalshi | 2022 – jun. 2026, circuito principal | Mejora 0,0006 ± 0,0007 en 10.660 partidos, positiva los 5 años (en 2023, casi nada); pesos: cuota 0,75, red 0,26. En 2016–2021, donde se eligió, 0,0009 ± 0,0005 y positiva los 6 años | Descartado |
| 28-12-2026 | K-03 | Sensibilidad, vista después de decidir. Sin freno: 0,0005 ± 0,0008. Con más freno: 0,00055 ± 0,00053 | 2022 – jun. 2026, circuito principal | Con otro freno habría pasado por muy poco | No cuenta: se elegiría después de mirar |
| 28-12-2026 | K-03 | Lo mismo con el precio de Kalshi 5 minutos antes, ajustando cada mes con los anteriores | 2025 – jun. 2026 | ATP: 0,0008 ± 0,0007 (2.328 partidos). Challenger: 0,0006 ± 0,0009 (2.780) | Solo una pista: no se fijó antes como prueba |
| 28-12-2026 | K-04 | Hipótesis: el precio es menos fiable donde hay menos atención o donde la red ve algo que casi nadie mira. Cinco segmentos, fijados antes de medir. Con la cuota de la casa: (1) ATP 250; (2) algún jugador fuera del top 100; (3) un jugador viene de la previa y el otro no. Con Kalshi, 5 minutos antes: (4) primera ronda de Challenger (R32); (5) poco negociado, menos de 12.000 contratos en ATP o 1.400 en Challenger. Misma combinación que K-03, con pesos propios de cada segmento ajustados solo con el pasado. Umbral: mejora sobre el precio solo con IC 99 % por torneos (95 % corregido por cinco pruebas) que excluya el 0 | 2022 – jun. 2026 (Kalshi, desde julio de 2025) | Mejora ± IC 99 %: (1) 0,0001 ± 0,0013, 4.024 partidos; (2) 0,0012 ± 0,0013, 3.891; (3) 0,0015 ± 0,0018, 2.575; (4) 0,0007 ± 0,0012, 1.422; (5) 0,0004 ± 0,0007, 2.202 | Descartados los cinco. (2) y (3) solo pasarían sin corregir por hacer cinco pruebas: son una pista para datos nuevos |
| 28-12-2026 | K-05 | Hipótesis: el precio de apertura es peor que el de cierre y la red anticipa hacia dónde se moverá. Apertura: primer minuto con 5 centavos o menos entre compra y venta, al menos 1 hora antes de empezar y con el partido anterior de ambos jugadores ya terminado (inicio + 4 horas). Cierre: punto medio 5 minutos antes. Cada mes se estima el cierre con el precio de apertura y la red, ajustando solo con los meses anteriores. Se apuesta 1 unidad si el cierre estimado supera lo que se paga: precio de compra un minuto después más comisión, entre 10 y 90 centavos. Umbral: CLV medio (cierre / pagado − 1), ya con diferencial y comisión, positivo y con IC 95 % por torneos que excluya el 0 | Kalshi, ATP y Challenger, jul. 2025 – 7 jun. 2026 | CLV +4,7 % ± 3,5 y ROI +10,0 % ± 7,3 en 672 apuestas; mediana del CLV, 0,0 %. Apostando a todo, sin modelo: −8,0 % ± 0,3 | Cumple el umbral. Integrado en `clv.py` |
| 28-12-2026 | K-05 | Comprobaciones, vistas después. ¿Hay fuga? ¿Se podían tomar esos precios? | Las mismas apuestas | Sin señal de fuga: el movimiento previsto se cumple igual en primera ronda (0,96 ± 0,31) y con más de 48 horas desde el último partido (1,05 ± 0,29). CLV pagando 15 min después: +0,8 % ± 2,0; 30 min después: −1,6 % ± 1,4; tras 60 min de precio estable: +1,8 % ± 1,8 (160 apuestas); sin las 10 mejores: +1,6 % ± 1,3 | La red anticipa el movimiento; que se pueda ganar con ello no está demostrado |
| 28-12-2026 | B-04 | Hipótesis: la pista de K-05 aguanta en condiciones realistas. Reglas, fijadas antes de ejecutar: se mira cada 5 minutos; la orden entra 1 minuto después con precio límite, el máximo al que el cierre estimado aún cubre la comisión; está abierta 30 minutos; solo se compran los contratos que de verdad se negociaron en ese rato a un precio aceptable, 100 como máximo; los partidos que no se juegan se liquidan como hizo Kalshi. Métrica: CLV y ROI por dólar invertido, con IC 95 % por torneos. Umbral: el de la puerta 3 (CLV positivo con IC que excluya el 0, ROI no negativo y 1.000 apuestas) | Kalshi, ATP y Challenger, jul. 2025 – 7 jun. 2026 | 280 apuestas y 6.751 $ invertidos: CLV +2,0 % ± 2,1, ROI +14,0 % ± 11,3. Sin costes: +8,0 % ± 1,7 y +13,6 % ± 5,9 (630 apuestas) | Simulador aceptado. Puerta 3 no superada: faltan apuestas y el CLV no excluye el 0 |
| 28-12-2026 | B-04 | Sensibilidad, vista después: mirar cada 1–30 minutos y dejar la orden abierta 10–180 | Las mismas reglas | De 141 a 667 apuestas; CLV entre −0,3 % ± 0,9 y +2,3 % ± 2,4; ROI entre +3,7 % ± 6,6 y +15,4 % ± 11,6. Dando el mismo peso a cada apuesta: CLV +6,2 % ± 5,1 | No cuenta. Con más tiempo hay más apuestas, pero desaparece el CLV |
| 28-12-2026 | K-06 | Hipótesis: con partidos WTA (incluidos los ITF como historial) la red aprende de más ejemplos y hay otro mercado donde probarla. Variantes (juntos con un indicador de circuito; juntos y afinado final en ATP; WTA por separado), elegidas con 2019–2021 entrenando hasta 2018. Dos decisiones: (a) la red de ATP cambia si mejora a la vigente en 2022–2023 con IC 95 % que excluya el 0; (b) K-03 repetido en el circuito principal WTA: la misma combinación y el mismo freno, con red y pesos ajustados cada año solo con los anteriores (desde 2019). Umbral de (b): mejora sobre la cuota sola, también reajustada, con IC 95 % por torneos que excluya el 0 | (a) 2022–2023; (b) WTA, 2022 – jun. 2026 | Elegida en ambos casos: juntos y afinado final. (a) Mejora 0,0006 ± 0,0005 en 17.157 partidos (0,0013 ± 0,0005 en 2019–2021, donde se eligió). (b) 0,0006 ± 0,0012 en 9.832 partidos, positiva 2 de 5 años; pesos: cuota 0,69, red 0,39 | (a) Aceptado: cambia la red de ATP. (b) Descartado |
| 28-12-2026 | K-06 | Confirmación de (a), año a año | 2024 – jun. 2026 | Mejora 0,0008 ± 0,0005 en 23.134 partidos; positiva en los ocho años de 2019 a 2026 | Confirmado |
| 28-12-2026 | K-06 | K-03 en ATP con la red nueva, visto después de decidir | 2022 – jun. 2026, circuito principal | Mejora sobre la cuota: 0,00081 ± 0,00076 (con la red anterior, 0,00057 ± 0,00071 con la misma historia, desde 2019) | No cuenta: no se fijó antes y esos partidos ya estaban vistos. Pista para datos nuevos |
| 28-12-2026 | K-06 | Kalshi con la red nueva, mismas reglas que K-05 y B-04 | Jul. 2025 – 7 jun. 2026 | K-05: CLV +5,1 % ± 3,8 (643 apuestas). B-04: 271 apuestas, CLV +2,0 % ± 2,2, ROI +15,9 % ± 11,7 | Sin cambios: puerta 3 no superada |
| 28-12-2026 | M-07 | Hipótesis: si cada punto se juega con una probabilidad fija para quien saca, basta la probabilidad de ganar que da la red y un nivel de saque esperado para calcular sets, juegos y hándicaps. El nivel de saque sale de las estadísticas anteriores al partido; la ventaja al saque se ajusta para que la probabilidad de ganar sea la de la red. Todo se ajusta con 2019–2021 y se prueba una vez con seis mercados. Al mejor de 3: (1) hay tercer set; (2) el favorito gana 2–0; (3) más de 22,5 juegos; (4) el favorito gana por 4 juegos o más. Al mejor de 5: (5) más de 3 sets; (6) más de 38,5 juegos. Umbral, en los seis: diferencia media entre lo previsto y lo real con IC 95 % por torneos que incluya el 0, o de 1 punto como mucho; pendiente de calibración con IC 95 % que incluya el 1, o entre 0,9 y 1,1. Además, en los cuatro al mejor de 3, mejor log-loss que dar siempre la frecuencia de 2019–2021, con IC 95 % que excluya el 0. En ganador, el mismo log-loss que la red (± 0,0001) | 2022–2023, sin retiradas | Diferencia en puntos, 16.547 partidos: (1) +0,9 ± 0,8; (2) −1,6 ± 0,7; (3) +1,2 ± 0,8; (4) −1,4 ± 0,8; (5) +5,7 ± 2,7; (6) +1,5 ± 3,0. Las seis pendientes cumplen (0,95–1,07), mejora a la frecuencia en los cuatro al mejor de 3 y el ganador no cambia. En 2019–2021, donde se ajustó, cumplía los seis | Descartado: fallan (2), (3), (4) y (5) |
| 28-12-2026 | M-07 | Por qué falla, visto después | 2022–2023 | Al mejor de 3, sobre todo porque los favoritos ganaron algo menos que en 2019–2021: con la probabilidad de ganar recalibrada en esos mismos años, los errores bajan a 1 punto o menos. Al mejor de 5 el error sigue (+5,1 ± 2,7): el modelo da demasiados 3–0. Sin suponer que el rendimiento cambia de un día a otro, el error al mejor de 3 sería de unos 10 puntos (2019–2021) | Pista: recalibrar cada año y ajustar aparte los partidos a 5 sets. Habría que probarlo en partidos no usados para esto. Kalshi tiene mercados de sets, juegos y hándicap con los que compararlo |
| 28-12-2026 | B-01 | Hipótesis: un registro donde cada fila guarda la huella de la anterior hace imposible cambiar una apuesta sin que se note. Umbral: se detecta el 100 % de 1.000 alteraciones al azar (cambiar cualquier dato, borrar, insertar, cambiar el orden o quitar las últimas filas), también si se hacen saltándose el programa; dos procesos a la vez no pierden ni duplican filas; y no se admite una apuesta de un partido ya empezado | Registro ficticio de 200 filas | 1.000 de 1.000 alteraciones detectadas. Con tres procesos a la vez no se pierde ni se repite ninguna fila (el test encontró un error con la hora, ya corregido). Los partidos empezados se rechazan | Aceptado: `paper.py` |
| 28-12-2026 | B-02 | Hipótesis: el cierre y el resultado de cada apuesta en papel se pueden buscar solos en Kalshi, se haya apuntado en la casa que sea, y su precio medio 5 minutos antes sirve de cierre sin margen. Se comprueba apuntando en un registro de prueba las 271 apuestas del simulador (B-04), con los nombres de nuestros datos y la hora de inicio desviada hasta 2 horas. Umbral: encuentra al menos el 95 %, ningún resultado ni cierre distinto del simulador, y el CLV y el ROI del informe coinciden con los suyos (± 0,1 puntos) | Kalshi, jul. 2025 – 7 jun. 2026 | Encuentra 271 de 271, con el mismo partido, cierre y pago en todas. CLV +2,20 % y ROI +16,60 %, iguales a los del simulador sin los partidos que no se juegan. Probado también con una descarga real | Aceptado: `paper_report.py` |
| 28-12-2026 | B-03 | Hipótesis: un cuarto de Kelly, con un tope por apuesta y otro por día, evita la ruina aunque la ventaja sea menor de lo que cree la red o no exista. Ruina: perder la mitad del capital en algún momento de 1.000 apuestas. Los topes salen de una lista fija (0,25–2 % por apuesta, 1–5 % por día): los más altos con ruina inferior al 0,5 % en 2022–2023. Se prueban una vez con 10.000 simulaciones en cuatro supuestos: casas, apostando donde la red ve valor, (1) con los resultados reales y (2) sin ninguna ventaja (acierta lo que dice la cuota sin margen); Kalshi, con las apuestas del simulador, (3) si el precio de cierre es la probabilidad real y (4) sin ninguna ventaja. Umbral: ruina inferior al 1 % en los cuatro, contando el error de la simulación | 2024 – jun. 2026 | Topes elegidos: 0,25 % por apuesta y 5 % por día. Ruina en los cuatro: 0 de 10.000 (como mucho 0,04 %). Capital final mediano, partiendo de 100: casas 94 con los resultados reales y 82 sin ventaja; Kalshi 117 si el cierre es exacto y 90 sin ventaja. **Se probó dos veces:** la primera simulación repartía el tope del día entre todas las apuestas, como si se supiera cuántas iba a haber, y elegía 1 % y 1 % (también 0 % de ruina en la prueba). Apostando una a una, esos topes arruinan hasta el 90 % de las veces en 2022–2023. Se corrigió la simulación, no la regla ni el umbral | Aceptado: `staking.py`, y `paper.py` propone la cantidad |
| 28-12-2026 | K-07 | Hipótesis: la red sí gana si se apuesta a mejor precio que el de bet365. Se apuesta 1 unidad cuando probabilidad × cuota > 1, con dos probabilidades (red sola, y cuota de bet365 + red con los pesos de 2022–2023) y dos precios nuevos: la mejor cuota del mercado y Betfair Exchange con un 5 % de comisión sobre la ganancia (desde agosto de 2025). Con bet365 la red sola ya se conocía (−2,6 % ± 4,7: las cuotas que se usaban eran las suyas); se añade la combinación. Son 5 pruebas nuevas, así que el IC se ensancha para las cinco (Bonferroni). Umbral: ROI positivo con ese IC sin incluir el 0, y precio medio mejor que el de Pinnacle sin margen donde lo haya. Control sin modelo: apostar a los dos jugadores al mismo precio | 2024 – jun. 2026 | Ninguna de las cinco cumple. ROI contando las retiradas, con el IC corregido: bet365 combinada +4,1 % ± 12,6; mejor cuota, red +2,0 % ± 4,9 y combinada +2,5 % ± 4,5; Betfair, red −0,4 % ± 9,8 y combinada +3,5 % ± 9,2. Frente a Pinnacle, todas negativas. La fuente anterior (Kaggle) eran las cuotas de bet365 sin las retiradas: por eso el informe da el ROI de las dos formas | Descartado: no hay ganancia demostrada. `bookmakers.py` se queda como herramienta de medida |
| 28-12-2026 | M-08 | Hipótesis: una red que aprende a la vez quién gana y cómo queda el marcador reparte mejor los sets y los juegos que el modelo punto a punto (M-07). Las salidas de marcador dependen de quién gane, así que todas las probabilidades cuadran entre sí. Se elige el peso de esas salidas con 2019–2021, entrenando hasta 2018. Se prueba una vez, con los dos modelos partiendo de la misma probabilidad de ganar, en los seis mercados de M-07 y en el primer set. Umbral: (a) ganador: sin empeorar, con IC 95 % que descarte una pérdida mayor de 0,0005; (b) media de los siete mercados mejor que M-07 con IC 95 % por torneos que excluya el 0, y ninguno peor de forma clara; (c) diferencia media entre lo previsto y lo real con IC que incluya el 0, o de 1 punto como mucho | 2022–2023 | (a) Ganador: +0,0008 ± 0,0004 (+0,0006 ± 0,0004 frente a la red vigente entrenada otra vez en el mismo banco). (b) Media de los siete mercados: +0,00084 ± 0,00045, ninguno peor. (c) Falla en tres de siete: tercer set +1,1 puntos ± 0,8, favorito 2–0 −1,5 ± 0,7 y más de 22,5 juegos +1,2 ± 0,8. El modelo punto a punto se desvía lo mismo o más | **Descartada como modelo de sets y juegos**: no está bien calibrada. Las salidas de marcador sí ayudan a acertar el ganador; se usan en M-09 |
| 28-12-2026 | M-09 | Hipótesis: la cuota de los partidos ya jugados dice más del nivel de un jugador que sus resultados (en fútbol lo encontraron [Wunderlich y Memmert, 2018](https://econpapers.repec.org/RePEc:plo:pone00:0198668)). Variantes, elegidas con 2019–2021: la cuota dentro de cada partido del historial; un Elo que se mueve con las cuotas; las dos; y entrenar con la cuota como objetivo. Nunca se usa la cuota del partido que se predice. Umbral: mejora a la red vigente en todos los partidos de 2022–2023 con IC 95 % por torneos que excluya el 0. Control de fugas: cambiar las cuotas de una ronda y de las siguientes no puede alterar la predicción de esa ronda. Además se repite K-03 (cuota + red frente a cuota sola) como información | 2022–2023 | Elegida con 2019–2021: las dos formas de cuota y el marcador de M-08. Mejora a la red vigente +0,0009 ± 0,0007 (Challenger +0,0008 ± 0,0007; principal +0,0013 ± 0,0015). Distancia a la casa: de 0,0047 a 0,0032 ± 0,0037. Sin fugas: cambiar las cuotas de una ronda y las siguientes no altera nada hasta esa ronda incluida. **Control:** las cuotas sin el marcador solo dan +0,0002 ± 0,0006, y añadidas al marcador, +0,0001 ± 0,0006. Volver a entrenar la misma red ya cambia 0,0002. K-03 en 2023: cuota + red +0,0005 ± 0,0019, igual que con la red vigente | Cumple el umbral, pero lo que mejora es el marcador, no las cuotas. **No se integra**; se decide en M-10 |
| 28-12-2026 | K-08 | Hipótesis: el mercado del primer set, con menos dinero, está peor afinado que el del partido. Dos señales, escritas antes de mirar los precios: (1) la red sola; (2) el precio del ganador del partido pasado a primer set con el reparto de la red. Precio: punto medio 5 minutos antes de empezar, con diferencial de 10 centavos como mucho. Cada mes se ajusta «precio del set + señal» solo con los meses anteriores. Umbral: alguna señal mejora al precio del set, también reajustado, con IC 95 % por torneos corregido para dos comparaciones que excluya el 0. Como información, ROI pagando diferencial y comisión | Kalshi, ATP, hasta el 7 jun. 2026 | 729 partidos con precio, 650 evaluados. Red sola: −0,0012 ± 0,0197. Precio del partido pasado a set: −0,0071 ± 0,0130 (corregidos). Aceptando precio con ventaja mayor de 3 puntos: ROI +2,3 % ± 10,6 (253 apuestas) y −2,4 % ± 16,9 (134) | **Descartada**: no mejora al precio. Con 650 partidos solo se habría visto una ventaja grande |
| 28-12-2026 | K-09 | Hipótesis: en Kalshi pierde menos quien pone una orden y espera que quien acepta el precio ([Bürgi, Deng y Whelan, 2026](https://www.karlwhelan.com/Papers/Kalshi.pdf): −10 % frente a −31 % de media, en todos los temas). Reglas: en la apertura de K-05 se calcula el cierre estimado (precio + red) y se pone una orden de compra por cada jugador, unos centavos por debajo de ese valor y sin cruzarse con el precio de venta. No se mueve y se retira 5 minutos antes de empezar. Solo se da por comprado lo que se negoció después a un precio **peor** que el nuestro para quien vende (estricto: a igual precio se supone que otros iban delante), 100 contratos como máximo. Comisión de quien espera: la cuarta parte en ATP (supuesto) y ninguna en Challenger. El margen (2, 4 o 6 centavos) se elige con jul.–dic. 2025 por CLV total. Umbral en ene.–7 jun. 2026: CLV por dólar positivo con IC 95 % por torneos que excluya el 0 y ROI no negativo | Kalshi, ATP y Challenger, 2026 | Margen elegido: 6 centavos. 946 compras en 2026: CLV +1,4 % ± 1,3, ROI +6,9 % ± 6,1; con partidos que no se juegan, +1,3 % ± 1,3 y +6,5 % ± 5,9. Sin la red: CLV −1,0 % ± 1,7, ROI +0,5 % ± 6,4. Con la red de otro partido, igual que sin ella | **Aceptada con reservas**: cumple por poco. Los precios son los mismos de K-05 y B-04, no son nuevos. Falta confirmarlo con la reserva final |
| 28-12-2026 | K-10 | Hipótesis: en primer set, hándicap y total de juegos hay poco dinero y diferenciales grandes (34 centavos de mediana en hándicap), así que quien pone órdenes con una buena estimación compra barato. Reglas: 3 horas antes de empezar se toma el precio del ganador del partido y se pasa a cada contrato con el reparto de la red (entrenada hasta 2025). Orden de compra por cada lado, 6 centavos por debajo (el margen de K-09, sin volver a elegirlo), sin cruzarse, retirada 5 minutos antes, solo lo negociado estrictamente por debajo y 100 contratos como mucho. Sin comisión en estas series. Se quitan las retiradas. Umbral, en cada mercado: ROI positivo con IC 95 % por partidos corregido para tres comparaciones que excluya el 0 | Kalshi, ATP, hasta el 7 jun. 2026 | ROI, corregido por tres comparaciones: primer set +30,4 % ± 17,4 (225 compras, 7.417 $); hándicap +23,3 % ± 21,9 (148, 4.989 $); total de juegos −5,9 % ± 26,0 (162, 5.091 $). Frente al precio de cierre, cuando es fiable: +8,4 % ± 1,3, +4,3 % ± 2,0 y +3,1 % ± 2,6 (sin corregir). Aguanta con márgenes de 4 y 8 centavos y retirando la orden una hora antes, aunque así el ROI ya no excluye el 0. **Partiendo del precio del propio mercado, sin la red, el CLV es igual o mejor** | **Primer set y hándicap, aceptados con reservas; total de juegos, descartado.** Lo creíble es el CLV, no el ROI. La ventaja sale de esperar con una orden barata, no de la red. Se mueve muy poco dinero: antes de empezar, 46 contratos por partido de mediana en hándicap y 119 en juegos |
| 28-12-2026 | M-10 | Hipótesis, sacada de los controles de M-08 y M-09: aprender también el marcador mejora la predicción del ganador, y la memoria de cuotas añade algo más. Se comprueba una vez en partidos que no han servido para elegir nada de esto: 2024 – 7 jun. 2026, entrenando hasta 2023, con 5 semillas y las tres redes en el mismo banco. Umbral: (1) red con marcador frente a la misma sin él, y (2) con marcador y cuotas frente a solo marcador; cada mejora con IC 95 % por torneos, corregido para dos comparaciones, que excluya el 0 | 2024 – 7 jun. 2026 | (1) Marcador: **+0,00047 ± 0,00044** (corregido); positivo en 2024, 2025 y 2026, el acierto no cambia (66,1 %). (2) Añadir las cuotas pasadas: +0,00052 ± 0,00054 (corregido); en el circuito principal, +0,0015 ± 0,0011 sin corregir | **(1) Aceptada**, por poco: la red aprende también el marcador, solo para entrenar. **(2) Descartada**, a las puertas del umbral. Es la pista más cercana para el circuito principal |
| 28-12-2026 | K-11 | Hipótesis: sin modelo, se gana apostando solo cuando una casa paga más que la cuota justa de Pinnacle, la que mejor afina (idea de [Kaunitz y otros, 2017](https://arxiv.org/abs/1710.02824), en fútbol). Precios: bet365, que opera en España, y la mejor cuota del mercado. Ventaja mínima (0, 2 o 4 %) elegida con 2022–2023 por ganancia total. Umbral en 2024 – jun. 2026: ROI con IC 95 % por torneos corregido para dos comparaciones que excluya el 0, contando y sin contar las retiradas | 2024 – jun. 2026 | Ventaja mínima elegida: 0 % en las dos. bet365: 551 apuestas, ROI +1,6 % ± 12,7 (en 2022–2023, −3,4 % ± 8,4). Mejor cuota del mercado: 2.526 apuestas, ROI +1,6 % ± 4,6 y +0,1 % ± 4,6 sin retiradas (en 2022–2023, +1,8 % ± 4,0). Con Pinnacle solo hasta enero de 2026 | **Descartada**: bet365 casi nunca paga más de lo justo (11 % de los partidos) y no demuestra ganancia. La mejor cuota sale positiva en los dos periodos, pero dentro del azar, y exige cuenta en muchas casas |
| 28-12-2026 | V-03 | Escrito antes de abrir la reserva. Hipótesis: poner órdenes y esperar en Kalshi (K-09) compra más barato que el cierre también en partidos nunca mirados. Todo congelado: `resting_orders.py` con margen de 6 centavos y tope de 100 contratos, y la red de esta fecha sin reentrenar con la reserva. Umbral: CLV realista positivo con IC 95 % por torneos que excluya el 0 y ROI no negativo. Con unas 1.250 compras, si la ventaja real es del 1,3 % se demostraría unas 6 de cada 10 veces: no cumplir no probaría que no existe, pero se daría por no demostrada | Desde el 8 jun. 2026 | Sin abrir | Pendiente de V-01 y de permiso |
| 29-12-2026 | V-05 | Escrito antes de descargar los precios. Hipótesis: bwin España, con más margen que Pinnacle y precios que cambian menos, a veces paga más de lo justo. Partidos del cuadro principal de ATP y Challenger con predicción de la red entrenada hasta 2023, sin reajustarla. Dos mercados, ganador y primer set, y dos señales. (1) Red: 30 minutos antes de empezar, 1 unidad donde probabilidad × cuota > 1; la del primer set sale de la probabilidad de ganar y del reparto de marcadores de la propia red. (2) Pinnacle, sin modelo: el primer momento, entre 24 horas y 30 minutos antes, en que la cuota de bwin supera la justa de Pinnacle (sin margen, método de Shin) y sigue ahí 5 minutos después; una apuesta por partido y mercado, al precio de esos 5 minutos después. Umbral, en cada una de las cuatro pruebas: ROI positivo con IC 95 % por torneos, corregido para cuatro comparaciones (Bonferroni), que excluya el 0, contando y sin contar las retiradas; y precio mejor que la última cuota justa de Pinnacle antes de empezar, con IC 95 % que excluya el 0. Control: apostar a los dos jugadores. Límite conocido: la hora es la de OddsPapi; si tarda en leer a bwin, puede dar por vivo un precio que ya no estaba, y eso favorece a la señal (2) | 3 ene. – 7 jun. 2026 | 4.390 partidos, 3.743 con precio de ganador en bwin y 3.568 de primer set. ROI, corregido por cuatro pruebas, y precio frente al cierre de Pinnacle. Red: ganador −2,8 % ± 6,3 (1.781 apuestas; precio −9,0 % ± 0,3) y primer set −0,7 % ± 6,8 (1.193; −8,6 % ± 0,3). Pinnacle: ganador −2,8 % ± 10,3 (414; +1,2 % ± 0,7) y primer set −30,0 % ± 42,5 (57; +1,5 % ± 2,4). Apostando a los dos jugadores: −9,9 % ± 1,8 y −8,9 % ± 1,1 | **Descartado**: no cumple ninguna. La red pierde menos que apostar a ciegas, pero no compensa el margen de bwin. Con Pinnacle sí se compra algo barato en el ganador, sin que se vea en el ROI con tan pocas apuestas |
| 29-12-2026 | M-11 | Hipótesis: la red mejora si aprende también de los Futures masculinos (353.000 partidos desde 2005) y de las previas, que hasta ahora solo son historial. Con la WTA pasó algo parecido (K-06). Una entrada nueva le dice si el partido es de ese nivel, y el afinado final sigue siendo solo con ATP y Challenger. Variantes, elegidas con 2019–2021 entrenando hasta 2018: esos partidos con peso 1 o con peso 0,3; y con peso 0,3 también los ITF femeninos. Se decide una vez con 2022–2023, con 5 semillas y las dos redes en el mismo banco. Umbral: mejora de log-loss con IC 95 % por torneos que excluya el 0. Si cumple, se confirma en 2024 – 7 jun. 2026 | 2022–2023 | Selección (2019–2021, 3 semillas): Futures con peso 1, +0,0003 ± 0,0006; con peso 0,3, 0,0000 ± 0,0005; con peso 0,3 y los ITF femeninos, +0,0007 ± 0,0006 (elegida). Decisión (17.157 partidos): +0,0007 ± 0,0006, casi todo de 2022. Confirmación (23.134 partidos): **+0,0004 ± 0,0006**, y acierta los mismos partidos | **Descartada**: la mejora sale positiva en todos los periodos, pero el margen de la confirmación incluye el 0. La red tardaría además el triple en entrenar |
| 29-12-2026 | K-12 | Hipótesis, de [Clegg y Cartlidge (2025)](https://arxiv.org/html/2510.20454v1): la casa calcula peor los partidos en los que los resultados entre los dos jugadores y sus rivales comunes no siguen un orden claro. Se mide como ellos: con la parte de juegos ganados en sus enfrentamientos anteriores (los recientes pesan más, 0,38 por año; los de otra superficie, la mitad), se separa lo que explica un orden de lo que no, y se multiplica por la raíz de los enfrentamientos. Sin enfrentamientos previos vale 0. Grupo: el tercio más alto de los que ya se habían enfrentado, con el corte fijado en 2016–2021. Los pesos de cuota y red se ajustan cada año solo con los anteriores, dentro del grupo. Una sola prueba. Umbral: cuota + red mejora a la cuota sola, también reajustada, con IC 95 % por torneos que excluya el 0 | 2022 – 7 jun. 2026, circuito principal | 10.660 partidos, 2.509 en el grupo. **Grupo: +0,0012 ± 0,0015**, positivo los cinco años. Resto de los que ya se habían enfrentado, +0,0001 ± 0,0017; sin enfrentamientos, +0,0008 ± 0,0015. La distancia de la red a la casa también es menor en el grupo (0,0022 ± 0,0048) | **Descartada**: apunta en la dirección del trabajo, pero no se distingue del azar |
| 29-12-2026 | V-06 | Escrito antes de ver resultados de V-05. Hipótesis: bwin España afina menos al principio y en los mercados secundarios. (1) Red en el primer precio de ganador, si aparece al menos 3 horas antes de empezar: 1 unidad donde probabilidad × cuota > 1, al precio que haya 5 minutos después. (2) «Gana al menos un set», al mejor de 3, frente al hándicap de sets +1,5 de Pinnacle. (3) Más o menos juegos en el primer set, frente a la misma línea de Pinnacle. En (2) y (3), la misma regla que la señal de Pinnacle de V-05; en (3), una apuesta por partido como mucho. Umbral, en cada una: ROI positivo con IC 95 % por torneos, corregido para tres comparaciones, que excluya el 0, y precio mejor que el cierre de Pinnacle sin margen con IC 95 % que excluya el 0 | 3 ene. – 7 jun. 2026 | ROI, corregido por tres pruebas, y precio frente al cierre de Pinnacle. Red en el primer precio: +2,4 % ± 6,4 (1.901 apuestas; precio −4,2 % ± 0,7). «Gana al menos un set»: −18,0 % ± 21,6 (98; +0,9 % ± 3,0). Juegos del primer set: +56,6 % ± 80,7 (16; −2,0 % ± 3,9) | **Descartado**: no cumple ninguna. Al abrir se paga menos caro que cerca del partido, pero sigue siendo peor que el cierre de Pinnacle |
| 29-12-2026 | M-12 | Hipótesis: la red mejora si, en cada partido del historial, sabe si fue contra el rival de hoy, si fue contra alguien a quien el rival de hoy también se ha enfrentado, y cómo le fue a cada uno contra ese rival común (resultado menos lo esperado por Elo). Hasta ahora solo ve el nivel de cada rival, no quién era. Una sola variante: primero tiene que mejorar en 2019–2021 entrenando hasta 2018; si no, no se sigue. Se decide una vez con 2022–2023, con 5 semillas y las dos redes en el mismo banco. Umbral: mejora de log-loss con IC 95 % por torneos que excluya el 0. Si cumple, se confirma en 2024 – 7 jun. 2026 | 2022–2023 | Selección (2019–2021, 3 semillas): +0,0004 ± 0,0003, así que se sigue. Decisión (17.157 partidos): **−0,0001 ± 0,0002**. Junto con M-11 tampoco añade nada (0,0000 ± 0,0003) | **Descartada**: a la red le basta con saber lo bueno que era cada rival |
| 29-12-2026 | M-13 | Hipótesis: la red en uso, que aprende el marcador con peso 0,3 y también de la WTA, reparte los sets y los juegos con una desviación media de un punto como mucho. En M-08, con otra red, fallaban tres mercados de siete. Se mide una vez, con la red entrenada hasta 2023, en los siete mercados de M-08 y mirando cada partido desde el favorito. No se ajusta nada con el resultado. Umbral, en cada mercado: diferencia media entre lo previsto y lo real con IC 95 % por torneos que incluya el 0, o de un punto como mucho | 2024 – 7 jun. 2026 | Previsto menos real, en puntos: primer set +0,4 ± 0,6; al mejor de 3, tercer set +0,3 ± 0,7, más de 22,5 juegos 0,0 ± 0,7, favorito 2–0 −0,1 ± 0,7 y por 4 juegos o más 0,0 ± 0,7 (21.067 partidos); al mejor de 5, más de 3 sets −3,6 ± 3,7 y más de 38,5 juegos −2,7 ± 4,2 (1.203) | Cumplen los siete. Al mejor de 5 pasa por muy poco y con pocos partidos: se avisa en la web. Estar bien calibrado no es ganar a la casa: eso se mide con cuotas |
| 29-12-2026 | M-14 | Hipótesis: una red que solo se dedica al marcador lo reparte mejor que la de hoy, que se dedica sobre todo a acertar quién gana. Quién gana lo sigue diciendo la red de hoy. Dos variantes con la misma forma y los mismos datos: una red aparte para todo el marcador (peso 1 en sus cuatro salidas y 0,1 en el ganador) y cuatro redes, una por mercado (peso 1 en la suya y 0,1 en el ganador). Medida: log-loss del valor exacto de primer set, sets, total de juegos y diferencia de juegos, sabiendo quién ganó, y su media. Se elige con 2019–2021 (entrenando hasta 2018, 3 semillas) y se decide una vez con 2022–2023 (5 semillas). Si ninguna mejora en la selección, no se sigue. Añadido a petición del responsable con las redes ya entrenándose y antes de ver ninguna comparación: la media de la red de hoy con cada una de las dos variantes. Como juntar más redes ya mejora de por sí, una media solo se acepta si también gana a la red de hoy con el doble de copias. Umbral: mejora la media de los cuatro con IC 95 % por torneos que excluya el 0 y ninguno empeora de forma clara. Si cumple, se confirma en 2024 – 7 jun. 2026 | 2022–2023 | Selección, en diezmilésimas de log-loss: una aparte +0,1 ± 3,8; una por mercado +0,7 ± 3,6; hoy + aparte +1,6 ± 1,9; **hoy + una por mercado +2,3 ± 1,8** (elegida). Decisión: +2,0 ± 1,8 frente a la de hoy (un 0,01 % de su log-loss medio, 1,62), pero +1,2 ± 1,9 frente a la de hoy con el doble de copias. Una por mercado, sola: +0,4 ± 3,6 | No cumple: no queda demostrado que gane a repetir la red de hoy. El umbral decía «gana» sin pedir IC en esa segunda comparación; se ha leído de la forma exigente, y además la mejora no compensa cinco veces más redes. Sigue una sola red para todo |
| 29-12-2026 | M-15 | Hipótesis: redes de forma distinta se equivocan en partidos distintos, así que su media acierta más que la media de cinco copias iguales. Tipos: la de hoy; una que solo lee los 32 últimos partidos; una más ancha (192 y 192 neuronas); un transformer de dos capas en vez de la GRU. De cada una se guarda también una versión «suave», con la media móvil de sus pesos (0,995) durante el afinado final. Candidatas: la de hoy en versión suave; la media de la de hoy con cada uno de los otros tipos; y la media de los cuatro. Se elige una con 2019–2021 (entrenando hasta 2018, 3 semillas) y se decide una vez con 2022–2023 (5 semillas). Umbral: mejora de log-loss del ganador con IC 95 % por torneos que excluya el 0 frente a la red de hoy, y mejora positiva frente a la de hoy con tantas copias como la media. Si cumple, se confirma en 2024 – 7 jun. 2026 | 2022–2023 | Selección 2019–2021 (19.801 partidos), en diezmilésimas de log-loss frente a la de hoy: hoy suave −2,1 ± 1,2; hoy + corta −1,7 ± 3,9; hoy + ancha −0,1 ± 1,7; hoy + transformer −0,3 ± 3,7; **los cuatro +0,8 ± 3,0** (elegida). Cada tipo solo: corta −11,4 ± 7,9; ancha −1,9 ± 3,4; transformer −7,9 ± 7,5. Decisión 2022–2023 (16.583 partidos, 5 semillas): **los cuatro +2,0 ± 2,9**. De los que no se eligieron: hoy + ancha +2,2 ± 1,8, hoy + transformer +1,6 ± 3,8, hoy + corta −3,2 ± 3,9, hoy suave −0,7 ± 0,8 | Descartada: el IC incluye el 0. «Hoy + ancha» lo excluye por poco, pero no era la elegida, son 10 copias contra 5 y se han mirado ocho candidatas. La red no cambia |
| 29-12-2026 | M-16 | Hipótesis, a partir de una queja del responsable (Sinner, parado desde julio de 2026, sigue ganando los torneos simulados): la red da demasiada probabilidad a quien vuelve de un parón largo. Se miran los partidos en los que un jugador lleva al menos 90 días sin jugar y su rival menos de 60, y también con 180 días. Los partidos del torneo de vuelta cuentan todos como vuelta. Además, como información: solo los que vuelven con Elo de 1.900 o más, y sus torneos segundo a cuarto tras la vuelta. Umbral: previsto menos real, desde quien vuelve, con IC 95 % por torneos que excluya el 0 en 2010–2023; se corrige solo si se repite con el mismo signo en 2024 – 7 jun. 2026 | 2015–2023 (las predicciones año a año empiezan en 2015, no en 2010) | Previsto menos real: +0,7 ± 2,0 puntos tras 90 días (1.450 partidos) y +1,7 ± 2,9 tras 180 (682). Con Elo de 1.900 o más, +1,6 ± 4,8 (334) y +7,0 ± 10,3 (108). Torneos segundo a cuarto: +0,6 ± 1,5. En 2024 – 7 jun. 2026 el signo cambia en los partidos de vuelta: −1,0 ± 4,2 y −3,8 ± 6,0 | No cumple: no se corrige la red. Con los mejores jugadores hay pocos casos y no se descarta una desviación. El fallo era otro: la web usaba datos parados en junio de 2026, sin avisar, y no dejaba quitar a los lesionados. Corregidos los dos |
| 29-12-2026 | R-01 | Las cuotas de [Tennis Results and Betting Odds](https://www.kaggle.com/datasets/alimoh89/tennis-results-and-betting-odds-20142025) se pueden unir a nuestros partidos por jugadores y fecha. Umbral: ≥ 95 % de los partidos comunes, ≥ 99,5 % con el mismo ganador. Control: el cierre debe acertar más que la apertura, y la apertura más que el Elo | 2015 – 7 jun. 2026 | 94.872 partidos unidos (el 98,6 % de los que tienen cuota), con el mismo ganador en el 99,95 %. Cada año tiene cuota entre el 84 y el 99 % de nuestros partidos. Acierto en 2024–2026: Elo 64,6 %, apertura 66,2 %, cierre 66,6 %. Frente a Tennis-Data, 1 partido de 10.516 con los jugadores cambiados. Las aperturas son precios reales: en 2026, la de Unibet está a 0,3 puntos del primer precio con hora de LeoVegas España, y la de Ladbrokes, a 1,3 del de bwin España | **Aceptada** |
| 29-12-2026 | R-02 | Hipótesis: la red sabe algo que la cuota de apertura no recoge, y quizá también algo que el cierre no recoge. Precio: media de las probabilidades de bet365, Ladbrokes y Unibet sin margen (Shin), con las que haya. Cada año se ajustan los pesos de cuota y red solo con los anteriores, desde 2015, igual para la cuota sola. Dos pruebas: apertura y cierre. Umbral: mejora de log-loss con IC 97,5 % por torneos que excluya el 0 en 2022 – 7 jun. 2026. Se sabe de antemano, por la revisión que publica [otro proyecto](https://github.com/gmalbert/tennis-predictions), que en 2025 el cierre de bet365 acierta más que la apertura | 2022 – jun. 2026 | Mejora de cuota + red sobre la cuota sola, 39.000 partidos: apertura +0,00370 ± 0,00090; cierre +0,00113 ± 0,00057. En el cierre se nota en Challenger (+0,00129 ± 0,00069) y no se demuestra en el principal (+0,00075 ± 0,00106) | **Aceptada**, las dos: la red sabe algo que la cuota no recoge, sobre todo cuando la casa acaba de abrir |
| 29-12-2026 | R-04 | Hipótesis: la diferencia entre la red y la cuota de apertura predice hacia dónde se mueve la cuota. Se estima el cierre con la apertura y la red, solo con los años anteriores, y se apuesta 1 unidad en la apertura de cada casa si el cierre estimado, sin margen, da valor. Casas: bet365, Ladbrokes y Unibet por separado. El valor mínimo (0, 2, 5 o 10 %) se elige con 2016–2021. Umbral: ROI y CLV (contra el cierre sin margen) por encima de 0 con IC 95 % por torneos corregido para tres casas, en 2022–2023 y otra vez en 2024 – 7 jun. 2026, con y sin retiradas | 2022 – jun. 2026 | bet365: 2022–2023, ROI +21,5 % ± 13,8 y CLV +8,8 % ± 4,6 (559 apuestas); 2024 – jun. 2026, ROI +24,3 % ± 7,7 y CLV +12,9 % ± 1,8 (1.591). Ladbrokes y Unibet ganan parecido, pero con pocas apuestas (99 y 192) y no llegan. Se buscó el fallo: cuotas cambiadas de jugador, fichas rellenadas después y partidos leídos antes de tiempo; ninguno lo explica. Ganan lo que dicen el cierre y la red juntos (+1,7 ± 1,8 puntos de diferencia) | **Cumple en bet365, sobre el papel.** Falta saber si ese precio se podía coger (R-09) |
| 29-12-2026 | R-05 | Hipótesis: cuando una casa paga más de lo que dicen las demás, se equivoca ella. Precio justo: media de las otras casas sin margen, sola o mezclada con la red. Se apuesta 1 unidad si ese precio justo da valor. Cuatro formas: apertura o cierre, con o sin red. Las casas y el valor mínimo (0, 2, 5 o 10 %) se eligen con 2016–2021; en la apertura las casas no abren a la vez, así que solo es una pista. Umbral: el de R-04, corregido para las cuatro formas | 2022 – jun. 2026 | Solo cumple una de las cuatro: bet365 en la apertura, las demás casas + red, valor > 10 %. 2022–2023: ROI +23,3 % ± 14,9 y CLV +11,1 % ± 2,5 (813 apuestas). 2024 – jun. 2026: ROI +23,9 % ± 8,6 y CLV +16,3 % ± 1,6 (1.789). Sin la red no llega (+19,3 % ± 29,4) y en el cierre tampoco. 890 apuestas son las mismas que en R-04: es casi el mismo hueco, no otro | **Cumple en la apertura con la red, sobre el papel**, como R-04 |
| 29-12-2026 | R-09 | Escrito antes de medir. Hipótesis: el hueco de R-04 y R-05 también está en casas con licencia en España y dura lo bastante para cogerlo. Casas: bwin, Betway, LeoVegas, Winamax y Codere, con precios con hora de OddsPapi. Pesos fijos, sacados de datos hasta 2025. (A) El precio justo es la media de las demás casas abiertas en ese momento (al menos dos, con Pinnacle) mezclada con la red, y se entra si una casa paga más de un 10 % de más. (B) Con el precio de esa casa y la red se estima el cierre, como en R-04, y se entra si da valor. En las dos: primer momento con 3 horas o más de antelación, la condición tiene que seguir 15 minutos después en la misma casa, se paga ese segundo precio y como mucho una apuesta de 1 unidad por partido. Umbral, en cada una: ROI, con y sin retiradas, y precio frente al cierre de Pinnacle sin margen, por encima de 0 con IC 95 % por torneos corregido para dos pruebas. Son los mismos partidos de 2026 que ya se vieron en R-04: no confirma otra vez la ventaja, dice si se podía coger | 3 ene. – 7 jun. 2026 | 4.390 partidos. **A:** se ve en 583 y se llega a apostar en 431; ROI +3,5 % ± 15,3 (sin retiradas, +1,8 % ± 15,4); frente a Pinnacle, +3,1 % ± 1,8. **B:** 547 apuestas, ROI +9,2 % ± 11,5 (sin retiradas, +9,9 % ± 11,5); frente a Pinnacle, +4,5 % ± 2,2. Solo informa: A cogiendo el precio al verlo, +5,9 % ± 13,4; B en Challenger, +17,3 % ± 11,7 (291) y en ATP, 0,0 % ± 16,3 (256) | **No cumple.** El precio aguanta 15 minutos en tres de cada cuatro partidos (A) o en casi todos (B) y es mejor que el de Pinnacle, pero no se demuestra ganancia. Lo de B en Challenger se vio después: es una pista para partidos nuevos, no una prueba |
| 29-12-2026 | R-10 | Escrito antes de medir. Hipótesis: en Betfair Exchange, que casi no tiene margen, cuota + red gana después de la comisión, aunque los datos lleguen con retraso. Precio: el último de Betfair antes del partido, del archivo de R-01; su apertura no sirve porque aún no hay nadie. Probabilidad: ese precio sin margen mezclado con la red, con pesos de los años anteriores. Se apuesta 1 unidad si da valor después de una comisión del 5 % de lo ganado (el 2 % se da como información). El valor mínimo (0, 2, 5 o 10 %) se elige con 2016–2021. Umbral: ROI después de comisión, con y sin retiradas, por encima de 0 con IC 95 % por torneos en 2022–2023 y otra vez en 2024 – 7 jun. 2026. El retraso se mide aparte, sin ganancias: cuánto cambia un precio en 1 y 3 minutos con los datos con hora de Kalshi, que también es una bolsa, y de Pinnacle. K-07 ya miró Betfair desde agosto de 2025, solo en el circuito principal | 2022 – jun. 2026 | Valor > 5 %, elegido con 2016–2021 (+9,5 % ± 9,4). 2022–2023: ROI +3,4 % ± 15,0 (460 apuestas). 2024 – jun. 2026 se miró también, aunque ya no decidía: 0,0 % ± 16,7 (651). Con un 2 % de comisión, +4,8 % ± 10,0 y +0,4 % ± 10,9. Retraso de la [clave gratuita](https://support.developer.betfair.com/hc/en-us/articles/360009638032): de 1 a 180 segundos. En 3 minutos, entre 10 minutos y 6 horas antes del partido, el precio cambia entre el 5 y el 17 % de las veces en Kalshi (0,1–0,3 puntos de media) y entre el 3 y el 13 % en Pinnacle (menos de 0,1) | **Descartado**: no se demuestra ganancia. El retraso casi no cuenta antes del partido; el problema es que el último precio de Betfair ya es muy bueno y hay que pagar comisión |
| 29-12-2026 | R-03 | Escrito antes de medir. Hipótesis: el error de la cuota de apertura cambia según el partido (circuito, superficie, experiencia, parón, desacuerdo entre casas) y una mezcla con dos pesos fijos no lo ve. Punto de partida: la mezcla de R-02, media de las aperturas + red, con pesos de los años anteriores. Cada opción aprende solo la corrección sobre ese punto, con las 21 variables del modelo, la cuota, la red, lo que se aparta cada casa de la media, el margen, el circuito, la superficie, los sets y la ronda; da lo mismo mirar a un jugador que al otro. Cada año se predice con los anteriores, desde 2016, y un 15 % de los torneos dice cuándo parar. **Prueba 1, acertar.** Opciones: árboles (XGBoost), red pequeña (2 capas de 64, 5 copias), TabM y TabICL. Se elige con 2018–2021 la de menor log-loss. Umbral: mejora a la mezcla en 2022–2023 con IC 95 % por torneos que excluya el 0, y otra vez en 2024 – 7 jun. 2026. **Prueba 2, ganar.** Apuestas de 1 unidad en la apertura de bet365. Opciones: la elegida en la prueba 1; la red pequeña castigada por parecerse a la casa (error al cuadrado menos γ por la distancia a la cuota, γ = 0,2, 0,4 y 0,6), las cuatro con valor > 10 %; y la red pequeña que reparte su dinero entre un jugador, el otro o nada para que crezca lo más posible, que apuesta si pone más de un 2 %. Se elige con 2018–2021 la de mayor extremo bajo del ROI, con 300 apuestas o más. Umbral: ROI con y sin retiradas y CLV por encima de 0 en 2022–2023 y en 2024–2026, con IC 95 % corregido para 2 pruebas, y más beneficio total que la regla de R-05 en los mismos años | 2018–2021, 2022–2023 y 2024 – 7 jun. 2026 | **Cambio antes de decidir**, al buscar fugas en 2018–2021: se quitan altura, mano y edad de la corrección, y todo umbral tiene que cumplirse también en los partidos limpios, los que tienen esas fichas completas y en los que ningún jugador tiene dos torneos con la misma fecha. La sospecha de la altura era un error mío: separé los partidos por si faltaba la del que ganó (−79,8 ± 48,7) o la del que perdió (+66,6 ± 22,9), y eso ya mira el resultado. Juntos dan +25,1 ± 19,9, frente a +15,2 ± 4,4 en todos (red sobre el cierre, 2016–2023, en diezmilésimas): no hay señal de fuga. La de los torneos con la misma fecha sigue en pie (+51,8 ± 29,0 en 1.244 partidos) y la arregla M-17. **Elegido con 2018–2021** (25.842 partidos), mejora sobre la mezcla en diezmilésimas: árboles +7,4 ± 4,6, TabM +6,3 ± 5,1, red pequeña +4,4 ± 5,8, TabICL −2,8 ± 9,1. Extremo bajo del ROI: árboles +14,0 % (1.425 apuestas), γ = 0,2 +12,6 %, γ = 0,4 +7,3 %, la que reparte el dinero +3,0 % y γ = 0,6 +2,9 %. En las dos pruebas pasan los árboles. **Decisión, 2022–2023** (16.405 partidos). Prueba 1: +7,7 ± 6,1. Prueba 2: 1.735 apuestas, ROI +22,0 % ± 8,8 (sin retiradas, +21,9 % ± 9,0), CLV +6,1 % ± 1,6 y +382 unidades frente a +182 de R-05. **Confirmación, 2024 – 7 jun. 2026** (22.595). Prueba 1: +5,241 ± 5,241, con el extremo bajo en −0,000. Prueba 2: 3.319 apuestas, ROI +20,0 % ± 5,6 (sin retiradas, +17,9 % ± 5,7), CLV +11,4 % ± 0,9 y +662 unidades frente a +422. En los partidos limpios, ROI +22,4 % ± 9,0 y +20,3 % ± 5,8. Repetido con el módulo del proyecto (`correction.py`), donde los árboles sortean las columnas en otro orden: ROI +21,1 % ± 9,0 (1.743) y +18,6 % ± 5,6 (3.394); prueba 1, +9,5 ± 6,5 y +4,5 ± 5,5. Mismas conclusiones | **Prueba 2 aceptada, sobre el papel**: los árboles encuentran casi el doble de apuestas con un ROI algo menor. **Prueba 1 descartada**: en 2024–2026 se queda justo en el límite. Es el mismo hueco de R-04 y R-05, la apertura de bet365, así que depende igual de R-09 |
| 29-12-2026 | R-06 | Escrito antes de medir. Hipótesis: las casas dedican menos cuidado al total de juegos y al hándicap que a quién gana, así que el error de R-05 también está ahí. Probabilidad: la de ganar sale de la mezcla de R-02 (media de las casas en ese momento + red) y se pasa a cada línea con el reparto de marcadores de una red que no ha visto esos años (entrenada hasta 2015, 2018, 2021 y 2023). Se usa sola o mezclada con el precio de la propia casa, con pesos de los años anteriores. Cuatro pruebas: total y hándicap, en la apertura y en el cierre. Casas: bet365 y, en el total, también Unibet. Ladbrokes no tiene datos en los años de elegir y el hándicap de Unibet no cuadra con los resultados. La casa, la forma y el valor mínimo (0, 2, 5 o 10 %) se eligen con 2017–2021, como en R-05. Umbral en cada prueba: ROI por encima de 0 con IC 95 % por torneos corregido para cuatro pruebas, en 2022–2023 y otra vez en 2024 – 7 jun. 2026; en la apertura, también el precio frente al cierre de la misma línea. Con retirada, la apuesta se da por anulada. Dos arreglos, comprobados solo con 2015–2018: el archivo no dice de quién es la línea de hándicap, así que se le pone en contra al favorito y se quitan los partidos casi igualados (cuotas a menos de un 15 %) o en los que cambia el favorito; y la línea es la del cierre también en la apertura, así que lo que salga en la apertura es solo una pista | 2022 – jun. 2026 | **Elegido con 2017–2021**, todo con valor > 10 %, ROI con IC corregido. Total, apertura: Unibet, red sola, +11,5 % ± 7,8 (724 apuestas). Total, cierre: bet365, mezclado, +10,3 % ± 7,9 (784). Hándicap de bet365, red sola: apertura, +9,4 % ± 6,9 (1.182); cierre, +7,9 % ± 8,6 (855). La primera pasada daba un +72 % en el hándicap: no se quitaban los partidos casi igualados, como pide la regla. Se corrigió antes de mirar 2022 en adelante. **Decisión, 2022–2023**: total en la apertura, +12,4 % ± 14,6 (345), no cumple; total al cierre, +33,4 % ± 23,2 (80), cumple; hándicap en la apertura, +11,3 % ± 7,5 (944), pero paga un 4,4 % menos de lo justo al cierre, no cumple; hándicap al cierre, +8,5 % ± 9,3 (623), no cumple. **Confirmación, 2024 – 7 jun. 2026**, solo la que cumplía: −2,1 % ± 24,0 (99) | **Descartada**: la única que pasaba, con 80 apuestas, no se repite. El hándicap en la apertura es una pista, no una prueba |
| 29-12-2026 | R-07 | Escrito antes de medir. Primero se arregla M-17, y esa red arreglada es la referencia. Hipótesis: la red mejora si recibe algo que hoy no ve. Cuatro variantes. **Mercado:** cuánto más fuerte o más débil que su Elo ve la casa a cada jugador, sacado de los cierres de sus partidos **anteriores** en R-01 (desde 2014, también Challenger), nunca del partido que se predice. **Saque:** nivel de saque y nivel de resto corregidos por el rival de cada partido, en vez de la media simple de hoy. **Casa:** si juega en su país. **Todo:** las tres juntas. Los parámetros de cada nivel se fijan con partidos hasta 2018. Se elige con 2019–2021 (entrenando hasta 2018, 3 semillas) la de menor log-loss; si ninguna mejora a la referencia, no se sigue. Se decide una vez con 2022–2023 (hasta 2021, 5 semillas). Umbral: mejora de log-loss con IC 95 % por torneos que excluya el 0, y otra vez en 2024 – 7 jun. 2026 (hasta 2023). Aviso: M-09 ya probó algo parecido solo con el circuito principal y no se integró; y, si gana una variante con mercado, en vivo harán falta los cierres de cada semana | 2022 – jun. 2026 | **Elegido con 2019–2021** (20.476 partidos), mejora de log-loss en diezmilésimas frente a la red con M-17: mercado +5,8 ± 5,5; todo +5,5 ± 7,1; casa +1,0 ± 4,5; saque −0,9 ± 1,4. Pasa mercado. **Decisión, 2022–2023** (17.157): +9,1 ± 4,3; circuito principal, +11,4 ± 7,4; Challenger, +8,1 ± 5,3; las cinco semillas mejoran (de +8,5 a +10,0). Cumple. **Confirmación, 2024 – 7 jun. 2026** (23.134): +10,2 ± 4,6; circuito principal, +14,3 ± 8,6; Challenger, +8,4 ± 5,5; acierto, del 66,12 % al 66,25 %. Cumple. Frente a la red en uso: +7,2 ± 4,0 y +8,7 ± 4,2. **M-17 solo:** −0,5 ± 0,8 y 0,0 ± 0,5. Búsqueda de fugas, 2022–2026: mejora los cinco años; sin partidos con otro torneo en la misma fecha, +9,9 ± 3,3; sin ningún precio anterior de alguno de los dos, +2,6 ± 16,5; en su primer partido del torneo, +5,0 ± 5,7. Para seguirlo a diario: el último precio de Kalshi se parece al de las casas en 0,989 (correlación de logits, 5.548 partidos) | **Aceptado el nivel de mercado e integrado en la red**. Saque corregido por el rival y jugar en casa, descartados. **M-17 aceptada:** esos partidos no inflaban los resultados |
| 29-12-2026 | R-08 | Escrito antes de medir, y ya sabiendo que R-09 no cumple. Hipótesis: juntas, las piezas que funcionan sobre el papel (R-03 y R-05) dan una ganancia más estable. **Qué:** ganador, ATP y Challenger, con la red nueva (R-07). Señales: los árboles, las demás casas + red, la media de las dos, o las dos a la vez. **Dónde y cuándo:** apertura de bet365. **Cuánto:** un cuarto de Kelly con los topes de B-03, 0,25 % del capital por apuesta y 5 % por día. La señal y el valor mínimo (5, 10 o 15 %) se eligen con 2018–2021, por el extremo bajo del ROI y con al menos 300 apuestas. Umbral: ROI de lo apostado, con y sin retiradas, por encima de 0 con IC 95 % por torneos en 2022–2023 y otra vez en 2024 – 7 jun. 2026. Esos años ya se miraron al medir cada pieza: no confirma otra vez la ventaja, dice cuánto suman juntas. Aunque cumpla, no se da por utilizable mientras no se demuestre que ese precio se puede coger en una casa de aquí | 2022 – jun. 2026 | Elegida con 2018–2021: las demás casas + red, valor > 10 % (648 apuestas, +28,6 % ± 11,3). **2022–2023:** 939 apuestas, ROI +23,6 % ± 10,3 (sin retiradas, +23,4 % ± 10,5). **2024–2026:** 2.014, +22,8 % ± 6,1 (sin retiradas, +21,1 % ± 6,2). Unas 41 y 69 apuestas al mes; la peor caída del capital, un 4 %. Visto después: en 2018–2021 faltaban los partidos con retirada; con ellos, la regla elegida da +29,9 % ± 11,6 | **Cumple sobre el papel.** Juntar no suma: gana la regla de R-05 sola, y los árboles no la mejoran. No se da por utilizable, porque R-09 no demuestra ganancia con precios que se pudieran coger |
| 30-12-2026 | R-12 | Escrito antes de descargar. Solo se ha mirado, en 18 partidos y sin resultados, si hay precios: desde mediados de marzo, en 9 de 10. Hipótesis: el precio de salida de bet365 que da la ganancia de R-08 dura lo bastante para cogerlo. Casa: la bet365 internacional, porque de la española no hay histórico. Regla de R-08, sin cambiar nada: precio justo = las demás casas abiertas en ese momento (al menos dos, con Pinnacle) + la red de R-07, con los pesos de los años hasta 2025; valor > 10 %. Primer momento con 3 horas o más de antelación en que se cumple y se sigue cumpliendo 15 minutos después; se paga ese segundo precio, 1 unidad por partido. Umbral: ROI, con y sin retiradas, y precio frente al cierre de Pinnacle, por encima de 0 con IC 95 % por torneos. Se esperan unas 200 apuestas, así que el IC del ROI rondará los ±17 puntos: si el precio es mejor que el de Pinnacle y el ROI no llega, se dice «se podía coger, sin demostrar ganancia». Además, sin decidir: sin esperar, a los 5 y a los 60 minutos, y cuánto duró el precio de apertura del archivo en las apuestas de R-08 | 10 mar. – 7 jun. 2026 | | |
| 29-12-2026 | V-07 | Escrito antes de ver precios de Betway, LeoVegas o Winamax, y antes de ver resultados de V-05; de bwin sí se había mirado, en 317 partidos y sin resultados, cuánto se aparta de Pinnacle. Hipótesis: las casas españolas no se mueven a la vez, y quien puede elegir entre cinco encuentra más a menudo una que paga más de lo justo. Sin modelo. Mismos partidos que V-05, en ganador y primer set. Regla: el primer momento, entre 24 horas y 30 minutos antes, en que la mejor cuota abierta de las cinco supera la justa de Pinnacle (sin margen, método de Shin) y en esa misma casa sigue por encima 5 minutos después; se paga la de esos 5 minutos después; una apuesta de 1 unidad por partido y mercado. Umbral, en cada mercado: ROI positivo con IC 95 % por torneos, corregido para dos pruebas, que excluya el 0, con y sin retiradas; precio mejor que el cierre de Pinnacle con IC 95 % que excluya el 0; y lo mismo sin las apuestas que pagan más de un 20 % por encima de lo justo, porque pueden ser errores que la casa anula. Además se cuenta, sin decidir con ello, cuántas salen de cada casa y cuántas siguen en pie 15 y 60 minutos después | 3 ene. – 7 jun. 2026 | 4.390 partidos. **Ganador:** 1.776 apuestas, ROI −0,2 % ± 6,1 (sin retiradas, −1,7 % ± 6,3); frente a Pinnacle, +2,0 % ± 0,5; siguen en pie el 73 % a los 15 minutos y el 55 % a los 60. **Primer set:** 713, ROI −1,0 % ± 9,4; frente a Pinnacle, +0,8 % ± 0,5 | **Descartada**: elegir entre cinco casas mejora el precio, pero no da ganancia |
| 30-12-2026 | S-01 | Escrito antes de ver resultados; solo se ha mirado cómo se reparten los precios. Hipótesis: la ganancia de R-08 no sale de errores del archivo. Precio de apertura de bet365 sospechoso, frente a la media de las otras casas al abrir: **cambiado de lado**, si da otro favorito y dado la vuelta encaja el doble de bien; **aislado**, si está a más de 0,7 en logit (un 50 % sería un 67 %) de las demás casas y también de su propio cierre. Son 668 de 61.453. Los de margen imposible ya se quitaban. Umbral: sin esos partidos, el ROI de R-08, con y sin retiradas, sigue por encima de 0 con IC 95 % por torneos en 2022–2023 y en 2024–2026. Además, sin decidir: cuánto beneficio sale de cada tramo de valor (10–15, 15–20, 20–30 y más de 30 %), por años, y sin el 1 % de apuestas que más ganan | 2022 – 7 jun. 2026 | Sin los sospechosos. **2022–2023:** 901 apuestas, ROI +23,4 % ± 11,1 (sin retiradas, +23,4 % ± 11,3). **2024–2026:** 1.843, +19,4 % ± 6,4 (sin retiradas, +18,1 % ± 6,5); precio frente al cierre, +13,9 % ± 0,8. Los sospechosos inflaban 3 puntos en 2024–2026: 143 apuestas al +62,9 %. Con ellos, aquí salen +22,6 % en 1.986 apuestas; R-08 daba +22,8 % en 2.014, porque su tabla de partidos no es exactamente la misma. Sin decidir: todos los tramos de valor salen en positivo, aunque algunos con margen de error que incluye el 0; sin el 1 % que más gana, +14,6 % ± 6,3; 2024 suelto no llega (+9,5 % ± 10,0) | **Cumple.** La ganancia sobre el papel no viene de estos errores del archivo. La cifra prudente pasa a ser +19,4 %, no +22,8 % |
| 30-12-2026 | S-02 | Escrito antes de unir las cuotas femeninas; las aperturas de la WTA no se han mirado nunca. Hipótesis: la regla de R-08 (en la apertura de bet365, las demás casas + red, valor > 10 %, un cuarto de Kelly con los topes de B-03) también gana en el tenis femenino. No se elige ni se ajusta nada: los pesos de cada año son los del circuito masculino, y la red es la misma, entrenada con los dos circuitos y afinada con el femenino (la opción de K-06, 5 semillas, sin calibrar), con partidos hasta 2021 para 2022–2023 y hasta 2023 para 2024–2026. Entran la WTA y su segundo nivel (WTA 125 e ITF de 50.000 o más), sin previas. Umbral: ROI por encima de 0 con IC 95 % por torneos en los dos periodos, con y sin retiradas, y también sin los precios sospechosos de S-01. Sin decidir: por nivel, por año y cuánto añade la red a las demás casas | WTA, 2022 – 7 jun. 2026 | 32.336 partidos con cuota. **2022–2023:** 872 apuestas, ROI +27,6 % ± 12,2 (sin retiradas, +25,5 % ± 12,4; sin sospechosos, +25,9 % ± 11,8). **2024–2026:** 2.006, +21,5 % ± 6,3 (+19,5 % ± 6,2; +20,8 % ± 6,6). Precio frente al cierre: +5,2 % ± 1,1 y +11,5 % ± 0,8. Los cinco años salen en positivo, y también cada nivel. La red añade 0,0028 ± 0,0016 y 0,0029 ± 0,0014 a las demás casas. **Búsqueda de fugas**, porque se gana más de lo que dice el cierre: las aperturas no añaden nada al cierre; con la hora real de cada partido, la red no lee ninguno posterior; ningún dato de los jugadores delata a la ganadora; y con el cierre de Betfair y la red se esperaba un +19,2 % y un +20,5 %, lo que ha salido dentro del margen de error. Hay 87 cuotas de otro partido entre los mismos jugadores mal unidas en los dos circuitos (7 apuestas): sin ellas no cambia nada | **Cumple en los dos periodos.** Es la primera vez que la regla se prueba en partidos que no se habían mirado, y se repite casi igual que en hombres. Sigue siendo sobre el papel: falta saber si esos precios se podían coger (R-12) |
| 30-12-2026 | S-19 | Escrito antes de comparar resultados; solo se ha visto que los identificadores de jugadora son los mismos. Los datos femeninos se pueden poner al día con dos fuentes gratis: TennisMyLife (circuito WTA, con saque) y Valuebetennis, sacado del proyecto Tennis History Data (WTA 125 e ITF, solo marcador; CC BY 4.0). Umbral: en la WTA, de enero de 2025 al 7 de junio de 2026, TennisMyLife trae al menos el 97 % de los partidos del cuadro final que tiene Sackmann y da la misma ganadora en al menos el 99,5 %; y Valuebetennis coincide en la ganadora con TennisMyLife en al menos el 99,5 % de los partidos que tienen los dos. Aquí no se mide ningún pronóstico: los partidos desde el 8 de junio de 2026 solo sirven de historial | Fuentes: 2025 – dic. 2026 | TennisMyLife trae el 98,99 % de los 3.673 partidos, con la misma ganadora en el 99,97 %. Valuebetennis coincide con ella en el 99,85 % de 657 partidos. Los datos llegan al torneo que empezó el 28-12-2026. En la pantalla, con cuotas reales del 30-12-2026: 12 partidos, 6 de ellos femeninos, y ningún aviso | **Aceptada.** En la web, con su propia red (`neural_wta`). Solo se ha podido ver con la United Cup, porque los torneos de la WTA aún no tienen cuotas. En los WTA 125 no hay avisos: a sus jugadoras les faltan partidos de junio a septiembre |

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
python -m predictor.pipeline                     # descargar, calcular y entrenar (unos 20 min con GPU, más la descarga)
python -m predictor.pipeline --backtest --odds   # añade el backtest de torneos y la comparación con cuotas
python -m predictor.data.live                    # pone los datos al día, sin entrenar: úsalo antes de predecir partidos actuales
python -m predictor.pipeline --live              # lo mismo y, después, cierra las apuestas en papel
python -m predictor.pipeline --skip-download     # usa los datos ya descargados
python -m predictor.data.wta                     # solo los partidos femeninos con los que aprenden las redes (≈ 1,5 min)
python -m predictor.model.train_neural --wta     # solo la red de los partidos femeninos (≈ 4 min con GPU)
python -m predictor.pipeline --no-neural         # sin red neuronal: predice la regresión logística
python -m streamlit run app.py                   # interfaz web en http://localhost:8501
python -m predictor.markets.market_analysis      # diagnóstico frente al mercado; con --candidate, cuánto añade otro modelo
python -m predictor.markets.kalshi               # precios de Kalshi: descarga o pone al día; con --check, los comprueba
python -m predictor.betting.clv                  # precio de apertura frente a cierre en Kalshi; la primera vez, con --train (≈ 14 min)
python -m predictor.betting.simulator            # simulación realista en Kalshi: ROI con y sin costes
python -m predictor.betting.resting_orders       # lo mismo, poniendo órdenes y esperando (K-09)
python -m predictor.betting.paper show           # apuestas en papel: ver, añadir (add) y comprobar (verify)
python -m predictor.betting.paper_report         # cierra las apuestas en papel y escribe el informe semanal (≈ 1 min)
python -m predictor.markets.opening              # cuotas de apertura y cierre, 2014-2026, unidas a nuestros partidos
python -m predictor.betting.early                # ¿se equivoca la casa cuando abre?
python -m predictor.betting.correction           # árboles que corrigen la cuota de apertura (R-03; ≈ 5 min)
python -m predictor.betting.first_hours          # ¿aguanta el precio 15 minutos en cinco casas españolas? (R-09)
python -m predictor.betting.strategy             # la estrategia completa, sobre el papel (R-08; ≈ 5 min)
python -m predictor.betting.women                # la misma estrategia en el tenis femenino (S-02; la primera vez, 10 min con GPU)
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
| | `correction.py` | Árboles que corrigen la cuota de apertura según el partido (R-03) |
| | `early.py` | Red + cuota cuando la casa abre (R-02, R-04 y R-05) |
| | `first_hours.py` | Si el precio de las primeras horas aguanta en cinco casas españolas (R-09) |
| | `strategy.py` | La estrategia completa: señal, valor mínimo y cantidad (R-08) |
| | `women.py` | La misma estrategia, sin cambios, en el tenis femenino (S-02) |
| | `audit.py` | Busca errores en las cuotas de apertura y repite la estrategia sin ellos (S-01) |
| | `overpay.py` | Qué casa paga de más en los próximos partidos (regla de R-05). Solo avisa |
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
los femeninos: por ahora únicamente se usa en la pantalla «Cuotas».

### Cómo está hecha la animación

La dibuja `predictor/visual/` con lo que la red calcula de verdad, no es un adorno. Cada punto es una neurona de una de las
cinco redes y cada línea, una conexión. Cuanto más brilla, más aporta en ese partido. Para verla en vivo y girarla con el ratón,
abre `docs/red_neuronal.html` en el navegador: trae un partido con los datos hasta el
día en que se dibujó y tres ya jugados. No necesita internet ni instalar nada.
En la web, la pantalla «La red en vivo» hace lo mismo con los jugadores que elijas. Al pulsar una neurona se ve qué vale, qué la
enciende y a quién avisa.

1. **Leer.** Los últimos 96 partidos de cada jugador entran uno a uno en la memoria (GRU), que actualiza su resumen.
2. **Atender.** La red decide qué partidos pesan más según la superficie y el tipo de torneo.
3. **Resumir.** Dos capas combinan ese resumen con el estado actual: Elo, ranking, saque, descanso.
4. **Comparar.** El duelo enfrenta a los dos jugadores. En el último tramo, el color indica a quién favorece cada conexión.

De cada neurona se pintan solo sus tres conexiones más fuertes. El porcentaje final es el de las cinco redes ya calibradas.

**Cinco neuronas tienen nombre.** Nadie se lo enseñó a la red: se lo hemos puesto al ver qué jugadores las encienden en 3.000 partidos.
"Nivel de élite" se enciende con Sinner, Alcaraz y Djokovic; "Gran sacador", con Mpetshi Perricard y Opelka; "Veterano sin ritmo", con
quien vuelve de un parón, como Monfils; y "Flojo en hierba", con quien juega en hierba y rinde poco en ella. La quinta cambia según la
copia de la red: "Poco saque" en el dibujo y "Buen restador", con De Miñaur, en la web. Las demás mezclan varias cosas a la vez. Al
reentrenar cambian de sitio, y entonces la página se dibuja sin nombres y avisa.

```bash
python -m predictor.visual              # repite la página y la imagen
python -m predictor.visual --no-image   # solo la página
```

### La red en neuralT

![La red del proyecto dentro de neuralT, con Sinner y Alcaraz: diez columnas de neuronas, desde los partidos que lee hasta la probabilidad de cada jugador, y al lado el pronóstico de sets y juegos](docs/neuralt.webp)

[neuralT](https://github.com/justdieblondie/neuralT) es un programa en C++ que dibuja redes neuronales. Le hemos enseñado a calcular la
nuestra, así que no es una grabación: tiene los pesos reales y repite las cuentas de PyTorch (`tests/test_neuralt.py` lo comprueba).

- Lee los partidos de los dos jugadores uno a uno y enciende cada neurona según lo que vale. Son 1.649 en diez columnas, contando las de los dos jugadores.
- Al pulsar una neurona se ve qué la mueve y a quién avisa. También se puede apagar o fijar en otro valor, y el pronóstico cambia.
- A la derecha está el pronóstico completo: quién gana, primer set, sets, hándicap y total de juegos. Una columna es de las cinco redes
  juntas, como en la web; la otra, de la que se dibuja, y cambia al apagar neuronas.

```bash
python -m predictor.visual.neuralt "Sinner" "Alcaraz" --surface Hard   # un partido por jugar
python -m predictor.visual.neuralt                                     # tres partidos ya jugados
```

La primera vez lo descarga y lo compila en `external/` (Windows, unos 2 minutos). neuralT tiene licencia MIT, de justdieblondie; nuestros
cambios están en `predictor/visual/neuralt/neuralt.patch`. En la web, la pantalla «La red en vivo» tiene un botón que abre el partido elegido.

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
