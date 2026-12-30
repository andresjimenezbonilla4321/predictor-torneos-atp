# Diagnóstico frente al mercado

[Volver al README](../README.md)

**1. La cuota ya contiene casi todo lo que sabe el modelo.** Peso de cada uno al combinarlos (IC 95 %):

| 2024 – junio 2026 (5.891 partidos) | Peso |
|---|---:|
| Cuota | 0,53 ± 0,21 |
| Red neuronal | 0,53 ± 0,22 |

La combinación ajustada en 2022–2023 mejora a la cuota en 0,0018 ± 0,0012, pero en partidos que ya se han mirado muchas veces. La
prueba buena es R-02, con 39.000 partidos de 2022 – junio de 2026, también Challenger: la red mejora a la cuota de cierre en 0,0019 ± 0,0007 y
a la de apertura en 0,0048 ± 0,0010. **La red sabe algo que la cuota no**, sobre todo cuando la casa acaba de abrir.

Lo que sigue en este apartado se midió con redes anteriores. Los apartados 2, 3, 5 y 6 son con la red de hoy, salvo donde se diga.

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

**2. No está demostrado que se apueste mejor que sin modelo.** En esos mismos partidos, la red de hoy pierde un 0,9 % ± 4,6 y apostar
siempre al favorito de la casa, un 3,3 % ± 1,7: la diferencia no se distingue del azar. Apostar a todos pierde un 6,5 % ± 2,2.

**3. El precio importa tanto como el modelo.** El margen medio de estas cuotas es del 5,2 % y no se reparte por igual: la
casa carga más a los no favoritos. Por eso se quita con el método de Shin y no en proporción (K-02). En 2022–2023, las
cuotas de 5 a 10 perdieron un 29 % y las de más de 10, un 56 %; desde 2024, un 18 % y un 20 %.

Esas cuotas son las de **bet365**. Con otros precios (K-07, `reports/bookmakers_report.txt`), en 2024 – junio de 2026 y devolviendo las
apuestas de los partidos con retirada:

| Precio | Margen | Sin modelo | Red | Cuota + red |
|---|---:|---:|---:|---:|
| bet365 | 5,2 % | −6,5 % ± 1,5 | −0,7 % ± 4,8 | +8,3 % ± 6,5 (1.097 apuestas) |
| Mejor cuota del mercado | 1,3 % | −2,0 % ± 1,8 | +1,7 % ± 4,0 | +4,7 % ± 3,7 |
| Betfair Exchange, con un 5 % de comisión supuesta (desde agosto de 2025) | 2,7 % | −3,3 % ± 4,1 | −1,0 % ± 8,2 | +6,5 % ± 8,3 |

Elegir la mejor cuota quita casi toda la pérdida, pero **ninguna ganancia está demostrada**: la de bet365 no cumple el umbral de K-07, porque compra un 4 % peor que Pinnacle. Y frente a Pinnacle, la casa con menos margen, los
precios pagados siguen siendo algo malos (entre −0,5 % y −2,4 % en estos dos precios). La mejor cuota incluye casas que pueden no operar en España.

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
- Apostando a la apertura cuando la red ve margen, el CLV es del **+5,2 % ± 3,8** con diferencial y comisión (618 apuestas).

En contra: casi la mitad de las apuestas no tiene CLV positivo, y sin las 10 mejores la media baja a +1,8 %. Varias de esas aperturas son
precios erróneos que duran minutos. Pagando el precio de 15 minutos después queda en +0,6 % ± 2,1, y a los 30 minutos ya es
negativo. Además, con la red anterior, en el 51 % de las apuestas nadie negoció un solo contrato a ese precio.

El simulador realista (B-04, `reports/simulator_report.txt`) añade los costes uno a uno. Por dólar invertido:

| Simulación | Apuestas | CLV | ROI |
|---|---:|---:|---:|
| Sin costes | 575 | +8,4 % ± 1,8 | +17,2 % ± 6,3 |
| Con diferencial y comisión | 575 | +3,1 % ± 1,7 | +11,5 % ± 5,9 |
| Con retraso y orden con límite | 460 | +3,3 % ± 1,6 | +14,3 % ± 6,2 |
| Solo lo que se negoció de verdad | 266 | +1,9 % ± 2,4 | +20,9 % ± 12,2 |
| **Y con partidos que no se juegan** | **266** | **+1,6 % ± 2,3** | **+20,1 % ± 11,8** |

El ROI es mucho mayor que el CLV, y esa parte (18 puntos) puede ser suerte: con la red anterior, cinco apuestas sumaban el 35 % de la ganancia.
El freno principal es que se negocia poco: la apuesta mediana era de 12 $.

**6. Esperar con una orden sale mejor que aceptar el precio** (K-09, `reports/resting_orders_report.txt`). En la apertura se pone una orden 6
centavos por debajo del cierre estimado y se retira 5 minutos antes de empezar. Solo cuenta como comprado lo que después se negoció más
barato que nuestro precio. Prueba con 2026; el margen se eligió con 2025:

| Órdenes en espera | Compras | CLV | ROI |
|---|---:|---:|---:|
| **Con la red y con partidos que no se juegan** | **927** | **+1,4 % ± 1,2** | **+9,3 % ± 6,0** |
| Retirando la orden una hora antes | 786 | +1,3 % ± 1,5 | +9,4 % ± 7,0 |
| Con la comisión completa en ATP | 927 | +0,4 % ± 1,4 | +8,6 % ± 6,2 |
| Control: solo el precio, sin la red | 955 | −1,0 % ± 1,7 | +0,5 % ± 6,4 |

Con todo el periodo son 1.091 compras, CLV +1,6 % ± 1,1 y ROI +8,9 % ± 5,6. Con la red anterior salía algo menos: 932 compras y +7,2 % ± 5,9 en 2026. Son los números que pide la puerta 3, pero no se da por
superada: parte de esos datos sirvió para elegir el margen, y los precios son los de K-05 y B-04.

La misma idea en otros mercados de Kalshi (K-10) compra un 8,4 % ± 1,3 más barato que el cierre en el **primer set** y un 4,3 % ± 2,0 en
el **hándicap de juegos**. En el total de juegos no se demuestra ganancia. Ahí la red no hace falta, basta el precio del propio mercado, y
casi no hay dinero: unos 12.400 $ invertidos en cuatro meses y medio entre los dos.
