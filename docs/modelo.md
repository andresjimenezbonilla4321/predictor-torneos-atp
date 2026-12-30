# Qué modelo es mejor y por qué

[Volver al README](../README.md)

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

Son cifras del experimento, sin calibrar. Los modelos integrados dan hoy 0,6174 (logística) y **0,6082** (red, con todo lo que se cuenta abajo).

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
| El favorito gana el primer set (también al mejor de 5) | 62,8 % | 62,7 % |
| Hay tercer set | 35,9 % | 35,5 % |
| Más de 22,5 juegos | 44,3 % | 43,9 % |
| El favorito gana 2–0 | 44,7 % | 45,0 % |
| El favorito gana por 4 juegos o más | 48,5 % | 48,9 % |

Al mejor de 5 hay solo 1.203 partidos y la red se queda algo corta: prevé más de 3 sets en el 52,8 % y ocurre en el 56,2 %. Puede ser casualidad.

Luego, **contarle cómo ven las casas a cada jugador**: cuánto más fuerte o más débil que su Elo lo han puesto las cuotas de sus
partidos anteriores, nunca la del partido que predice. Mejora 0,00091 ± 0,00043 en 2022–2023 y 0,00102 ± 0,00046 en 2024 – junio de 2026
(R-07). Para los partidos de hoy, ese dato se completa con los precios públicos de Kalshi.

Lo último ha sido **juntar mejoras pequeñas** que por separado no se distinguían de cero (S-27). Todas a la vez sí: 0,00076 ± 0,00067 en
2022–2023 y 0,00121 ± 0,00059 en 2024 – junio de 2026. Son estas:

- **Practica antes de aprender (S-12).** Lee 400.000 historiales de todos los niveles y adivina cómo le fue al jugador en cada partido,
  sabiendo solo los anteriores.
- **Ve mejor a los jugadores a través de las casas (S-22).** El nivel que les dan las cuotas pasadas tiene ahora una parte general y otra
  por superficie, y cuánto se fía de él. Además, la red sabe qué decía el precio en cada partido ya jugado.
- **Entrena de otra forma.** 9 vueltas en vez de 6 (S-31), los partidos antiguos pesan algo más (S-08) y, al final, se queda con la media de los
  pesos de las tres últimas vueltas (S-09).

**Una fuga de datos descartada.** La primera versión parecía aún mejor porque veía qué jugadores no tenían
altura registrada. Ese dato se rellenó años después y delata a quien tuvo éxito: cuando solo uno de los dos la
tiene, gana el 73,6 % de las veces, y su Elo decía 66,6 %. La versión actual no puede ver esos huecos.

**Otra corregida.** En las fases de grupos (ATP Finals, Next Gen, ATP Cup) los datos no dicen en qué orden se jugó, y a
veces se usaba un partido posterior del grupo. Ahora los partidos de una misma ronda se tratan como simultáneos. Afectaba
al 0,7 % de los partidos evaluados y el log-loss total sube 0,0001. `tests/test_leakage.py` vigila todo el cálculo.
