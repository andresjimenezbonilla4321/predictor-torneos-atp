# La red, dibujada

[Volver al README](../README.md)

## Cómo está hecha la animación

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
"Nivel de élite" se enciende con Sinner, Alcaraz y Djokovic; "Gran sacador", con Mpetshi Perricard y Opelka; "Poco saque", con Báez y
Pedro Martínez; y "Flojo en hierba", con quien juega en hierba y rinde poco en ella. La quinta es para quien vuelve de un parón, como
Monfils: "Veterano sin ritmo" en el dibujo y "Falto de ritmo" en la web. Las demás mezclan varias cosas a la vez. Al
reentrenar cambian de sitio, y entonces la página se dibuja sin nombres y avisa.

```bash
python -m predictor.visual              # repite la página y la imagen
python -m predictor.visual --no-image   # solo la página
```

## La red en neuralT

![La red del proyecto dentro de neuralT, con Sinner y Alcaraz: diez columnas de neuronas, desde los partidos que lee hasta la probabilidad de cada jugador, y al lado el pronóstico de sets y juegos](neuralt.webp)

*Captura con la red anterior a S-27; al abrirlo se ve la de hoy.*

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
