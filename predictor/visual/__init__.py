"""
La red neuronal, dibujada mientras trabaja en un partido real. No es un dibujo genérico: cada punto es una neurona de la
primera de las cinco redes y cada señal que viaja, una aportación real (peso x activación).

  matches.py      los partidos que se dibujan: tres ya jugados o uno por jugar
  activations.py  pasa un partido por la red y guarda lo que calcula cada capa
  explain.py      cuenta con palabras qué es y qué vale cada neurona
  scene.py        coloca las neuronas en 3D y elige las conexiones que más pesan
  page.py         junta la escena y la plantilla en una sola página, que se abre sin internet
  capture.py      saca los fotogramas de la imagen animada con Edge o Chrome
  template/       la página: diseño (style.css) y animación (js/, un archivo por tarea)
  neuralt/        la misma red en neuralT, un programa aparte que deja apagar neuronas

Repetir la página y la imagen de docs:   python -m predictor.visual   (--no-image: solo la página)
La web usa lo mismo para enseñar la red con el partido que se elija.
"""
