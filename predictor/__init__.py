"""
Predictor ATP. Cada carpeta hace una cosa, y todo se ejecuta desde la carpeta principal del proyecto.

  data/        descargar los partidos, limpiarlos y calcular lo que se sabía antes de cada uno
  model/       entrenar los modelos, predecir partidos y torneos, y medir si aciertan
  markets/     precios de casas y mercados, y qué saben que el modelo no sabe
  betting/     apuestas simuladas y en papel. Nada de aquí puede apostar dinero
  visual/      la red dibujada mientras trabaja
  web/         la interfaz web
  common.py    rutas, configuración y funciones que usan los demás
  pipeline.py  ejecuta en orden los pasos de data/ y model/:   python -m predictor.pipeline
"""
