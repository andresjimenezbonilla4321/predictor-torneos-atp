"""
Los datos, en el orden en que se calculan. Cada paso lee la tabla del anterior, en data/tables/.

  data_set.py             descarga partidos, jugadores y rankings
  tennismylife.py         añade los partidos más recientes
  clean_matches.py        limpieza
  compute_elo.py          Elo general y por superficie
  add_features.py         forma, descanso, cansancio y cara a cara
  add_serve_stats.py      saque y resto
  build_model_dataset.py  una fila por partido, con las diferencias entre los dos jugadores
  wta.py                  los mismos pasos con los partidos femeninos
  wta_live.py             añade los partidos femeninos más recientes
  live.py                 los mismos pasos con los partidos hasta hoy, para predecir los que vienen
"""
