"""
Abre la interfaz web:   python -m streamlit run app.py

Antes hay que haber calculado los datos y el modelo con python -m predictor.pipeline. El código está en predictor/web/.
"""
from predictor.web.main import main

main()
