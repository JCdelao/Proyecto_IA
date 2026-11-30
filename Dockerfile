# ----------------------------------------------------------------------
# Imagen de la API de riesgo crediticio (FastAPI + modelo SVC entrenado)
# ----------------------------------------------------------------------
FROM python:3.13-slim

# Sin archivos .pyc y con los logs visibles al instante
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# 1. Dependencias. Se copian antes que el código para que Docker no las
#    reinstale cada vez que cambia main.py.
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# 2. Código de la API y modelo entrenado
COPY main.py modelo_riesgo.pkl ./

# 3. Usuario sin privilegios de administrador
RUN useradd --create-home appuser
USER appuser

EXPOSE 8000

# Docker revisa cada 10 segundos que la API responda
HEALTHCHECK --interval=10s --timeout=3s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/')" || exit 1

# --host 0.0.0.0 permite conectarse a la API desde fuera del contenedor
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
