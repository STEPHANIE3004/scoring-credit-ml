# Image de l'API de scoring crédit
FROM python:3.11-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg

COPY requirements.txt requirements-api.txt ./
RUN pip install --no-cache-dir -r requirements.txt -r requirements-api.txt

COPY scoring_credit.py service.py train.py demo.html ./
COPY api ./api

# Le modèle est entraîné pendant la construction de l'image (téléchargement du jeu German Credit).
# Par défaut, sans les variables sensibles (sexe et situation familiale, nationalité).
ARG TRAIN_ARGS="--sans-variables-sensibles"
RUN python train.py ${TRAIN_ARGS}

EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
