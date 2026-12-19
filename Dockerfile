FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY ensembles ./ensembles
COPY ui.py .

EXPOSE 8000 8501
CMD ["python", "-m", "uvicorn", "ensembles.backend.app:app", "--host", "0.0.0.0", "--port", "8000"]
