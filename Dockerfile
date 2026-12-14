FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_SYSTEM_PYTHON=1

WORKDIR /app

RUN pip install --no-cache-dir uv

COPY pyproject.toml ./
RUN uv pip install --system --no-cache .

RUN python -c "import nltk; nltk.download('stopwords', download_dir='/usr/local/share/nltk_data', quiet=True); nltk.download('wordnet', download_dir='/usr/local/share/nltk_data', quiet=True)"

COPY configs/ ./configs/
COPY src/ ./src/
COPY api/ ./api/
COPY data/ ./data/

RUN useradd --create-home appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]
