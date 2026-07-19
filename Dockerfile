FROM python:3.11-slim

WORKDIR /app

COPY pyproject.toml .
RUN pip install --no-cache-dir -e ".[dev]"

COPY . .

CMD ["sh", "-c", "python -m kedro run && uvicorn src.financial_risk.api.main:app --host 0.0.0.0 --port 8001"]

EXPOSE 8001
HEALTHCHECK --interval=30s --timeout=5s \
    CMD curl -f http://localhost:8001/health || exit 1
