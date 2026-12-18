FROM python:3.12-slim

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src

ENV PYTHONPATH=/app/src
EXPOSE 8787

CMD ["python", "-m", "nexus_agent", "serve", "--host", "0.0.0.0", "--port", "8787", "--root", "/app", "--db", "/app/nexus_memory.db"]
