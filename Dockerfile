FROM python:3.11-slim

# System dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    gcc \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install CPU-only torch first to prevent pip from pulling NVIDIA CUDA wheels
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

# Install application dependencies
COPY pyproject.toml README.md ./
RUN pip install --no-cache-dir ".[dev]"

# Copy application source
COPY app/ ./app/

# Data directory for SQLite and ChromaDB
RUN mkdir -p /app/data/chroma

EXPOSE 8000 8001

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
