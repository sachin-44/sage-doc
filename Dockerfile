# CPU image for the API + offline demo. For GPU (local Qwen), base on a CUDA image instead.
FROM python:3.11-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends tesseract-ocr && rm -rf /var/lib/apt/lists/*
ENV PYTHONUNBUFFERED=1 SAGE_CONFIG=configs/demo.yaml
COPY requirements.lock pyproject.toml ./
RUN pip install --no-cache-dir -r requirements.lock
COPY sagedoc ./sagedoc
COPY configs ./configs
COPY scripts ./scripts
COPY app ./app
COPY results ./results
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "sagedoc.api:app", "--host", "0.0.0.0", "--port", "8000"]
