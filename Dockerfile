# CPU image for the API + offline demo. For GPU (local Qwen), base on a CUDA image instead.
FROM python:3.11-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 SAGE_CONFIG=configs/demo.yaml
COPY requirements.txt pyproject.toml ./
RUN pip install --no-cache-dir -r requirements.txt fastapi uvicorn python-multipart openai
COPY sagedoc ./sagedoc
COPY configs ./configs
COPY scripts ./scripts
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "sagedoc.api:app", "--host", "0.0.0.0", "--port", "8000"]
