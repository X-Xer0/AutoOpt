FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends curl && \
    rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.13.0+cpu --extra-index-url https://pypi.org/simple
RUN pip install --no-cache-dir \
    transformers==5.14.1 datasets evaluate safetensors optimum onnxruntime==1.28.0 optuna psutil \
    redis rq sqlmodel psycopg2-binary python-multipart boto3 onnx==1.22.0 onnxscript==0.7.1

COPY ml-engine/ ml-engine/
COPY apps/api/ apps/api/
COPY apps/worker/ apps/worker/

WORKDIR /app/ml-engine
RUN pip install -e . --no-deps

WORKDIR /app/apps/api
RUN pip install -e . --no-deps

WORKDIR /app/apps/worker
RUN pip install -e . --no-deps

RUN mkdir -p /app/artifacts /app/hf_cache /app/data \
    && useradd -m appuser && chown -R appuser:appuser /app

ENV PYTHONUNBUFFERED=1

USER appuser

CMD ["python", "-m", "autoopt_worker.main"]
