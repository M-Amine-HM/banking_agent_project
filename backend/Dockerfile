# Backend image: FastAPI + agent, CPU-only PyTorch (inference only; training is in the notebook).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 HF_HOME=/app/.hf-cache
WORKDIR /app

RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY app ./app
COPY data/faq ./data/faq
COPY data/*.yaml ./data/
COPY docker-entrypoint.sh .

# models/ (classifier + FAQ index, produced by the notebook) is mounted at run time.
EXPOSE 8000
CMD ["sh", "docker-entrypoint.sh"]
