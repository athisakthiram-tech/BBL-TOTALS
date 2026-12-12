FROM python:3.13-slim
# gcc compiles the model trees to C (4x faster predictions); libgomp is needed by LightGBM
RUN apt-get update && apt-get install -y --no-install-recommends build-essential libgomp1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
# Compile the trees once at build time so the server starts fast
RUN python -c "import sys; sys.path.insert(0,'.'); from predict import load_bundle; load_bundle('artifacts/bundle.joblib')['model'].compile_trees('artifacts/trees.so')"
ENV PYTHONUNBUFFERED=1
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
