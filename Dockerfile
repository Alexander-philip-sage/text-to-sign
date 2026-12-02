# API image (CPU only). Built natively on the Jetson (arm64) for an EC2 t4g (Graviton) host:
#   docker build -t text-to-sign .      (deploy/deploy.sh does this for you)
FROM python:3.10-slim

# ffmpeg encodes the H.264 mp4s
RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements-api.txt .
# torch alone from the CPU-only index (its deps aren't all hosted there), then
# torch's deps + everything else from PyPI; the installed torch already satisfies "torch"
RUN pip install --no-cache-dir --no-deps torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir torch -r requirements-api.txt \
 && python -c "import torch; assert not torch.cuda.is_available(); print('torch', torch.__version__)"

# model + pose catalog (see .dockerignore for what gets copied)
COPY t5/models/t5-aslg t5/models/t5-aslg
COPY data/poses data/poses
COPY pose_prep/catalog.py pose_prep/catalog.py
COPY text_to_video.py app.py ./

ENV USE_TF=0 \
    AWS_REGION=us-west-2 \
    S3_BUCKET=sage-text-to-asl \
    TOKENIZERS_PARALLELISM=false \
    OMP_NUM_THREADS=2 \
    PYTHONUNBUFFERED=1

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=90s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
# one worker: each worker holds its own copy of the model
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
