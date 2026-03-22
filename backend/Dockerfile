FROM python:3.11-slim

# System deps for OpenCV headless + ReportLab
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python deps first (layer cache)
COPY backend/requirements.txt /app/backend/requirements.txt
RUN pip install --no-cache-dir -r /app/backend/requirements.txt

# Copy source (motionmd package + configs + backend)
COPY motionmd/   /app/motionmd/
COPY configs/    /app/configs/
COPY backend/    /app/backend/

# Ensure /app is on PYTHONPATH so `import motionmd` and `import backend` work
ENV PYTHONPATH=/app

EXPOSE 8000
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000", "--reload"]
