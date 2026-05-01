# ── Base image ────────────────────────────────────────────────────────────────
FROM python:3.12-slim

# ── System deps (OpenCV needs libGL) ──────────────────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgl1 \
    libglx-mesa0 \
    && rm -rf /var/lib/apt/lists/*

# ── Working directory ──────────────────────────────────────────────────────────
WORKDIR /app

# ── Copy requirements first (layer cache) ─────────────────────────────────────
COPY requirements.txt .

# ── Install Python deps ────────────────────────────────────────────────────────
RUN pip install --no-cache-dir --timeout 120 -r requirements.txt

# ── Copy project files ─────────────────────────────────────────────────────────
COPY main.py .
COPY main_api.py .
COPY frontend/ ./frontend/
COPY run_pancreas_m3/ ./run_pancreas_m3/

# ── Expose port ────────────────────────────────────────────────────────────────
EXPOSE 8000

# ── Start server ───────────────────────────────────────────────────────────────
CMD ["python", "main_api.py"]
