FROM python:3.11-slim

WORKDIR /app

# Install dependencies first (cached layer)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy app files
COPY app.py .
COPY ui.html .

# The model weights are loaded from MODEL_WEIGHTS env var path
# Upload best_model.pth as a Render Disk or set MODEL_WEIGHTS to a URL
ENV MODEL_WEIGHTS=/app/best_model.pth

EXPOSE 10000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "10000"]
