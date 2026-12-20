FROM python:3.11-slim

WORKDIR /app

COPY requirements-render.txt .
RUN pip install --no-cache-dir -r requirements-render.txt

COPY main.py .
COPY model/rust_model.tflite ./model/rust_model.tflite
COPY model/coffee_validator.tflite ./model/coffee_validator.tflite
COPY model/class_names.json ./model/class_names.json
COPY model/model_meta.json ./model/model_meta.json
COPY model/validator_meta.json ./model/validator_meta.json

CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT:-8000}"]