FROM python:3.12-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONPATH=/app
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY cloud ./cloud
COPY fog ./fog
COPY host-edge ./host-edge
COPY dashboard ./dashboard
COPY models ./models
COPY certs ./certs
EXPOSE 8000
# command is set per-service in docker-compose.yml
CMD ["python", "-m", "uvicorn", "cloud.api:app", "--host", "0.0.0.0", "--port", "8000"]
