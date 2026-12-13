FROM python:3.12-slim

WORKDIR /app
RUN pip install --no-cache-dir fastapi uvicorn httpx prometheus-client redis

COPY api_gateway.py order_service.py /app/

EXPOSE 8000 8001
CMD ["uvicorn", "api_gateway:app", "--host", "0.0.0.0", "--port", "8000"]
