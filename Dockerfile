FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN useradd app && mkdir /data && chown app /data
USER app
ENV HOST=0.0.0.0 DB_PATH=/data/sales_ai.db
VOLUME /data
EXPOSE 8000
CMD ["python", "run.py"]
