FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000

# Build the vector store on first start if it is not present.
CMD ["sh", "-c", "[ -d chroma_db ] || python rag/ingest.py; exec chainlit run main.py --host 0.0.0.0 --port ${PORT:-8000}"]
