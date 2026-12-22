# StudyMate — zero-dependency core, so the image stays small.
FROM python:3.12-slim
WORKDIR /app
# OCR for scanned PDFs / photos of notes: Tesseract (+ Hindi) and
# Poppler (pdf2image renders PDF pages through it).
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      tesseract-ocr tesseract-ocr-hin poppler-utils \
 && rm -rf /var/lib/apt/lists/*
COPY . .
# Optional extras that make the hosted demo nicer: PDF uploads,
# reliable YouTube transcripts, OCR. The app runs without them.
# fastembed + faiss give REAL semantic embeddings on the hosted copy
# (the hashing fallback cannot understand paraphrased questions).
RUN pip install --no-cache-dir pypdf youtube-transcript-api \
      pytesseract pdf2image Pillow psycopg[binary] fastembed faiss-cpu numpy
# Pre-download the embedding model at build time so cold starts do
# not pay for it.
RUN python -c "from fastembed import TextEmbedding; \
    list(TextEmbedding(model_name='BAAI/bge-small-en-v1.5').embed(['warm up']))"
ENV PORT=8000
ENV STUDY_MATE_EMBEDDER=fastembed
# Render free tier is 512 MB: the neural cross-encoder reranker plus
# the embedding model plus OCR exceeds it and the instance restarts.
# Lexical reranking keeps the hosted copy inside the limit; semantic
# embeddings (the part that fixes paraphrased questions) stay on.
ENV STUDY_MATE_RERANKER=lexical
ENV STUDY_MATE_OCR_WORKERS=2
EXPOSE 8000
CMD ["python", "app.py"]
