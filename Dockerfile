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
RUN pip install --no-cache-dir pypdf youtube-transcript-api \
      pytesseract pdf2image Pillow
ENV PORT=8000
EXPOSE 8000
CMD ["python", "app.py"]
