# StudyMate — zero-dependency core, so the image stays tiny.
FROM python:3.12-slim
WORKDIR /app
COPY . .
# Optional extras that make the hosted demo nicer: PDF uploads and
# reliable YouTube transcripts. The app runs without them.
RUN pip install --no-cache-dir pypdf youtube-transcript-api
ENV PORT=8000
EXPOSE 8000
CMD ["python", "app.py"]
