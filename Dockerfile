FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=7860

WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r /app/requirements.txt

COPY . /app

# The two sample images sit at the repo root because GitHub's web uploader cannot
# create subfolders; the app serves them from samples/.
RUN mkdir -p /app/samples && \
    cp /app/sample-color.png /app/samples/color.png && \
    cp /app/sample-gray.png /app/samples/gray.png && \
    rm -f /app/sample-color.png /app/sample-gray.png

# Hugging Face Spaces and Render both run the container as a non-root user (uid 1000).
RUN useradd -m -u 1000 user && chown -R user:user /app
USER user

# 7860 is what Hugging Face Spaces expects (README app_port); Render passes PORT (10000 by default).
EXPOSE 7860 10000

# Shell form so ${PORT} is expanded at runtime, on whichever host runs the image.
CMD ["sh", "-c", "exec gunicorn --bind 0.0.0.0:${PORT:-7860} --workers 2 --threads 2 --timeout 300 --access-logfile - app:app"]
