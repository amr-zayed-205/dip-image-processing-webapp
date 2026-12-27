FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8080 \
    WEB_CONCURRENCY=1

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

# The platform runs the container as a non-root user (uid 1000).
RUN useradd -m -u 1000 user && chown -R user:user /app
USER user

# 8080 is what Back4App Containers expects; Render passes PORT (10000) instead.
EXPOSE 8080

# Shell form so ${PORT} is expanded at runtime, on whichever host runs the image.
CMD ["sh", "-c", "exec gunicorn --bind 0.0.0.0:${PORT:-8080} --workers ${WEB_CONCURRENCY:-1} --threads 4 --timeout 300 --access-logfile - app:app"]
