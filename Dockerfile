FROM python:3.11-slim
WORKDIR /app
COPY requirements-app.txt .
RUN pip install --no-cache-dir -r requirements-app.txt
COPY flask_app ./flask_app
COPY models/dermaai_m07.keras ./models/
# Seven sample images for the public demo, from the ISIC Archive (CC BY-NC)
COPY scripts/fetch_demo_samples.py ./scripts/
RUN python scripts/fetch_demo_samples.py flask_app/static/samples
RUN useradd --create-home dermaai && chown -R dermaai /app/flask_app/static
USER dermaai
# The public image runs in demo mode: preset samples only, no uploads.
ENV DERMAAI_DEMO_MODE=1 TF_CPP_MIN_LOG_LEVEL=2 MPLCONFIGDIR=/tmp
WORKDIR /app/flask_app
EXPOSE 8000
CMD ["gunicorn", "--bind", "0.0.0.0:8000", "--workers", "1", "--timeout", "120", "app:app"]
