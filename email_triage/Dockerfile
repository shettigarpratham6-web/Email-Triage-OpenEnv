FROM python:3.11-slim

WORKDIR /app

# Copy project files
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY email_env.py .
COPY inference.py .

# Environment variable placeholders (set at runtime)
ENV API_BASE_URL="https://api.openai.com/v1"
ENV MODEL_NAME="gpt-4.1-mini"
# HF_TOKEN must be provided at runtime — no default

CMD ["python", "inference.py"]
