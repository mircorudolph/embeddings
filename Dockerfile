FROM python:3.12-slim

WORKDIR /app

COPY pyproject.toml README.md ./
COPY app ./app

RUN pip install --no-cache-dir .

EXPOSE 8501

CMD ["python", "-m", "streamlit", "run", "app/scripts/streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501"]
