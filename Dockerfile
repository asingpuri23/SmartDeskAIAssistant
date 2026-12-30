FROM python:3.12-trixie

WORKDIR /app

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000

#CMD ["uvicorn", "fastapi_tools:app", "--host", "0.0.0.0", "--port", "8000"]

CMD ["python", "main.py"]
