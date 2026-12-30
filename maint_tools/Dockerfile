FROM python:3.7-slim

WORKDIR /app

COPY . /app

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1

RUN pip install --only-binary :all: --trusted-host pypi.python.org -r requirements.txt

RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

CMD ["pytest"]
