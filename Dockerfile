FROM python:3.9-slim

# Create a non-root system user and group
RUN groupadd -r mlops && useradd -r -g mlops mlops

WORKDIR /app

# Copy requirements and install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy pipeline code, configuration, and data
COPY run.py .
COPY config.yaml .
COPY data.csv .

# Change ownership of /app directory to the non-root user
RUN chown -R mlops:mlops /app

# Switch to the non-root user
USER mlops

# Proper ENTRYPOINT/CMD separation for containerized CLI applications
ENTRYPOINT ["python", "run.py"]
CMD ["--input", "data.csv", "--config", "config.yaml", "--output", "metrics.json", "--log-file", "run.log"]
