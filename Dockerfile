FROM debian:bookworm-slim

ENV DEBIAN_FRONTEND=noninteractive \
    PYSPARK_PYTHON=python3 \
    PYSPARK_DRIVER_PYTHON=python3

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    openjdk-17-jre-headless \
    procps \
    curl \
    unzip \
    bash \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN python3 -m pip install --no-cache-dir --break-system-packages -r requirements.txt

# Expose SPARK_HOME from the pip-installed pyspark package
RUN SPARK_DIR=$(python3 -c "import pyspark, os; print(os.path.dirname(pyspark.__file__))") && \
    ln -s "$SPARK_DIR" /opt/spark

ENV SPARK_HOME=/opt/spark
ENV PATH="${SPARK_HOME}/bin:${PATH}"

COPY . .

CMD ["bash"]
