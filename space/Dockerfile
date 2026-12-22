FROM python:3.12-slim

ARG LLAMA_TAG=b13604

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install prebuilt llama.cpp Ubuntu x64 CPU server binary (native qwen35 support, zero build time)
RUN mkdir -p /opt/llama \
    && curl -fL "https://github.com/ggml-org/llama.cpp/releases/download/${LLAMA_TAG}/llama-${LLAMA_TAG}-bin-ubuntu-x64.tar.gz" \
       -o /tmp/llama.tar.gz \
    && tar -xzf /tmp/llama.tar.gz -C /opt/llama --strip-components=1 \
    && rm -f /tmp/llama.tar.gz \
    && ls -la /opt/llama

ENV PATH="/opt/llama:${PATH}"
ENV LD_LIBRARY_PATH="/opt/llama:${LD_LIBRARY_PATH}"
ENV HF_HOME="/tmp/hf_cache"
ENV PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY decision_extractor/ /app/decision_extractor/
COPY app.py /app/app.py

RUN useradd -m -u 1000 user && chown -R user:user /app
USER user

EXPOSE 7860
CMD ["python", "/app/app.py"]
