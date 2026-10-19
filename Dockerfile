# p2 speech service (server.py). Models are downloaded at build time into /models.
FROM python:3.12-slim

RUN pip install --no-cache-dir sherpa-onnx==1.13.8 onnxruntime==1.31.0 numpy==2.5.4 aiohttp==3.14.5

ADD https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx /models/silero_vad.onnx
ADD https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8.tar.bz2 /tmp/parakeet.tar.bz2
RUN python -c "import tarfile; tarfile.open('/tmp/parakeet.tar.bz2').extractall('/tmp')" \
	&& mkdir -p /models/parakeet \
	&& mv /tmp/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8/*.onnx /tmp/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8/tokens.txt /models/parakeet/ \
	&& rm -rf /tmp/parakeet.tar.bz2 /tmp/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8
RUN python - <<'PY'
import os, urllib.request
base = "https://huggingface.co/Supertone/supertonic-3/resolve/main/"
files = [f"onnx/{name}" for name in ("duration_predictor.onnx", "text_encoder.onnx", "tts.json", "unicode_indexer.json", "vector_estimator.onnx", "vocoder.onnx")]
files += [f"voice_styles/{kind}{n}.json" for kind in "FM" for n in range(1, 6)]
for file in files:
    path = f"/models/supertonic3/{file}"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    urllib.request.urlretrieve(base + file, path)
PY

WORKDIR /app
COPY supertonic_helper.py server.py ./
ENV PYTHONUNBUFFERED=1
EXPOSE 8000
CMD ["python", "server.py"]
