FROM python:3.10.2-slim-bullseye@sha256:b5d7918de29b66d1110b0f364869a168e6258d21d590969293a97b654134799e
COPY wheelhouse /build/wheelhouse
COPY requirements.lock /build/requirements.lock
RUN python -m pip install --no-cache-dir --no-index --find-links=/build/wheelhouse --require-hashes -r /build/requirements.lock && python -m pip check && rm -rf /build/wheelhouse
ENV MPLCONFIGDIR=/tmp/matplotlib XDG_CACHE_HOME=/tmp/cache PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /opt/braid
COPY requirements.lock wheel-lock.json ./
RUN python -m pip freeze --all > pip-freeze.txt && dpkg-query -W > system-packages.tsv

# prepare.py stages the repository entry point and verified shared inputs.
COPY ridge/reproduce.py ./reproduce.py
COPY ridge/manifest.json ./reproducibility/ridge_1se/manifest.json
COPY ridge/inputs ./reproducibility/ridge_1se/inputs
COPY ridge/reference ./reproducibility/ridge_1se/reference
LABEL org.opencontainers.image.title="BRAID-VAE 1-SE Ridge"
ENTRYPOINT ["python", "/opt/braid/reproduce.py"]
CMD ["--assets", "/opt/braid/reproducibility/ridge_1se", "--outdir", "/outputs/results"]
