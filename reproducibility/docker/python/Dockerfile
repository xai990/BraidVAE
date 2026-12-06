FROM python:3.10.2-slim-bullseye@sha256:b5d7918de29b66d1110b0f364869a168e6258d21d590969293a97b654134799e
COPY wheelhouse /build/wheelhouse
COPY requirements.lock /build/requirements.lock
RUN python -m pip install --no-cache-dir --no-index --find-links=/build/wheelhouse --require-hashes -r /build/requirements.lock && python -m pip check && rm -rf /build/wheelhouse
COPY package/reproduce.py package/manifest.json /opt/braid/python/
COPY package/inputs /opt/braid/python/inputs
COPY package/reference /opt/braid/python/reference
COPY requirements.lock wheel-lock.json /opt/braid/python/
ENV MPLCONFIGDIR=/tmp/matplotlib NUMBA_CACHE_DIR=/tmp/numba XDG_CACHE_HOME=/tmp/cache PYTHONUNBUFFERED=1
RUN python -m pip freeze --all > /opt/braid/python/pip-freeze.txt && dpkg-query -W > /opt/braid/python/system-packages.tsv
WORKDIR /opt/braid/python
ENTRYPOINT ["python", "/opt/braid/python/reproduce.py"]
CMD ["--outdir", "/outputs/run_01"]
