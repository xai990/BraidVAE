FROM r-base:4.3.3@sha256:21e7f70ed7f21e11b8efbd7c23127ecb76c10b54c0e0bf54dbc67e477335efaf
ENV OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MAKEFLAGS=-j2
COPY system /build/system
RUN cd /build/system && sha256sum -c SHA256SUMS && dpkg -i *.deb
COPY sources /build/sources
COPY sources.lock.csv install_locked.R /build/
RUN cd /build/sources && sha256sum -c SHA256SUMS && mkdir -p /opt/braid && Rscript /build/install_locked.R
COPY package/run_curated_deseq2.R /opt/braid/r/run_curated_deseq2.R
COPY package/inputs /opt/braid/r/inputs
COPY sources.lock.csv /opt/braid/r/sources.lock.csv
RUN dpkg-query -W > /opt/braid/system-packages.tsv && rm -rf /build
ENV BRAID_COUNT_DIRECTORY=/counts
WORKDIR /opt/braid/r
ENTRYPOINT ["Rscript", "/opt/braid/r/run_curated_deseq2.R"]
CMD ["/outputs/run_01"]
