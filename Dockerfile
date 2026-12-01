# syntax=docker/dockerfile:1
FROM python:3.13.5-slim-bookworm@sha256:a7cb177dc60dfa77b223192cd0d9e6ce1aac7cf9a569023d68e7c91b6371a718

ARG TARGETPLATFORM
ARG REVISION
LABEL org.opencontainers.image.title="HPC Project PPO" \
      org.opencontainers.image.revision="$REVISION" \
      org.opencontainers.image.source="https://github.com/ahoop004/HPC_project" \
      org.hpc-project.python="3.13.5" org.hpc-project.ray="2.60.1" \
      org.hpc-project.pytorch="2.14.1+cu126" org.hpc-project.cuda="12.6.3" \
      org.hpc-project.platform="linux/amd64"

# Freeze Debian's package universe as well as the Python environment.
RUN test "$TARGETPLATFORM" = linux/amd64 \
    && echo "$REVISION" | grep -Eq '^[0-9a-f]{40}$|^[0-9a-f]{64}$' \
    && rm -f /etc/apt/sources.list.d/debian.sources \
    && printf '%s\n' 'deb [check-valid-until=no] https://snapshot.debian.org/archive/debian/20250701T000000Z bookworm main' \
       'deb [check-valid-until=no] https://snapshot.debian.org/archive/debian-security/20250701T000000Z bookworm-security main' \
       > /etc/apt/sources.list \
    && apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 libstdc++6 libegl1 libgl1 libglib2.0-0 util-linux \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/hpc
COPY scripts/hpc/container-requirements.lock /tmp/container-requirements.lock
RUN awk '/^(pip|setuptools|wheel|packaging)==/' /tmp/container-requirements.lock > /tmp/build-pins.txt \
    && python -m pip install --no-cache-dir --no-deps -r /tmp/build-pins.txt \
    && python -m pip install --no-cache-dir --no-deps --no-build-isolation -r /tmp/container-requirements.lock \
    && python -m pip check \
    && python -c 'import torch, torchrl, tensordict, numba, matplotlib, ray; from ray import tune; assert torch.version.cuda == "12.6"; assert ray.__version__ == "2.60.1"' \
    && mkdir /opt/hpc/inventory \
    && python -m pip inspect > /opt/hpc/inventory/python.json \
    && dpkg-query -W > /opt/hpc/inventory/debian.tsv \
    && cp /tmp/container-requirements.lock /opt/hpc/inventory/ \
    && rm /tmp/build-pins.txt /tmp/container-requirements.lock

COPY src/ src/
COPY configs/ configs/
COPY scenarios/ scenarios/
COPY scripts/ray_tune_sweeps.py scripts/ray_tune_trials.py scripts/
COPY scripts/hpc/validate_cluster.py scripts/hpc/summarize_ppo_matrix.py scripts/hpc/
COPY run.py README.md LICENSE ./
RUN printf '%s\n' "$REVISION" > .marl-revision \
    && mkdir -p maps outputs

ENV PYTHONPATH=/opt/hpc/src:/opt/hpc/scripts PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYGLET_HEADLESS=true MPLBACKEND=Agg \
    HOME=/tmp XDG_CACHE_HOME=/tmp/hpc-cache XDG_CONFIG_HOME=/tmp/hpc-config \
    NUMBA_CACHE_DIR=/tmp/hpc-numba MPLCONFIGDIR=/tmp/hpc-config/matplotlib \
    RAY_TMPDIR=/tmp RAY_DISABLE_USAGE_STATS=1 WANDB_DIR=/opt/hpc/outputs \
    WANDB_CACHE_DIR=/tmp/hpc-cache/wandb TORCHINDUCTOR_CACHE_DIR=/tmp/hpc-cache/torch \
    TRITON_CACHE_DIR=/tmp/hpc-cache/triton OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    BLIS_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
USER 65532:65532
CMD ["python", "run.py", "--help"]
