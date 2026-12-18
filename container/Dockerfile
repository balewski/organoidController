FROM docker.io/library/python:3.11-slim

LABEL org.opencontainers.image.title="MuJoCo plant demos" \
      org.opencontainers.image.version="1.0.0" \
      org.opencontainers.image.source="https://github.com/balewski/organoidController"

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
       libosmesa6 libgl1 libglib2.0-0 ffmpeg fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*

ENV MUJOCO_GL=osmesa \
    PYOPENGL_PLATFORM=osmesa \
    IMAGEIO_FFMPEG_EXE=/usr/bin/ffmpeg \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

COPY requirements.txt /opt/rl-mujoco/requirements.txt
RUN python -m pip install -r /opt/rl-mujoco/requirements.txt \
    && python -m pip check

WORKDIR /work
CMD ["python"]
