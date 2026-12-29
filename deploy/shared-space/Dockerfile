# One free Space, several projects: a router in front, each project its own program with its own packages (README.md).
# HF builds this on every upload; the test workflow builds the same file first. DocuMind and Distill are pinned to commits.
FROM caddy:2.11.9-alpine AS caddy

FROM python:3.12-slim
# git: the code. libgomp1: ONNX Runtime and FAISS. libgl1, libglib2.0-0: OpenCV under the scanned-page reader.
RUN apt-get update && apt-get install -y --no-install-recommends git libgomp1 libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/* && pip install --no-cache-dir uv==0.13.15 && useradd -m -u 1000 user
# Copied twice on purpose: Caddy's file carries a permission (ports under 1024) that stops it from starting here.
COPY --from=caddy /usr/bin/caddy /tmp/caddy
RUN cp /tmp/caddy /usr/local/bin/caddy && chmod 755 /usr/local/bin/caddy && rm /tmp/caddy

USER user
WORKDIR /home/user
ENV UV_COMPILE_BYTECODE=1 UV_NO_CACHE=1 UV_LINK_MODE=copy

ARG DISTILL_COMMIT=b3dd9faf4b9e19c3636704ff692664335bc836f3
RUN git clone -q https://github.com/cs-gitrp/distill && cd distill && git checkout -q $DISTILL_COMMIT \
    && cd backend && uv sync -q --frozen --no-dev

ARG DOCUMIND_COMMIT=0ed5e0f
RUN git clone -q https://github.com/cs-gitrp/documind-backend documind && cd documind && git checkout -q $DOCUMIND_COMMIT \
    && uv venv -q --python python3.12 && uv pip install -q -r requirements.txt && mkdir -p data/uploads data/indexes data/artifacts

COPY --chown=user prefetch.py space/
RUN cd documind && HF_HOME=/home/user/models HF_HUB_DISABLE_PROGRESS_BARS=1 .venv/bin/python ../space/prefetch.py

COPY --chown=user Caddyfile programs.toml guard.py run.py space/
RUN python -c "import json, subprocess as s; at = lambda d: s.check_output(['git', '-C', d, 'rev-parse', 'HEAD'], text=True).strip(); json.dump({d: at(d) for d in ('documind', 'distill')}, open('space/built.json', 'w'))" \
    && caddy validate --config space/Caddyfile --adapter caddyfile
EXPOSE 7860
CMD ["python", "/home/user/space/run.py"]
