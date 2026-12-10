# syntax=docker/dockerfile:1

# ---- Stage 1: builder (has uv, builds the virtual environment) ----
FROM python:3.11-slim AS builder
COPY --from=ghcr.io/astral-sh/uv:0.11.32 /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0

WORKDIR /app

# Dependencies first: this layer is cached until uv.lock changes
COPY pyproject.toml uv.lock .python-version README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-default-groups --extra cpu --no-install-project

# Then the project code itself (non-editable, so the venv is self-contained)
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-default-groups --extra cpu --no-editable

# ---- Stage 2: runtime (only Python + the venv, no uv, no build tools) ----
FROM python:3.11-slim AS runtime

RUN useradd --create-home --uid 1000 appuser
WORKDIR /app
COPY --from=builder --chown=appuser:appuser /app/.venv /app/.venv

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    MODEL_PATH=/app/models/model.pt

# The model is not baked into the image: mount it at run time, e.g.
#   docker run -p 8000:8000 -v "$PWD/models/bottle/export/weights/torch:/app/models:ro" inspection-service
USER appuser
EXPOSE 8000
CMD ["uvicorn", "inspection.service.app:app", "--host", "0.0.0.0", "--port", "8000"]
