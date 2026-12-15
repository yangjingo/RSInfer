# RSInfer on RTX 5090, based on the vLLM image the Qwen baselines run on.
#
# The base already carries everything RSInfer needs: Python 3.12, torch 2.14.0+cu130
# (its arch list includes sm_120, so the 5090 works), triton 3.8.0, flashinfer 0.7.3,
# transformers 5.22.2, and the frontend stack (fastapi, uvicorn, jinja2). So this layer
# only adds the dev/test tools and drops the repo in.
#
# IMPORTANT: `deploy/bin/rsinfer` prefers `uv run` when no venv is active, and `uv run`
# would resync the project and try to install the torch 2.11 the pyproject pins, which
# conflicts with the image's 2.14. We therefore pin the interpreter with RSINFER_PYTHON
# (set in the compose file and in every start script).
FROM vllm/vllm-openai:v0.34.0

# Repo layout inside the image: /opt/rsinfer is the checkout (the engine source tree,
# `deploy/`, tests). The workspace that the packages install into is a volume, so it
# survives rebuilds and can be inspected from the host.
COPY . /opt/rsinfer

# Dev/test tools only. Runtime deps (msgspec, pyzmq, torch, transformers, fastapi, ...)
# are already present in the base image; installing them again risks pulling the wrong
# torch. `pkg verify` runs pyright and the package's own pytest.
#
# Pass the proxy as build args (docker build does not inherit the host environment):
#   docker compose ... build --build-arg http_proxy=$http_proxy --build-arg https_proxy=$https_proxy
ARG http_proxy
ARG https_proxy
# This host's proxy MITMs TLS and is flaky (intermittent WRONG_VERSION_NUMBER), and the
# base image does not trust its certificate, so pip needs the hosts marked trusted and a
# few retries. Best-effort: the engine runs without these; they are only for `pkg verify`
# / the package's own pytest. A failure here must not break the image.
RUN for i in 1 2 3 4 5; do \
        pip install --no-cache-dir --retries 5 --timeout 60 \
            --trusted-host pypi.org --trusted-host files.pythonhosted.org --trusted-host pypi.python.org \
            "pyright>=1.1.390" "pytest>=8" "pytest-timeout>=2.3" \
            "pytest-xdist>=3.5" "hypothesis>=6.100" "httpx>=0.27" && break; \
        echo "pip attempt $i failed; retrying"; sleep 3; \
    done || echo "warning: dev/test tools not installed; the engine still runs"

# The dev group's transformers pin (5.22.1) is only for the repo's unit tests; the base
# already has a newer 5.22.2 that matches the vLLM baseline. Keep the base's.
WORKDIR /opt/rsinfer

# Default: drop into a shell. docker-compose overrides this with the start script.
CMD ["bash"]
