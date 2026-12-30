ARG PYTHON_VERSION=3.14
FROM python:${PYTHON_VERSION}-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/workspace/src \
    DATA_DIR=/workspace/data

COPY requirements.txt /opt/requirements.txt
RUN python -m pip install --no-cache-dir -r /opt/requirements.txt \
    && python -m pip check \
    && python -m pip freeze > /opt/requirements.resolved.txt

ARG APP_UID=1000
ARG APP_GID=1000
RUN groupadd --gid ${APP_GID} coursework \
    && useradd --uid ${APP_UID} --gid ${APP_GID} --create-home coursework \
    && mkdir -p /workspace/src /workspace/data \
    && chown -R coursework:coursework /workspace
RUN python -m ipykernel install --sys-prefix --name advanced-ai-docker \
    --display-name "Python (Advanced AI Docker)"

USER coursework
WORKDIR /workspace/src
EXPOSE 8888
CMD ["python", "-m", "jupyterlab", "--ip=0.0.0.0", "--port=8888", "--no-browser", "--ServerApp.root_dir=/workspace", "--ServerApp.port_retries=0"]
