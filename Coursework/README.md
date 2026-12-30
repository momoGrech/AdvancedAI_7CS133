# Advanced AI coursework container

A Python 3.14 and JupyterLab development container, using the same general
approach as the RAG notebook container.

```text
Coursework/
├── src/                 # Python scripts and notebooks
├── data/                # Datasets and generated data (ignored by Git)
├── Dockerfile
├── compose.yaml
└── requirements.txt
```

The host `src/` folder is mounted at `/workspace/src` and `data/` at
`/workspace/data`. Changes appear immediately on both sides and persist when the
container is stopped, removed, or rebuilt. Neither folder is baked into the image.

## Start

The notebook service uses an NVIDIA GPU. It requires Docker Engine, Docker
Compose 2.30 or later, an NVIDIA driver and the NVIDIA Container Toolkit configured
for Docker. Save open notebooks before rebuilding, as replacing the container
resets running kernels. From the `Coursework` directory, run:

```bash
docker compose up -d --build --wait
docker compose exec notebook jupyter server list
```

Open <http://localhost:8889/lab> and enter the token shown by the second command.
The server list shows the container port, `8888`; use host port `8889` in your
browser. JupyterLab shows both folders; save scripts and notebooks in `src/`.
Select the **Python (Advanced AI Docker)** kernel.

The port is bound to the local computer and Jupyter's default token authentication
is enabled. Port `8889` avoids the RAG notebook's `8888` default.

## Work with source and data

Open a container shell or run a script stored in `src/`:

```bash
docker compose exec notebook bash
docker compose exec notebook python example.py
```

The shell starts in `/workspace/src`. In scripts and notebooks, use the provided
data path to avoid depending on the current working directory:

```python
import os
from pathlib import Path

data_dir = Path(os.environ["DATA_DIR"])
# Example: text = (data_dir / "input.txt").read_text()
```

Add Python packages to `requirements.txt` and rebuild:

```bash
docker compose up -d --build --wait
```

Packages installed manually in a running container are lost when it is recreated.
Resolved package versions are recorded in `/opt/requirements.resolved.txt` inside
the image.

## Verify GPU access

The service requests the host GPUs and allows 1 GB of shared memory for
data loader workers. In the **Python (Advanced AI Docker)** kernel, run:

```python
import torch
import torchvision

print(torch.__version__, torchvision.__version__, torch.version.cuda)
print(torch.cuda.get_device_name(0))
x = torch.ones((256, 256), device="cuda")
print((x @ x)[0, 0].item())  # 256.0
```

The matrix multiplication runs on the GPU. Training code must also move
the model and each batch to the same CUDA device.

## Configure and stop

Optionally copy `.env.example` to `.env` to change the host port or user/group IDs.
The defaults match host UID/GID `1000`. For another Linux user, set `APP_UID` and
`APP_GID` to the values from `id -u` and `id -g`, then rebuild.

```bash
docker compose ps
docker compose stop
docker compose start
docker compose down
```

`stop` pauses the service; `start` resumes it. `down` removes the container and
project network. The local `src/` and `data/` folders remain intact. After `down`,
start again with `docker compose up -d --wait`.

Reference: [Jupyter Server authentication](https://jupyter-server.readthedocs.io/en/stable/operators/security.html).
