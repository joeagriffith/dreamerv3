# On-Prem Ray Cluster Reference

This document describes the existing on-prem Ray cluster that can be reused for DreamerV3 training. The cluster is already running and managed by the `codeca` project — you are sharing it, not owning it.

## Quick Start

### Connecting from Python

```python
from ray.job_submission import JobSubmissionClient

client = JobSubmissionClient("http://100.78.208.119:8265")
```

Or to submit a job with dependency and namespace isolation:

```python
import ray

ray.init(
    address="ray://100.78.208.119:10001",
    namespace="dreamer",
    runtime_env={
        "pip": ["dreamerv3", "crafter", "jax[cuda12]"],  # adjust as needed
        "working_dir": ".",
    },
)
```

### Key Addresses

| Resource | Address |
|----------|---------|
| **On-prem Ray Dashboard / Jobs API** | `http://100.78.208.119:8265` |
| **Ray GCS (head)** | `100.78.208.119:6379` |
| **Ray Client Server** | `100.78.208.119:10001` |

All IPs are **Tailscale** addresses (100.x.x.x). Your machine must be on the same Tailscale network to reach them.

### Environment Variable

If you want to follow the same convention as codeca, set:

```bash
export RAY_ADDRESS_ONPREM=http://100.78.208.119:8265
```

## Cluster Topology

```
On-prem head (100.78.208.119)
  - Ray port: 6379
  - Dashboard: 8265
  - GPUs: 1 (NVIDIA Jetson AGX Orin or similar)
  |
  +-- On-prem worker(s)
        - GPUs: 1 each
        - Connect to head at 100.78.208.119:6379
        - Platform tags: jetson_orin_agx, jetson_orin_nano
```

The head node doubles as a worker (it advertises 1 GPU). Additional workers may be attached.

## Important Details

### Ray Version

The cluster runs **Ray 2.53.0**. Your DreamerV3 environment should install the same major version to avoid protocol mismatches:

```bash
pip install ray[default]==2.53.0
```

### Namespace Isolation

Use a dedicated Ray namespace so your jobs don't collide with codeca jobs:

```python
ray.init(address="ray://100.78.208.119:10001", namespace="dreamer")
```

### Runtime Environment Isolation

The cluster's base environment has PyTorch and codeca dependencies. DreamerV3 needs JAX/TF + Crafter — use a `runtime_env` to isolate:

```python
runtime_env = {
    "pip": [
        "dreamerv3",
        "crafter",
        # add your deps here
    ],
    "working_dir": "/path/to/your/dreamerv3/repo",
    "env_vars": {
        "JAX_PLATFORMS": "gpu",
    },
}
```

### GPU Contention

The cluster has limited GPUs (1 on head + workers). Ray's scheduler will queue jobs when GPUs are fully allocated — it won't double-book. But be aware:
- A long DreamerV3 run will block codeca training jobs (and vice versa)
- Declare GPU requirements explicitly: `@ray.remote(num_gpus=1)`
- Check current utilization on the dashboard before submitting long jobs

### Authentication

The cluster uses a Ray API token for job submission:

```
RAY_API_TOKEN=d78a19d5f8beb1f0b90efd419de842ebaf6b8685db7cc45af4f9d81b071a2a58
```

Set this as an environment variable if the cluster has token auth enabled.

### Dashboard

Open `http://100.78.208.119:8265` in a browser (requires Tailscale) to:
- View running/queued jobs
- Monitor GPU/CPU/memory utilization
- Inspect logs for running jobs

## Networking Prerequisites

1. **Tailscale** must be installed and authenticated on your dev machine
2. Verify connectivity: `curl http://100.78.208.119:8265/api/version`
3. If that fails, check `tailscale status` to confirm the head node is online

## Submitting a Job (Jobs API)

```bash
ray job submit \
  --address http://100.78.208.119:8265 \
  --runtime-env-json '{"pip": ["dreamerv3", "crafter"], "working_dir": "."}' \
  --entrypoint "python train.py" \
  -- --task crafter --method dreamer_v3
```

## Other Clusters (FYI)

These exist but are for codeca use — listed here for awareness only:

| Cluster | Address | Notes |
|---------|---------|-------|
| US-East-1 (EC2) | `http://100.120.204.81:8265` | Autoscaled g7e/g6e GPU workers |
| US-East-2 (EC2) | `http://100.109.52.106:8265` | Autoscaled g7e/g6e GPU workers |
| Benchmark | `http://100.95.63.94:8265` | Dedicated to benchmark runs |
