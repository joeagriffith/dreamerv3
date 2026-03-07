# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

Reimplementation of DreamerV3, a model-based reinforcement learning algorithm. Uses JAX for neural network computation and the `ninjax` module system (not Flax/Haiku). Requires Python 3.11+.

## Commands

### Setup
```sh
pip install -U -r requirements.txt  # JAX must be installed separately first
```

### Training
```sh
# Crafter (default benchmark)
python dreamerv3/main.py --configs crafter --logdir ~/logdir/{timestamp} --run.train_ratio 512

# Debug mode (small model, CPU, fast iteration)
python dreamerv3/main.py --configs crafter debug --logdir ~/logdir/{timestamp}

# Override any config value via flags
python dreamerv3/main.py --configs crafter --jax.platform cpu --batch_size 8
```

### Tests
```sh
# Tests are in embodied/tests/, run with pytest
pytest embodied/tests/test_train.py          # single test file
pytest embodied/tests/test_train.py -k test_run_loop  # single test
```

### Remote execution (Ray cluster)
```sh
source .venv/bin/activate  # local venv has ray[default]==2.54.0

# On-prem cluster (default)
python scripts/submit_crafter.py --follow
python scripts/submit_crafter.py --debug --follow

# EC2 autoscaling clusters (g7e instances, RTX Pro Server 6000)
python scripts/submit_crafter.py --cluster us-east-1 --follow
python scripts/submit_crafter.py --cluster us-east-2 --follow
```
- `--cluster` flag: `onprem` (default), `us-east-1`, `us-east-2`
- EC2 clusters autoscale g7e instances on demand (RTX Pro Server 6000, Blackwell)
- `working_dir` in submit script must be `"."` (repo root). Using `".."` uploads the entire parent directory.
- `runtime_env.pip` creates an isolated venv on the worker — include all deps there.
- Check/stop jobs via Python `JobSubmissionClient`, NOT `ray` CLI (CLI doesn't work with HTTP address).
- Pin to a specific node: `entrypoint_resources={"node:<ip>": 0.001}`
- See `RAY_CLUSTER.md` for hardware details and JAX/Blackwell compatibility.

## Architecture

### Two-layer structure

The codebase is split into two packages that live side by side:

- **`dreamerv3/`** — The DreamerV3 algorithm itself (agent, world model, config)
- **`embodied/`** — Reusable RL infrastructure (environments, replay, training loops, JAX utilities)

`dreamerv3/main.py` wires these together: it reads `configs.yaml`, constructs an agent/env/replay/logger, and dispatches to a training script in `embodied/run/`.

### Agent hierarchy

`dreamerv3/agent.py:Agent` subclasses `embodied/jax/agent.py:Agent`, which subclasses `embodied/core/base.py:Agent`. The JAX agent layer uses `__new__` to wrap the model: the subclass defines `policy()`, `train()`, `loss()`, `report()` methods with JAX arrays, and the wrapper handles JIT compilation, sharding, checkpointing, and numpy↔JAX conversion.

Key agent methods:
- `init_policy/init_train/init_report(batch_size)` — return initial carry state
- `policy(carry, obs, mode)` → `(carry, act, out)` — single-step inference
- `train(carry, data)` → `(carry, outs, metrics)` — one gradient step
- `loss(carry, obs, prevact, training)` — computes world model + imagination losses

### World model components (dreamerv3/)

- **Encoder** (`rssm.py:Encoder`) — maps observations to tokens
- **RSSM** (`rssm.py:RSSM`) — recurrent state-space model (deterministic + stochastic state)
- **Decoder** (`rssm.py:Decoder`) — reconstructs observations from latent state
- **Heads** (`embodied/jax/heads.py`) — MLPHead for reward, continuation, policy, value

### Module system: ninjax

All neural network modules subclass `ninjax.Module` (not Flax/Haiku). Parameters are managed implicitly via `nj.seed()`, `nj.scope()`. The optimizer calls `self.opt(self.loss, ...)` which handles forward pass, gradient computation, and parameter updates through ninjax.

### Training loop (`embodied/run/`)

- `train.py` — Single-process train loop (env stepping + gradient updates interleaved)
- `train_eval.py` — Train + separate evaluation
- `parallel.py` — Distributed training with separate env/replay/learner processes via `portal`

The training loop uses `embodied.Driver` to step environments and `elements.when.Ratio` to control the train-to-env step ratio (`train_ratio`).

### Config system

All hyperparameters are in `dreamerv3/configs.yaml`. The `defaults` block contains all options. Named config blocks (e.g., `crafter`, `atari`, `debug`, `size50m`) override specific values. Multiple configs can be stacked: `--configs crafter size50m`. Config values use regex-based pattern matching for nested overrides (e.g., `.*\.units: 64` sets units everywhere).

**Flag parsing gotcha:** `elements.Flags` parses lists as comma-separated without brackets: `--logger.outputs jsonl,scope,wandb`. Do NOT use brackets — they become part of the value and break things.

### Key external packages

- **`elements`** — Config management, logging (WandB, TensorBoard, JSONL, Scope), timers, counters
- **`ninjax`** — JAX module system for parameter management
- **`portal`** — Process communication for distributed training
- **`granular`** — Replay buffer storage backend

## Wandb

Entity: `joeagriffith-home`, Project: `DreamerV3`. Enabled via `--logger.outputs jsonl,scope,wandb`. Needs `wandb[media]` pip extra for video logging.