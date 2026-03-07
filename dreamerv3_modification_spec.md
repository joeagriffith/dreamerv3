# DreamerV3 Modification: Multi-Horizon Future Observation Prediction

## Overview

This document specifies modifications to the DreamerV3 codebase to replace the decoder reconstruction loss with a **multi-horizon future observation prediction** objective for training the encoder. The goal is to optimise the encoder to encode only information that is predictive of future states, rather than preserving pixel-level detail for reconstructing the current frame.

### Repository

Fork from: https://github.com/danijar/dreamerv3  
Language: Python / JAX  
Entry point: `dreamerv3/main.py`  
Config: `dreamerv3/configs.yaml`  
Target environment: Crafter (`--configs crafter`)

### Hardware

Single NVIDIA RTX 5090 (32GB VRAM). The default 200M model fits comfortably.

---

## Background: What We're Changing and Why

In baseline DreamerV3, the encoder is trained partly by a **decoder reconstruction loss**: encode observation x_t into latent state z_t, then decode (h_t, z_t) back to x_t. This forces the encoder to preserve pixel-level detail (sky colour, texture noise, etc.) that is irrelevant to control.

We replace this with a **future observation prediction loss**: encode x_t into z_t, roll forward through the dynamics model for k steps, then predict the observation x_{t+k} from the rolled-forward state h_{t+k}. This forces the encoder to capture only information that is relevant to predicting how the world will evolve.

We use **multiple prediction horizons** k ∈ {1, 5, 15} simultaneously, so the encoder receives gradient signal from both short-term dynamics and longer-term structural prediction.

### Key Properties

- **No representation collapse risk**: the target is a real future observation, not a latent vector that could trivially converge to a constant.
- **No noise encoding**: future noise is inherently unpredictable, so the encoder learns to discard it.
- **Stop-gradient through dynamics**: the dynamics model is frozen for the purpose of this loss. Gradients flow from the prediction error back into the encoder only, not through the k-step dynamics chain. This avoids expensive BPTT and memory issues.

---

## Architecture: What Stays and What Changes

### Unchanged Components

| Component | Description | Notes |
|-----------|-------------|-------|
| RSSM dynamics model | Predicts h_{t+1} from (h_t, z_t, a_t) | Still trained via KL, reward, continue losses |
| Encoder | Maps observation x_t → posterior z_t | Still produces posterior; training signal changes |
| Reward head | Predicts reward from (h_t, z_t) | Unchanged |
| Continue head | Predicts episode termination from (h_t, z_t) | Unchanged |
| KL loss (both sides) | Dynamics loss + representation loss | Unchanged |
| Actor-critic | Trained on imagined trajectories | Unchanged |
| Replay buffer | Stores experience sequences | Sequence length must increase (see below) |

### Removed Components

| Component | Description |
|-----------|-------------|
| Decoder (observation reconstruction) | Network that reconstructs x_t from (h_t, z_t). **Remove entirely.** |
| Reconstruction loss | The loss term comparing decoded x̂_t to x_t. **Remove entirely.** |

### New Components

| Component | Description |
|-----------|-------------|
| Future observation predictor | Network that predicts x_{t+k} from h_{t+k}. Can reuse the same architecture as the removed decoder. |
| Multi-horizon prediction loss | Sum of prediction losses at k=1, k=5, k=15 |

---

## Detailed Implementation Steps

### Step 1: Increase Batch Sequence Length

DreamerV3 samples fixed-length subsequences from the replay buffer for training. The sequence length must be increased to accommodate the maximum prediction horizon (k=15).

**File:** `dreamerv3/configs.yaml`

Find the `batch_length` (or equivalent sequence length parameter) for the Crafter config. Increase it by the maximum k value (15). For example, if the default batch_length is 64, set it to 79 (64 + 15).

This ensures that for every training subsequence, there are valid future observations at t+15 to serve as prediction targets.

**Important:** Double-check that the replay buffer and data loading correctly provide the extended sequences. The environment interaction loop should already store full episodes, so this change should only affect how subsequences are sampled for training.

### Step 2: Remove the Decoder and Reconstruction Loss

Locate the decoder network and its associated reconstruction loss in the world model training.

**Key files to look at:**
- `dreamerv3/agent.py` — likely contains the world model class
- `dreamerv3/nets.py` — likely contains network definitions
- The world model loss function — likely in `agent.py` or a dedicated loss module

**Actions:**
1. Remove or comment out the decoder network instantiation.
2. Remove or comment out the reconstruction loss term from the world model's total loss.
3. Ensure no other code paths depend on the decoder (e.g., video logging / visualisation). If visualisation code calls the decoder, either remove those logging calls or gate them behind a config flag.

**Do NOT remove:** the reward predictor head, the continue predictor head, or the KL loss. These all remain.

### Step 3: Add the Future Observation Predictor

Create a new prediction network. This network takes the rolled-forward recurrent state h_{t+k} and predicts observation x_{t+k}.

**Architecture:** Use the same architecture as the removed decoder. It takes the same input shape (the recurrent state h) and produces the same output shape (predicted observation). You can literally copy the decoder class and rename it, or repurpose the existing decoder code.

**Important distinction:** The old decoder took **(h_t, z_t)** and predicted **x_t** (current reconstruction). The new predictor takes only **h_{t+k}** (no z_{t+k}, since we don't have a posterior at the future timestep — we only have the prior, but we're using the recurrent state directly) and predicts **x_{t+k}** (future observation).

Clarification on inputs: during training, the dynamics rollout from the current (h_t, z_t) through k steps of actions produces a sequence of recurrent states. At each step, the dynamics model produces a new h and a prior distribution over z. For the prediction head, use h_{t+k} directly. If the existing decoder architecture expects both h and z, you can sample z from the prior at step t+k. See Step 4 for critical details on gradient flow — the dynamics model's **parameters** must be frozen but the **activations** (h, z) must carry gradients back to the encoder.

### Step 4: Implement the Multi-Horizon Prediction Loss

This is the core change. The goal is to give the **encoder** a direct training signal that rewards it for encoding information useful for predicting future observations. Getting the gradient flow right is critical.

#### Gradient Flow: What We Want

The intended gradient path is:

```
prediction_loss(x̂_{t+k}, x_{t+k})
  → prediction head parameters (UPDATED)
  → h_{t+k} (activation, gradients flow through)
  → dynamics rollout for k steps (activations carry gradients, but dynamics model PARAMETERS are NOT updated by this loss)
  → h_t, z_t (activations, gradients flow through)
  → encoder parameters (UPDATED)
```

The encoder learns: "encode information from x_t such that, after being rolled forward k steps by the dynamics model, the resulting state can accurately predict x_{t+k}."

The dynamics model is NOT updated by this loss — it has its own training signal (KL, reward, continue). We freeze its parameters for this loss path so it acts as a fixed transformation that the encoder must learn to work through.

#### Why NOT to Stop-Gradient on h_{t+k} Activations

Do NOT use `jax.lax.stop_gradient(h_{t+k})` on the activation tensor. If you do, no gradients from the prediction loss reach the encoder at all. The prediction head would learn in isolation, and the encoder would receive zero future-prediction signal. This defeats the entire purpose of the change.

#### Implementation: Dynamics-Parameter Stop-Gradient

The correct approach is to freeze the **dynamics model's parameters** during the prediction loss backward pass, while allowing gradients to flow through the **activations** (h and z values) of the rollout.

In JAX, there are several ways to achieve this:

**Option A: Separate parameter-frozen rollout function**

Create a version of the dynamics rollout where the dynamics model's parameters are wrapped in `jax.lax.stop_gradient`, but the state tensors (h, z) are not:

```python
def frozen_dynamics_step(dynamics_params, h, z, action):
    """One step of dynamics with frozen parameters."""
    frozen_params = jax.lax.stop_gradient(dynamics_params)
    # Call dynamics model using frozen_params but with live h, z, action
    h_next, z_prior_next = dynamics_forward(frozen_params, h, z, action)
    return h_next, z_prior_next

# Roll forward k steps with frozen dynamics
h_current = h_t  # live tensor, has gradient path to encoder
for i in range(k):
    z_current = sample_from_prior(h_current)  # sample z from prior
    h_current = frozen_dynamics_step(dynamics_params, h_current, z_current, actions[t+i])

h_t_k = h_current  # gradients flow through this back to encoder
x_hat = prediction_head(h_t_k)  # prediction head params ARE updated
loss_k = loss_fn(x_hat, x_{t+k})
```

**Option B: Use `jax.closure_convert` or functional transforms**

If the dynamics model is implemented as a class with internal parameters, you may need to extract its parameters and call it functionally. Look at how DreamerV3's codebase structures its modules — JAX/Haiku/Flax all have patterns for calling modules with explicit parameter arguments.

**Option C: Dual backward passes**

Compute the full sequence rollout once (as baseline DreamerV3 already does). Use this rollout for the standard KL/reward/continue losses with normal gradient flow. Then, for the prediction loss only, recompute a separate k-step rollout from each timestep with dynamics parameters frozen. This uses more compute but keeps the two gradient paths cleanly separated.

**Recommended: Option A or C.** Option A is most efficient. Option C is safest if the codebase makes it hard to extract dynamics parameters cleanly. Option B depends on the specific JAX module system used.

#### The Forward Pass (Pseudocode)

```
For each timestep t in the batch (up to batch_length - max_k):
    1. Encode x_t to get posterior z_t (standard encoder forward pass)
    2. Compute h_t from the RSSM (standard dynamics step using z_t)
    3. For each k in [1, 5, 15]:
        a. Starting from (h_t, z_t), roll forward k steps through the
           dynamics model with FROZEN DYNAMICS PARAMETERS:
           - Use actions a_t, a_{t+1}, ..., a_{t+k-1} from the replay data
           - At each intermediate step, sample z from the prior
           - Activations (h, z) carry gradients throughout
           - Obtain h_{t+k} (live tensor with gradient path back to encoder)
        b. Predict x̂_{t+k} = prediction_head(h_{t+k})
        c. Compute loss_k = loss_fn(x̂_{t+k}, x_{t+k})
    4. Total prediction loss for this timestep:
       loss_t = w_1 * loss_1 + w_5 * loss_5 + w_15 * loss_15
```

#### What Each Component Learns From This Loss

| Component | Updated by prediction loss? | What it learns |
|-----------|---------------------------|----------------|
| Encoder | YES | Encode information from x_t that is useful for predicting future observations k steps ahead |
| Dynamics model | NO (parameters frozen) | Nothing from this loss; trained separately by KL/reward/continue |
| Prediction head | YES | Predict future observations from rolled-forward recurrent states |

#### Memory Considerations

The k-step rollout with live gradients requires storing intermediate activations for backpropagation. For k=15, this means 15 steps of RSSM state stored in memory. This is modest — the RSSM hidden state is small compared to the observation. On a 32GB RTX 5090, this should not be an issue.

If memory does become tight (unlikely), use **gradient checkpointing** (`jax.checkpoint` / `jax.remat`) on the rollout loop to trade compute for memory. This recomputes intermediate activations during the backward pass instead of storing them.

**Loss weighting:** Start with equal weights: w_1 = w_5 = w_15 = 1.0. Make these configurable in the config yaml so they can be swept later.

**Loss function:** Use the same loss type as the original decoder reconstruction loss (likely MSE or a distribution-based loss like the symlog MSE used in DreamerV3). Check what `dec.spaces` and the image decoder use and replicate it.

### Step 5: Update the Total World Model Loss

The world model's total loss should now be:

```
total_loss = kl_loss (dynamics + representation)
           + reward_prediction_loss
           + continue_prediction_loss
           + future_observation_prediction_loss  (NEW, replaces reconstruction)
```

Ensure the new prediction loss has a configurable weight coefficient (default 1.0) in the config yaml, matching the scale of the removed reconstruction loss.

### Step 6: Add Config Options

Add the following to `dreamerv3/configs.yaml`:

```yaml
# Multi-horizon future observation prediction
future_pred:
  horizons: [1, 5, 15]          # prediction horizons (k values)
  weights: [1.0, 1.0, 1.0]      # loss weight per horizon
  loss_scale: 1.0                # overall scale of prediction loss
```

### Step 7: Handle Edge Cases

**Sequence boundaries:** When rolling forward k steps from timestep t, ensure you don't cross episode boundaries. If the episode terminates before t+k, either:
- Skip this prediction for that k at that timestep (mask it out of the loss), OR
- Use a mask based on the `continue` flags to zero out the loss for timesteps beyond episode termination.

The second approach is cleaner. Multiply each per-timestep prediction loss by the product of continue flags from t to t+k-1.

**Batch dimension:** All of this should be vectorised across the batch dimension. The existing codebase already processes batches of sequences in parallel — the new prediction loss should follow the same pattern.

### Step 8: Update Logging and Visualisation

- Remove any logging that depends on the decoder (e.g., reconstructed video frames).
- Add logging for the prediction loss at each horizon (loss_k1, loss_k5, loss_k15) so you can monitor them independently.
- Optionally, log predicted future frames at each horizon for qualitative inspection — this can help diagnose whether the prediction head is learning something meaningful.

---

## Verification Checklist

After implementation, verify the following before running full Crafter training:

1. **Smoke test on a short run:** Run for ~1000 steps with `--configs crafter` and the `debug` config block. Check that:
   - Training loop runs without errors
   - All loss terms are being computed and logged
   - Prediction losses at all three horizons are decreasing
   - Reward and KL losses behave similarly to baseline

2. **Gradient flow check:** Add a temporary assertion or print to verify that:
   - The encoder's parameters have non-zero gradients from the prediction loss. This confirms the dynamics-parameter stop-gradient is working and gradients are flowing through the rollout activations back to the encoder.
   - The dynamics model's parameters have zero gradients from the prediction loss specifically (they should still have gradients from KL/reward/continue). This confirms the dynamics parameters are correctly frozen for the prediction loss path.
   - The prediction head's parameters have non-zero gradients. This confirms the prediction head is learning.

3. **Memory check:** Verify that GPU memory usage is within the 32GB of the RTX 5090. The k-step rollout with live gradients requires storing intermediate activations for backprop (15 steps of RSSM state for k=15). This should be modest, but monitor peak memory. If tight, apply `jax.checkpoint` / `jax.remat` on the rollout loop.

4. **No decoder references:** Search the codebase for any remaining references to the decoder or reconstruction loss. Ensure nothing crashes due to missing decoder.

---

## Training Runs

### Run 1: Baseline (Machine 1)

```bash
python dreamerv3/main.py \
  --logdir ~/logdir/baseline/{timestamp} \
  --configs crafter \
  --run.train_ratio 32
```

Expected training time: ~3-5 hours on RTX 5090.

### Run 2: Multi-Horizon Future Prediction (Machine 2)

```bash
python dreamerv3/main.py \
  --logdir ~/logdir/future_pred/{timestamp} \
  --configs crafter future_pred \
  --run.train_ratio 32
```

Expected training time: ~3-5 hours on RTX 5090 (possibly ~10-15% slower due to multi-horizon prediction).

### Metrics to Compare

| Metric | Where to Find | What to Look For |
|--------|--------------|------------------|
| Achievement unlock curves | Crafter's built-in metrics | More/faster achievements = better exploration |
| Episode return over time | Standard RL logging | Should be comparable or better than baseline |
| Episode length over time | Standard RL logging | Longer episodes = better survival |
| Prior-posterior KL over time | World model logging | Should decrease; if stuck high, encoder may be unstable |
| Prediction loss per horizon | New logging | Should decrease; k=15 should be higher than k=1 |

---

## Files Likely Requiring Changes

| File | Changes |
|------|---------|
| `dreamerv3/configs.yaml` | Add future_pred config block; increase batch_length |
| `dreamerv3/agent.py` | Remove decoder/recon loss; add prediction head and multi-horizon loss |
| `dreamerv3/nets.py` | Add future observation predictor network (can copy decoder architecture) |
| World model loss function | Replace reconstruction term with multi-horizon prediction term |
| Logging/eval code | Remove decoder-dependent visualisation; add prediction loss logging |

---

## Summary of the Change

**Remove:** Decoder network + reconstruction loss (predict current x_t from current state)

**Add:** Future observation predictor + multi-horizon prediction loss (predict future x_{t+k} from rolled-forward state h_{t+k}, with k ∈ {1, 5, 15}, dynamics model parameters frozen but activations carry gradients back to encoder)

**Keep everything else the same:** RSSM dynamics, encoder, KL loss, reward head, continue head, actor-critic, replay buffer.

This is a surgical change — one loss term swapped, one network swapped, sequence length extended. The rest of the architecture and training loop is untouched.
