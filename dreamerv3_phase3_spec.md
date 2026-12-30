# DreamerV3 Modification: Prior-Posterior KL as Intrinsic Exploration Reward

## Overview

This document specifies modifications to the DreamerV3 codebase to replace **entropy regularization** in the actor's objective with a **prior-posterior KL divergence intrinsic reward** signal. The goal is to reward the agent for taking actions that lead to states where it "changes its mind" — where the observation provides significant new information that updates the latent state beyond what the dynamics model predicted.

This is Phase 3 of the experiment plan. It modifies the **actor-critic training** only. The world model (encoder, decoder, dynamics, reward/continue heads) is completely unchanged from baseline DreamerV3.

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

In baseline DreamerV3, the actor optimises:

```
maximize E[return] + α * H(π)
```

The entropy term H(π) encourages exploration by penalising the policy for becoming too deterministic. It applies uniform pressure — the actor is pushed to spread probability mass across actions regardless of whether those actions lead to informative states. The weighting α must be carefully scaled (DreamerV3 does this automatically via return normalization, but it's still a blunt instrument).

We replace this with:

```
maximize E[return + β * KL[posterior ‖ prior]]
```

The KL term KL[posterior_t ‖ prior_t] measures how much the observation at timestep t changed the agent's belief about the current state. A high KL means the dynamics model predicted one thing and the actual observation revealed something different — the agent encountered genuinely new information. By adding this as an intrinsic reward, the agent is incentivised to seek out states where it will learn something new.

### Key Properties

- **Self-annealing:** Early in training, the world model is poor, so KL is high everywhere and the agent explores broadly. As the model improves, familiar states produce low KL, pushing the agent toward the frontier of unexplored states. Eventually the extrinsic reward dominates naturally.
- **Death avoidance:** A dead agent receives no more observations, so its cumulative future KL drops to zero. The agent has an intrinsic incentive to survive in order to keep encountering informative states.
- **No action-space bias:** Unlike entropy regularization (which depends on action dimensionality and distribution), KL surprise is defined in state space and doesn't care about the action representation.

---

## Architecture: What Stays and What Changes

### Unchanged Components

| Component | Notes |
|-----------|-------|
| Encoder | Unchanged |
| Decoder + reconstruction loss | Unchanged (this is Phase 3 only, not combined with Phase 2) |
| RSSM dynamics model | Unchanged |
| Reward head | Unchanged |
| Continue head | Unchanged |
| KL loss (both sides) | Unchanged — this is a world model training loss, separate from the actor reward |
| Critic | Architecture unchanged, but it now estimates value under the modified reward signal |
| Replay buffer, environment loop | Unchanged |

### Modified Components

| Component | What Changes |
|-----------|-------------|
| Actor objective | Entropy regularization term removed, replaced with KL intrinsic reward |
| Reward signal for imagination training | Augmented with prior-posterior KL at each imagined timestep |

---

## Detailed Implementation Steps

### Step 1: Understand the Existing Actor Objective

Before modifying, trace through the existing actor training code to understand:

1. Where the entropy regularizer is applied to the actor loss.
2. How the entropy coefficient is scaled (DreamerV3 uses automatic return normalization — find this).
3. Where imagined trajectories are rolled out for actor-critic training.
4. How rewards are constructed during imagination.

**Key files to look at:**
- `dreamerv3/agent.py` — likely contains actor-critic training logic
- `dreamerv3/nets.py` — actor/critic network definitions
- Look for terms like `entropy`, `ent_scale`, `actor_loss`, or similar

The actor loss in DreamerV3 is typically something like:

```python
actor_loss = -return_estimate + entropy_scale * (-entropy)
```

or equivalently, the actor maximises `return_estimate + entropy_scale * entropy`.

### Step 2: Compute Prior-Posterior KL During Imagination

During imagination training, the actor rolls out trajectories inside the world model. At each imagined timestep, the dynamics model produces a **prior** distribution over z_t. In standard imagination, there is no posterior because there are no real observations — the agent is dreaming.

**This is the critical design decision:** During imagination, we don't have real observations, so we can't compute the actual posterior. We need the KL signal to come from somewhere.

There are two approaches:

#### Approach A: Use KL from Real Training Data (Recommended)

During world model training on real replay data, the prior-posterior KL is already computed at every timestep (it's part of the KL loss). Instead of using this KL only for the world model loss, also store it or recompute it and use it as an **augmented reward** that gets written into the replay buffer alongside the extrinsic reward.

The actor-critic then trains on imagined trajectories using a reward signal that already includes the KL bonus from real experience. The reward head learns to predict `r_ext + β * KL` as a combined signal.

**Implementation:**

1. During environment interaction, at each real timestep, compute KL[posterior ‖ prior].
2. Augment the reward stored in the replay buffer: `r_augmented = r_extrinsic + β * KL_t`
3. The world model's reward head learns to predict r_augmented.
4. During imagination, the reward head naturally predicts rewards that include the expected surprise, so the actor learns to seek informative states.

**Pros:** Simple. No changes to imagination rollout. The reward head does the work of generalising the KL signal to imagined states.

**Cons:** The KL signal is baked into the reward at data-collection time. The reward head must learn to predict it, adding complexity to what it models. The β weighting is fixed at collection time and can't be adjusted without recollecting data.

#### Approach B: Train a Surprise Predictor Head (Recommended)

Add a new head to the world model that predicts the prior-posterior KL from the latent state. This head is trained on real data (where KL is computable) and then queried during imagination to provide an intrinsic reward estimate at each imagined timestep.

**Implementation:**

1. Add a new MLP head to the world model: `surprise_head(h_t, z_t) → predicted_KL_t`
2. During world model training on real data, train this head to predict the actual KL[posterior_t ‖ prior_t] at each timestep, using MSE or symlog MSE loss.
3. During imagination rollout, query the surprise head at each imagined timestep to get an estimated surprise reward.
4. Augment the imagined reward: `r_imagined = reward_head(h_t, z_t) + β * surprise_head(h_t, z_t)`
5. Actor-critic trains on these augmented imagined rewards.

**Pros:** Clean separation. β can be adjusted without retraining. The surprise head generalises the KL signal to imagined states via learned prediction. Extrinsic reward stays clean in the replay buffer.

**Cons:** Adds a small network and loss term. The surprise head might not generalise perfectly to imagined states.

#### Which Approach to Use

**Use Approach B.** It's cleaner, more modular, and lets you tune β without re-collecting data. The surprise head is a tiny MLP — negligible compute and memory overhead.

### Step 3: Remove Entropy Regularization

Locate the entropy term in the actor's loss function and remove it.

**What to look for in the code:**

```python
# Something like this exists in the actor loss computation:
entropy = policy.entropy()
actor_loss = -returns + ent_scale * (-entropy)
# or equivalently:
actor_loss = -(returns + ent_scale * entropy)
```

**Remove** the entropy term entirely. The actor loss should become simply:

```python
actor_loss = -returns
```

Where `returns` are now computed from the augmented reward (extrinsic + β * predicted_KL).

**Also remove** any entropy scaling / normalization machinery associated with it. DreamerV3 has logic to automatically scale the entropy coefficient relative to the return magnitude — this is no longer needed and should be removed to avoid dead code or unexpected interactions.

### Step 4: Implement the Surprise Predictor Head

#### Network Architecture

Add a small MLP to the world model that predicts KL values from latent states.

```python
# Pseudocode
class SurpriseHead:
    """Predicts prior-posterior KL from latent state."""
    # Architecture: match the reward head's architecture.
    # Input: concatenation of (h_t, z_t), same as reward/continue heads
    # Output: scalar predicted KL value
    # Activation: use symlog on the target KL values (KL can have high variance)
```

Use the same architecture as the existing reward prediction head — it takes the same input and produces a scalar output. The only difference is the target.

#### Training the Surprise Head

During world model training on real replay data, the KL[posterior_t ‖ prior_t] is already computed at every timestep for the KL loss. Use this value as the target:

```python
# During world model training:
kl_values = compute_kl(posterior, prior)  # already computed for KL loss

# Train surprise head
predicted_kl = surprise_head(h_t, z_t)
surprise_loss = loss_fn(predicted_kl, jax.lax.stop_gradient(kl_values))
```

**Stop gradient on the KL target:** The surprise head should learn to predict KL, not influence it. Stop gradient on `kl_values` so that the surprise head loss doesn't affect the encoder or dynamics model.

**Loss function:** Use symlog MSE (matching DreamerV3's approach for reward prediction). KL values can vary widely in magnitude, and symlog helps with this.

**Add this loss to the total world model loss:**

```
total_loss = kl_loss + reward_loss + continue_loss + reconstruction_loss + surprise_loss (NEW)
```

Give it a configurable weight coefficient (default 1.0).

### Step 5: Augment the Imagination Reward

During imagination rollout (where the actor-critic is trained), augment the reward at each imagined timestep:

```python
# During imagination rollout:
extrinsic_reward = reward_head(h_t, z_t)
intrinsic_reward = surprise_head(h_t, z_t)
total_reward = extrinsic_reward + beta * intrinsic_reward
```

Use `total_reward` for computing returns and training the actor-critic.

**The coefficient β** controls the exploration-exploitation tradeoff:
- High β → agent prioritises seeking surprise over extrinsic reward
- Low β → agent mostly follows extrinsic reward with mild exploration bias
- β = 0 → equivalent to no exploration signal (pure exploitation)

### Step 6: Add Config Options

Add the following to `dreamerv3/configs.yaml`:

```yaml
# Prior-posterior KL intrinsic exploration reward
exploration:
  use_kl_reward: true           # enable KL surprise as intrinsic reward
  beta: 0.1                     # weight of intrinsic reward relative to extrinsic
  surprise_head_layers: 4       # MLP layers for surprise predictor (match reward head)
  surprise_head_units: 512      # hidden units per layer (match reward head)
  surprise_loss_scale: 1.0      # weight of surprise head training loss
```

**Choosing β:** Start with β = 0.1. This is deliberately conservative — the KL signal should gently augment the extrinsic reward, not overwhelm it. If exploration seems insufficient, increase. If the agent ignores extrinsic reward and just seeks novelty, decrease.

**Important:** DreamerV3 normalises returns before computing actor gradients. Since the KL intrinsic reward is added to the extrinsic reward before return computation, it will be captured by this normalisation automatically. This means β's effective influence is relative to the extrinsic reward scale, which is exactly what you want.

### Step 7: Handle Edge Cases

**KL scale during training:** Early in training, KL values can be very large (the world model is poor, everything is surprising). The surprise head will initially predict high values everywhere, which could destabilise actor training. Mitigations:
- The symlog transform on the surprise head output compresses extreme values.
- DreamerV3's return normalisation will automatically scale down the influence of large KL-based rewards.
- If needed, clip the surprise head output to a reasonable range (e.g., [0, 10]) during imagination.

**KL floor:** The DreamerV3 world model uses "free bits" — a minimum KL below which no gradient is applied. The free-bits threshold should NOT affect the KL values used for the surprise head target. Use the raw KL[posterior ‖ prior] before any clamping as the training target for the surprise head. The free-bits mechanism is about world model training stability, not about measuring actual surprise.

**Imagination-only modification:** This change should only affect the actor training. During real environment interaction, the agent collects data using its current policy (which was trained with KL surprise). The actual rewards stored in the replay buffer remain the unmodified extrinsic rewards. Only during imagination does the reward get augmented.

### Step 8: Update Logging

Add the following metrics to logging:

| Metric | Description | What to Watch |
|--------|-------------|---------------|
| `kl_intrinsic_reward_mean` | Mean predicted KL surprise during imagination | Should decrease over training as world model improves |
| `kl_intrinsic_reward_std` | Std of predicted KL surprise during imagination | High std means agent sees mix of familiar/novel states |
| `surprise_head_loss` | Training loss of the surprise predictor | Should decrease, confirming the head learns |
| `total_imagined_reward_mean` | Mean of extrinsic + β * intrinsic during imagination | Compare scale of intrinsic vs extrinsic contribution |
| `actor_loss` | Actor loss (now without entropy term) | Should still decrease |
| `extrinsic_return` | Return from extrinsic reward only | Compare against baseline to ensure task performance |

**Remove** any logging of entropy-related metrics that no longer apply (entropy magnitude, entropy scale, etc.).

---

## Verification Checklist

After implementation, verify the following before running full Crafter training:

1. **Smoke test:** Run for ~1000 steps with `--configs crafter` and the `debug` config block. Check that:
   - Training loop runs without errors
   - Surprise head loss is computed and decreasing
   - Imagination rollout produces augmented rewards (extrinsic + intrinsic)
   - Actor loss is computed without entropy term

2. **No entropy residue:** Search the codebase for any remaining references to entropy regularization in the actor loss. Ensure it's fully removed, including any automatic scaling logic.

3. **Surprise head gradient isolation:** Verify that gradients from the surprise head loss do not flow into the encoder or dynamics model. The stop gradient on the KL target values should ensure this — add an assertion to confirm.

4. **KL target correctness:** Print out a few KL values used as surprise head targets. They should be positive, vary across timesteps (not constant), and be larger early in training than later.

5. **β sensitivity test:** Run a quick test with β = 0 to confirm it reproduces baseline behaviour (minus entropy). Then run with β = 0.1 to confirm the intrinsic reward is actually influencing the actor.

6. **Memory check:** Verify GPU memory usage is within 32GB. The surprise head is tiny and should add negligible overhead.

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

### Run 2: KL Intrinsic Exploration Reward (Machine 2)

```bash
python dreamerv3/main.py \
  --logdir ~/logdir/kl_exploration/{timestamp} \
  --configs crafter kl_exploration \
  --run.train_ratio 32
```

Expected training time: ~3-5 hours on RTX 5090 (negligible overhead from surprise head).

### Metrics to Compare

| Metric | What to Look For |
|--------|-----------------|
| Achievement unlock curves | More/earlier achievements = better exploration. Focus on later achievements (iron, diamond) that require deep exploration |
| Episode length over time | Longer episodes = better survival, validating death-avoidance hypothesis |
| Episode return (extrinsic only) | Should be comparable or better than baseline — if significantly worse, β may be too high |
| KL intrinsic reward over training | Should decrease as world model improves, confirming self-annealing property |
| Achievement coverage at end of training | Total number of distinct achievements unlocked across all seeds |
| State visitation diversity | If available from Crafter, measure how many unique tile types or map regions the agent visits |

---

## Files Likely Requiring Changes

| File | Changes |
|------|---------|
| `dreamerv3/configs.yaml` | Add exploration config block with β, surprise head architecture params |
| `dreamerv3/agent.py` | Remove entropy from actor loss; add surprise head; augment imagination reward |
| `dreamerv3/nets.py` | Add SurpriseHead network class (copy reward head architecture) |
| World model loss function | Add surprise head training loss |
| Imagination rollout | Add intrinsic reward computation at each imagined timestep |
| Logging/eval code | Add surprise-related metrics; remove entropy metrics |

---

## Design Decision Log

### Why a Surprise Head Instead of Raw KL?

During imagination, there are no real observations, so the true posterior doesn't exist and KL[posterior ‖ prior] can't be directly computed. We need a way to estimate "how surprising would this imagined state be if we actually visited it?" The surprise head learns this mapping from real data and generalises to imagined states.

### Why Not Augment Replay Buffer Rewards?

Baking `r + β * KL` into the replay buffer works but is inflexible: β can't be changed without recollecting data, and the reward head must model two different signals (extrinsic task reward + intrinsic surprise) which may have very different statistical properties. Keeping them separate is cleaner.

### Why Remove Entropy Entirely?

The KL intrinsic reward subsumes the role of entropy regularization — both encourage visiting diverse states. Keeping both would double-count exploration pressure and introduce an extra hyperparameter interaction. Removing entropy isolates the effect of the KL signal for clean experimental comparison.

If results show that removing entropy causes premature policy collapse in early training (before the surprise head has learned), a follow-up experiment could add a small entropy term that anneals to zero over training as a bootstrap.

### What About the Noisy TV Problem?

In this Phase 3 spec (with the standard decoder/reconstruction loss still present), the noisy TV problem could occur — the encoder is forced to encode noise for reconstruction, which inflates the prior-posterior KL at noisy states, which creates spurious intrinsic reward. This is a known limitation of Phase 3 in isolation.

When combined with Phase 2 (future observation prediction replacing reconstruction), this problem is addressed at the architectural level. The Phase 4 combined experiment is where the full hypothesis is tested.

---

## Summary of the Change

**Remove:** Entropy regularization term from the actor objective and its associated scaling logic.

**Add:** Surprise predictor head (small MLP, trained to predict prior-posterior KL from latent states) + intrinsic reward during imagination (β * predicted_KL added to extrinsic reward at each imagined timestep).

**Keep everything else the same:** World model (encoder, decoder, dynamics, KL loss, reward head, continue head), critic architecture, replay buffer, environment interaction.

This is a surgical change to the actor's reward signal only. The world model trains identically to baseline. The critic adapts automatically because it learns value estimates under whatever reward signal it receives.
