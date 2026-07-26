# Action chunking: what each variant predicts and executes

WarmPrior acts on the action chunk, so the chunk layout matters here. The
baseline, WarmPrior, and WP-Past predict windows of different lengths and reuse
different slices of them. This page states what the code does.

Three config keys define the layout, set per task under
`examples/configs/task/`:

| Key | Meaning | Value in this repo |
|---|---|---|
| `obs_steps` | observation frames fed to the policy | 2 |
| `act_steps` | actions executed per inference | 8 |
| `horizon` | length of the predicted action window | 10 (Robomimic), 16 (MimicGen) |

Write `t` for the current environment step, so the two observations are
`o[t-1]` and `o[t]`, and `a[k]` for the action at step `k`.

---

## Baseline: one past action, one spare future action

The dataset sampler builds each training window with `pad_before = obs_steps - 1`
and `pad_after = act_steps - 1` (`mip/datasets/robomimic_dataset.py`), so a
window of length 10 covers

```
index         0       1       2       3       4       5       6       7       8       9
action   a[t-1]    a[t]  a[t+1]  a[t+2]  a[t+3]  a[t+4]  a[t+5]  a[t+6]  a[t+7]  a[t+8]
                 |------------------------ executed --------------------------|
```

The policy predicts all ten. At inference the executed slice is
`act[:, start:end]` with `start = obs_steps - 1 = 1` and
`end = start + act_steps = 9` (`examples/train_robomimic.py:410-413`), that is
`a[t]` through `a[t+7]`. The environment then advances by `act_steps`, and the
next inference starts fresh from standard Gaussian noise.

Two slots are predicted but never executed:

* **index 0** (`a[t-1]`) is the action that led into the current observation. It
  aligns the action window with the two-frame observation window.
* **index 9** (`a[t+8]`) is one step of lookahead beyond what is executed.

Neither is used at execution time in the baseline. WarmPrior turns that trailing
lookahead into something load-bearing.

---

## WarmPrior: predict twice as far, execute half, keep the rest as the next prior

WarmPrior needs a forecast of the actions it is about to be asked for, so it
predicts twice as far. `examples/train_robomimic_warm_ac.py` overrides the task
horizon in `main()` to `(obs_steps - 1) + 2 * act_steps`, which is 17:

```
index          0       1     ...       8       9     ...      16
action    a[t-1]    a[t]     ...  a[t+7]  a[t+8]     ... a[t+15]
                  |----- executed ------|
                                         | kept as next prior -|
```

**Inference.** After sampling, the script slices `[1:9]` for execution and
stores indices 8 through 16, nine entries covering `a[t+7]` to `a[t+15]`, as
`prev_predictions` (`train_robomimic_warm_ac.py:497-513`). Nine rather than
eight, because the next window also opens with a past-action slot: at the next
inference the current step is `t+8`, so its index 0 is `a[t+7]`, which the
stored array already holds. Those entries become the mean of `act_0[:, :9]` and
the remaining eight slots get fresh noise:

```
act_0[k] = forecast[k] + sigma * noise     for k < 9
act_0[k] = noise                           for k >= 9
```

which is Eq. 2 of the paper in this code's indexing.

**Training.** The same layout is imitated without rollouts
(`train_robomimic_warm_ac.py:190-207`): the first nine entries of `act_0` are
the ground-truth actions plus noise, the rest is noise. The only difference from
inference is that here the forecast is exact, while at inference it is whatever
the policy predicted one step earlier.

**Cost.** The doubled chunk doubles the action tokens per forward pass but not
the number of inferences: the policy still runs once per `act_steps` executed
steps.

---

## WP-Past: reuse the previous chunk, no extra prediction

WP-Past leaves `horizon` at the task default. Instead of reserving a forecast,
it centers the prior on actions that already exist.

**Inference** (`train_robomimic_warm_pa.py:673-675`): the previous prediction is
stored whole and becomes the next prior mean. The environment advanced
`act_steps` since that prediction was made, so prior slot `k` is the earlier
estimate of the action `act_steps` before target slot `k`:

```
act_0[k] = prev_prediction[k] + sigma * noise      # an estimate of a[k - act_steps]
```

**Training** (`train_robomimic_warm_pa.py:92-190`): the prior sits at the same
lag. For a window starting at buffer index `s` it is
`replay_buffer["action"][s - act_steps : s - act_steps + horizon]`, normalized
and noised. Windows that would run past either end of their episode fall back to
pure noise.

```
step         t-9     t-8     ...     t-1       t     t+1     ...     t+8
           |--------- prior chunk (10) ----------|
                                    |------- predicted window (10) -------|
```

| | Target window | Prior chunk | Lag |
|---|---|---|---|
| Training | `a[t-1] .. a[t+8]` | `a[t-9] .. a[t]` | 8 |
| Inference | `a[t-1] .. a[t+8]` | estimates of `a[t-9] .. a[t]` | 8 |

Since `horizon` (10) exceeds `act_steps` (8), the prior's last two entries land
inside the target window: they are the previous estimates of `a[t-1]` and `a[t]`,
which the current inference predicts again. Consecutive rollout windows overlap
by the same two steps, and training reproduces that.

---

## Side by side

| | Baseline | WarmPrior | WP-Past |
|---|---|---|---|
| Entry point | `train_robomimic.py` | `train_robomimic_warm_ac.py` | `train_robomimic_warm_pa.py` |
| `warm_prior=` | (none) | `action_chunk` | `previous_action` |
| Predicted window | 10 | 17 | 10 |
| Executed slice | `[1:9]` | `[1:9]` | `[1:9]` |
| Prior mean | zero | reserved forecast `a[t+7] .. a[t+15]` | previous chunk `a[t-9] .. a[t]` |
| Slots with a data-dependent mean | 0 | 9 of 17 | 10 of 10 |
| Extra compute vs baseline | none | 1.7x action tokens per pass | none |

`warm_prior.train_noise_std` is the sigma that scales the noise added to the
prior mean, and `noise_cov_weight` / `noise_identity_weight` set whether that
noise is isotropic (`a=0, b=1`) or shaped by the action covariance of the
dataset. The paper's runs use the isotropic setting.
