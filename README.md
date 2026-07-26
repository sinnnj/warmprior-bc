<div align="center">

# WarmPrior

### Straightening Flow-Matching Policies with Temporal Priors

[[paper](https://arxiv.org/abs/2605.13959)] &nbsp; [[prior-space RL repo](https://github.com/sinnnj/warmprior-dsrl)]

Sinjae Kang, Chanyoung Kim, Kaixin Wang, Li Zhao, Kimin Lee

*Under Review | SPIGMw@ICML2026*

<img src="assets/figure1.png" alt="Normal prior vs WarmPrior" width="100%">

</div>

---

## Overview

A flow-matching policy generates an action chunk by transporting a sample from a
fixed source distribution $\mathcal{N}(0, I)$ through a learned velocity field.
**WarmPrior** replaces that uninformative source with a *temporally grounded*
Gaussian centered on the action chunk the policy already forecast at the previous
inference step: the policy predicts a chunk of length $2H$, executes only the
first half, and reserves the second half as the mean of the next source
distribution. Because the source starts close to the target, the velocity field
has less endpoint ambiguity to resolve, and the flow it must learn is shorter and
straighter.

$$a^0_{t+k} = \hat{a}_{t+k} + \sigma\varepsilon \quad (0 \le k < H/2), \qquad
a^0_{t+k} = \varepsilon \quad (H/2 \le k < H), \qquad \varepsilon \sim \mathcal{N}(0, I)$$

The prior variance $\sigma$ tunes between temporal consistency and multimodality.
Nothing else changes: same network, same flow-matching objective, no OT solver,
no extra training or distillation stage.

This repository contains the **behavior-cloning** experiments of the paper:
success rate on Robomimic and MimicGen across denoising-step budgets (Table 1).
WarmPrior improves over the $\mathcal{N}(0, I)$ baseline on every task, and the
margin grows as the number of denoising steps shrinks, which is the regime where
a straighter flow matters most.

For the prior-space reinforcement learning experiments (Section 5.2, Figures 6
to 7), where DSRL fine-tuning on a frozen WarmPrior backbone learns faster and
reaches a higher asymptote than DSRL-SAC and DSRL-NA, see the
[DSRL-WP repository](https://github.com/sinnnj/warmprior-dsrl).

The training framework is `mip` from
[Much Ado About Noising](https://arxiv.org/abs/2512.01809); WarmPrior touches
only the source distribution and its inference-time bookkeeping.

---

## Setup

### 1. Clone

```bash
git clone https://github.com/sinnnj/diffusion-policy-core.git
cd diffusion-policy-core
```

### 2. Install uv

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.local/bin/env
uv --version
```

### 3. Fetch the MimicGen package

`mimicgen` is an editable path dependency, so it has to be in place before the
first sync. This fork carries the robosuite 1.5 fixes the environments need.

```bash
git clone https://github.com/sinnnj/mimicgen.git third_party/mimicgen
```

### 4. Install dependencies

```bash
UV_HTTP_TIMEOUT=300 uv sync
```

The longer timeout matters: `robomimic` and `robosuite` are installed from git
and the default timeout often expires mid-download.

If `uv sync` fails with `RuntimeError: CMake must be installed`, install a local
CMake and retry (some nodes ship without it):

```bash
wget https://github.com/Kitware/CMake/releases/download/v3.28.1/cmake-3.28.1-linux-x86_64.tar.gz
tar -xzf cmake-3.28.1-linux-x86_64.tar.gz
export PATH="$PWD/cmake-3.28.1-linux-x86_64/bin:$PATH"
UV_HTTP_TIMEOUT=300 uv sync
```

### 5. MuJoCo rendering backend

The training scripts set `MUJOCO_GL=egl`. If rendering fails with
`AttributeError: 'NoneType' object has no attribute 'glGetError'`, the GL
libraries are missing:

```bash
sudo apt-get update
# EGL (default)
sudo apt-get install -y libegl1 libegl1-mesa-dev libgles2 libglvnd0 libgl1 libglfw3 patchelf
# OSMesa (fallback, then run with MUJOCO_GL=osmesa)
sudo apt-get install -y libosmesa6-dev libgl1-mesa-glx libglfw3 patchelf
```

Image-observation runs render offscreen through EGL on the same device the
policy trains on, and `robosuite` requires `MUJOCO_EGL_DEVICE_ID` to name a
device listed in `CUDA_VISIBLE_DEVICES`. If a run dies with
`FatalError: Offscreen framebuffer is not complete, error 0x8cdd`, that GPU's
EGL stack is unusable; move the run to another device rather than remapping the
EGL id.

### 6. Smoke test

```bash
MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=0 uv run examples/train_robomimic.py \
  task=square_ph_state network=chitransformer optimization.loss_type=flow \
  optimization.gradient_steps=100 log.eval_episodes=2 task.num_envs=2 \
  log.wandb_mode=disabled
```

Datasets download from HuggingFace on first run and are cached locally.

---

## Robomimic

Table 1 of the paper covers five Robomimic tasks under both state and image
observations. Each run is 200k steps and logs success at denoising steps
`{9, 3, 1}` at every evaluation, so one training run produces a full row.

| Setting | Value |
|---|---|
| Tasks | `square_ph`, `square_mh`, `transport_ph`, `transport_mh`, `tool_hang_ph` |
| Observations | `_state` and `_image` variants |
| Backbone | `network=chitransformer` (Transformer Diffusion Policy) |
| Objective | `optimization.loss_type=flow` |
| Steps / batch | 200k, batch 1024 (state) or 256 (image) |
| Seeds | 0, 1, 2 |
| Evaluation | 200 episodes; keys `mean_success_9`, `mean_success_3`, `mean_success_1` |

### Baseline: `N(0, I)` prior

```bash
CUDA_VISIBLE_DEVICES=0 uv run examples/train_robomimic.py \
  task=square_mh_state network=chitransformer optimization.loss_type=flow \
  warm_prior.noise_cov_weight=0 warm_prior.noise_identity_weight=1 \
  optimization.seed=0 \
  log.wandb_mode=online log.project="square_mh_state" log.exp_name="BASE_seed0"
```

### WarmPrior

WarmPrior is the `action_chunk` prior: the model predicts `2H` actions, executes
the first `H`, and reuses the reserved tail as the source mean at the next
inference step. The script sets the horizon to 17 automatically.

```bash
CUDA_VISIBLE_DEVICES=0 uv run examples/train_robomimic_warm_ac.py \
  warm_prior=action_chunk \
  task=square_mh_state network=chitransformer optimization.loss_type=flow \
  warm_prior.noise_cov_weight=0 warm_prior.noise_identity_weight=1 \
  optimization.seed=0 \
  log.wandb_mode=online log.project="square_mh_state" log.exp_name="WP_seed0"
```

`warm_prior.train_noise_std` is the prior variance sigma of the paper (default
1.0), the knob between temporal consistency and multimodality.

The chunk layout differs from the baseline here, and the bookkeeping that
carries a forecast from one inference to the next is where the method lives:
see [CHUNKING.md](CHUNKING.md) for exactly which indices are predicted,
executed, and reused in each variant.

### WP-Past (Appendix A)

WP-Past drops the doubled chunk by centering the prior on the previously
executed actions instead of a forecast.

```bash
CUDA_VISIBLE_DEVICES=0 uv run examples/train_robomimic_warm_pa.py \
  warm_prior=previous_action \
  task=square_mh_state network=chitransformer optimization.loss_type=flow \
  warm_prior.noise_cov_weight=0 warm_prior.noise_identity_weight=0.5 \
  optimization.seed=0 \
  log.wandb_mode=online log.project="square_mh_state" log.exp_name="WPPast_seed0"
```

### Image observations

Same commands with an `_image` task and the smaller batch:

```bash
MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=0 uv run examples/train_robomimic_warm_ac.py \
  warm_prior=action_chunk \
  task=transport_mh_image network=chitransformer optimization.loss_type=flow \
  optimization.batch_size=256 \
  warm_prior.noise_cov_weight=0 warm_prior.noise_identity_weight=1 \
  optimization.seed=0 \
  log.wandb_mode=online log.project="transport_mh_image" log.exp_name="WP_seed0"
```

---

## MimicGen

MimicGen contributes three image tasks, trained on the human source
demonstrations: `stack_d0_image`, `coffee_d0_image`, `threading_d0_image`.

Datasets come from the `amandlek/mimicgen_datasets` HuggingFace repo and are
downloaded on first run. No setup beyond the steps above is needed: the
`mimicgen` fork cloned in step 3 carries the robosuite 1.5 renames
(`mount_types` to `base_types`, `eef_name` to `eef_site_id[arm]`), and
`mip/envs/mimicgen/mimicgen_env.py` patches the model compiler at import time so
MuJoCo 3.x accepts the small visual meshes and each worker gets its own EGL
device.

### Training

The MimicGen entry points read `examples/configs/mimicgen_main.yaml`, which
defaults to batch 128 and 50k steps.

```bash
# baseline
MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=0 uv run examples/train_mimicgen.py \
  task=stack_d0_image network=chitransformer optimization.loss_type=flow \
  warm_prior.noise_cov_weight=0 warm_prior.noise_identity_weight=1 \
  optimization.seed=0 \
  log.wandb_mode=online log.project="mg_stack_d0_image" log.exp_name="BASE_seed0"

# WarmPrior
MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=0 uv run examples/train_mimicgen_warm_ac.py \
  warm_prior=action_chunk \
  task=stack_d0_image network=chitransformer optimization.loss_type=flow \
  warm_prior.noise_cov_weight=0 warm_prior.noise_identity_weight=1 \
  optimization.seed=0 \
  log.wandb_mode=online log.project="mg_stack_d0_image" log.exp_name="WP_seed0"

# WP-Past
MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=0 uv run examples/train_mimicgen_warm_pa.py \
  warm_prior=previous_action \
  task=stack_d0_image network=chitransformer optimization.loss_type=flow \
  warm_prior.noise_cov_weight=0 warm_prior.noise_identity_weight=1 \
  warm_prior.train_noise_std=0.3 \
  optimization.seed=0 \
  log.wandb_mode=online log.project="mg_stack_d0_image" log.exp_name="WPPast_seed0"
```

Repeat with `task=coffee_d0_image` and `task=threading_d0_image`, seeds 0, 1, 2.

---

Outputs land in `runs/<EXP>/` (checkpoints, `metrics.jsonl`, videos) and mirror
to Weights & Biases when `log.wandb_mode=online`.

## Acknowledgements

This code is built on [Much Ado About Noising](https://github.com/SimchowitzLabPublic/much-ado-about-noising)
(Pan et al., 2025), and evaluates on [Robomimic](https://robomimic.github.io) and
[MimicGen](https://mimicgen.github.io). We thank the authors for releasing their
code and datasets.

## Citation

```bibtex
@inproceedings{kang2026warmprior,
  title     = {WarmPrior: Straightening Flow-Matching Policies with Temporal Priors},
  author    = {Kang, Sinjae and Kim, Chanyoung and Wang, Kaixin and Zhao, Li and Lee, Kimin},
  booktitle = {ICML Workshop on Structured Probabilistic Inference \& Generative Modeling},
  year      = {2026},
  eprint    = {2605.13959},
  archivePrefix = {arXiv},
}

@article{pan2025adonoising,
  title   = {Much Ado About Noising: Dispelling the Myths of Generative Robotic Control},
  author  = {Pan, Chaoyi and Anantharaman, Giri and Huang, Nai-Chieh and Jin, Claire and
             Pfrommer, Daniel and Yuan, Chenyang and Permenter, Frank and Qu, Guannan and
             Boffi, Nicholas and Shi, Guanya and Simchowitz, Max},
  journal = {arXiv preprint arXiv:2512.01809},
  year    = {2025},
}
```
