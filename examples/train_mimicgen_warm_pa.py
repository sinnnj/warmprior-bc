"""Training pipeline for MimicGen tasks with Previous Action-based warm prior.

Mirrors train_robomimic_warm_pa.py but uses MimicGen environments and datasets.
During training and inference, the previous action prediction is used as warm prior
with added noise for exploration.
"""

import os
import time
from contextlib import contextmanager

import hydra
import loguru
import numpy as np
import torch
from torch.optim.lr_scheduler import CosineAnnealingLR

os.environ["MUJOCO_GL"] = "egl"  # noqa: E402
if "MUJOCO_EGL_DEVICE_ID" not in os.environ:
    os.environ["MUJOCO_EGL_DEVICE_ID"] = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]

import mimicgen  # noqa: E402, F401

from mip.agent import TrainingAgent  # noqa: E402
from mip.config import Config  # noqa: E402
from mip.dataset_utils import compute_noise_cholesky, loop_dataloader  # noqa: E402
from mip.datasets.mimicgen_dataset import make_dataset  # noqa: E402
from mip.envs.mimicgen.mimicgen_env import make_vec_env  # noqa: E402
from mip.logger import (  # noqa: E402
    Logger,
    compute_average_metrics,
    update_best_metrics,
)
from mip.samplers import get_default_step_list  # noqa: E402
from mip.scheduler import WarmupAnnealingScheduler  # noqa: E402
from mip.torch_utils import limit_threads, set_seed  # noqa: E402

torch.set_float32_matmul_precision("high")


@contextmanager
def timed(section: str, record_dict: dict):
    start = time.perf_counter()
    yield
    record_dict[section].append(time.perf_counter() - start)


def create_pa_warm_prior_training(
    dataset,
    batch_indices,
    config: Config,
    noise_cholesky_L_np=None,
    perf_dict: dict = None,
) -> torch.Tensor:
    """Create Previous Action-based warm prior for training batch.

    The warm prior is created in normalized action space to match the training data.
    Previous actions are extracted from replay buffer and normalized.

    Args:
        dataset: Training dataset
        batch_indices: Indices of current batch samples
        config: Configuration
        noise_cholesky_L_np: Numpy Cholesky factor for covariance-based noise (act_dim, act_dim)
        perf_dict: Optional dict to record detailed performance metrics

    Returns:
        Warm prior tensor of shape (batch_size, horizon, act_dim) in normalized space
    """
    t0 = time.perf_counter()

    batch_size = len(batch_indices)
    horizon = config.task.horizon
    sample_action = dataset.replay_buffer["action"][0]
    act_dim = sample_action.shape[-1]

    t1 = time.perf_counter()
    if perf_dict is not None:
        perf_dict["pa_init"].append((t1 - t0) * 1000)

    if noise_cholesky_L_np is not None:
        z = torch.randn(batch_size, horizon, act_dim, dtype=torch.float32)
        L_tensor = torch.from_numpy(noise_cholesky_L_np).float()
        warm_priors = z @ L_tensor.T
    else:
        warm_priors = torch.randn(batch_size, horizon, act_dim, dtype=torch.float32)

    t2 = time.perf_counter()
    if perf_dict is not None:
        perf_dict["pa_randn"].append((t2 - t1) * 1000)

    episode_ends = dataset.replay_buffer.episode_ends

    t3 = time.perf_counter()
    if perf_dict is not None:
        perf_dict["pa_setup"].append((t3 - t2) * 1000)

    all_buffer_starts = np.array([dataset.sampler.indices[idx][0] for idx in batch_indices], dtype=np.int64)

    t3_1 = time.perf_counter()
    if perf_dict is not None:
        perf_dict["pa_collect_indices"] = perf_dict.get("pa_collect_indices", [])
        perf_dict["pa_collect_indices"].append((t3_1 - t3) * 1000)

    all_ep_idx = np.searchsorted(episode_ends, all_buffer_starts, side='right')

    t3_2 = time.perf_counter()
    if perf_dict is not None:
        perf_dict["pa_searchsorted"] = perf_dict.get("pa_searchsorted", [])
        perf_dict["pa_searchsorted"].append((t3_2 - t3_1) * 1000)

    all_episode_starts = np.where(all_ep_idx == 0, 0, episode_ends[all_ep_idx - 1])

    t3_3 = time.perf_counter()
    if perf_dict is not None:
        perf_dict["pa_episode_starts"] = perf_dict.get("pa_episode_starts", [])
        perf_dict["pa_episode_starts"].append((t3_3 - t3_2) * 1000)

    all_prev_starts = all_buffer_starts - horizon

    valid_mask = all_prev_starts >= all_episode_starts
    valid_indices = np.where(valid_mask)[0]

    t3_4 = time.perf_counter()
    if perf_dict is not None:
        perf_dict["pa_validity_check"] = perf_dict.get("pa_validity_check", [])
        perf_dict["pa_validity_check"].append((t3_4 - t3_3) * 1000)

    prev_actions_list = []
    if len(valid_indices) > 0:
        for i in valid_indices:
            prev_start = all_prev_starts[i]
            buffer_start = all_buffer_starts[i]
            prev_actions_unnorm = dataset.replay_buffer["action"][prev_start:buffer_start]
            prev_actions_list.append(prev_actions_unnorm)

    t4 = time.perf_counter()
    if perf_dict is not None:
        perf_dict["pa_data_loading"] = perf_dict.get("pa_data_loading", [])
        perf_dict["pa_data_loading"].append((t4 - t3_4) * 1000)
        perf_dict["pa_loop"].append((t4 - t3) * 1000)

    if len(valid_indices) > 0:
        t5 = time.perf_counter()

        all_prev_actions = np.stack(prev_actions_list, axis=0).astype(np.float32)

        t6 = time.perf_counter()
        if perf_dict is not None:
            perf_dict["pa_stack"].append((t6 - t5) * 1000)

        all_prev_actions_norm = dataset.normalizer["action"].normalize(all_prev_actions)

        t7 = time.perf_counter()
        if perf_dict is not None:
            perf_dict["pa_normalize"].append((t7 - t6) * 1000)

        if noise_cholesky_L_np is not None:
            z = np.random.normal(0, 1, all_prev_actions_norm.shape).astype(np.float32)
            noise = z @ noise_cholesky_L_np.T
        else:
            noise = np.random.normal(
                0, config.warm_prior.train_noise_std,
                all_prev_actions_norm.shape
            ).astype(np.float32)
        all_warm_priors_norm = all_prev_actions_norm + noise

        t8 = time.perf_counter()
        if perf_dict is not None:
            perf_dict["pa_noise"].append((t8 - t7) * 1000)

        all_warm_priors_tensor = torch.from_numpy(all_warm_priors_norm)

        t9 = time.perf_counter()
        if perf_dict is not None:
            perf_dict["pa_to_tensor"].append((t9 - t8) * 1000)

        for idx, valid_i in enumerate(valid_indices):
            warm_priors[valid_i] = all_warm_priors_tensor[idx]

        t10 = time.perf_counter()
        if perf_dict is not None:
            perf_dict["pa_assign"].append((t10 - t9) * 1000)
    else:
        if perf_dict is not None:
            perf_dict["pa_stack"].append(0)
            perf_dict["pa_normalize"].append(0)
            perf_dict["pa_noise"].append(0)
            perf_dict["pa_to_tensor"].append(0)
            perf_dict["pa_assign"].append(0)

    result = warm_priors.to(config.optimization.device)

    t_final = time.perf_counter()
    if perf_dict is not None:
        perf_dict["pa_to_device"].append((t_final - (t10 if len(valid_indices) > 0 else t4)) * 1000)

    return result


def train(config: Config, envs, dataset, agent, logger, noise_cholesky_L=None, noise_cholesky_L_np=None, resume_state=None):
    if config.task.num_workers is None:
        num_workers = 4 if config.task.obs_type == "state" else 8
    else:
        num_workers = config.task.num_workers

    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=config.optimization.batch_size,
        num_workers=num_workers,
        shuffle=True,
        pin_memory=True,
        persistent_workers=True,
        drop_last=True,
    )
    loop_loader = loop_dataloader(dataloader)

    lr_scheduler = CosineAnnealingLR(
        agent.optimizer,
        T_max=config.optimization.gradient_steps,
    )

    warmup_scheduler = WarmupAnnealingScheduler(
        max_steps=config.optimization.gradient_steps,
        warmup_ratio=config.optimization.warmup_ratio,
        rampup_ratio=config.optimization.rampup_ratio,
        min_value=config.optimization.min_value,
        max_value=config.optimization.max_value,
    )

    start_step = 0
    best_metrics = {}
    eval_history = []
    if resume_state is not None:
        start_step = resume_state.get("n_gradient_step", 0) + 1
        best_metrics = resume_state.get("best_metrics", {})
        eval_history = resume_state.get("eval_history", [])
        loguru.logger.info(f"Resuming training from step {start_step}")
        loguru.logger.info(f"Restored best metrics: {best_metrics}")
        for _ in range(start_step):
            lr_scheduler.step()

    info_list = []
    start_time = time.time()

    steps_per_epoch = max(1, len(dataset) // config.optimization.batch_size)
    total_epochs = config.optimization.gradient_steps / steps_per_epoch
    epoch_threshold_step = steps_per_epoch * config.log.eval_epoch_threshold
    loguru.logger.info(
        f"Dataset size: {len(dataset)}, Batch size: {config.optimization.batch_size}, "
        f"Steps per epoch: {steps_per_epoch}, Total epochs: {total_epochs:.1f}"
    )
    loguru.logger.info(
        f"Hybrid eval schedule: epoch-based (every {config.log.eval_epoch_freq} epochs) "
        f"for first {config.log.eval_epoch_threshold} epochs (step {epoch_threshold_step}), "
        f"then step-based (every {config.log.eval_freq} steps)"
    )

    perf_times = {
        "data_load": [],
        "preprocess": [],
        "pa_prior": [],
        "update": [],
        "total_step": [],
        "pa_init": [],
        "pa_randn": [],
        "pa_setup": [],
        "pa_loop": [],
        "pa_stack": [],
        "pa_normalize": [],
        "pa_noise": [],
        "pa_to_tensor": [],
        "pa_assign": [],
        "pa_to_device": [],
        "pa_collect_indices": [],
        "pa_searchsorted": [],
        "pa_episode_starts": [],
        "pa_validity_check": [],
        "pa_data_loading": [],
    }

    from tqdm import tqdm
    pbar = tqdm(
        range(start_step, config.optimization.gradient_steps),
        desc="Training (Previous Action Warm Prior)",
        initial=start_step,
        total=config.optimization.gradient_steps,
    )

    for n_gradient_step in pbar:
        with timed("total_step", perf_times):
            with timed("data_load", perf_times):
                batch = next(loop_loader)

            with timed("preprocess", perf_times):
                from tensordict import TensorDict

                if config.task.obs_type == "image":
                    obs_batch = batch["obs"]
                    obs_dict = {}
                    for k in obs_batch:
                        obs_dict[k] = obs_batch[k][:, : config.task.obs_steps, :].to(
                            config.optimization.device
                        )
                    batch_size = next(iter(obs_dict.values())).shape[0]
                    obs = TensorDict(obs_dict, batch_size=batch_size)
                elif config.task.obs_type == "state":
                    obs = batch["obs"]["state"].to(config.optimization.device)
                    obs = obs[:, : config.task.obs_steps, :]

                act = batch["action"].to(config.optimization.device)
                act = act[:, : config.task.horizon, :]

            with timed("pa_prior", perf_times):
                batch_indices = batch["index"]
                act_0 = create_pa_warm_prior_training(
                    dataset, batch_indices, config,
                    noise_cholesky_L_np=noise_cholesky_L_np,
                    perf_dict=perf_times,
                )

            with timed("update", perf_times):
                delta_t_scalar = warmup_scheduler(n_gradient_step)
                batch_size = act.shape[0]
                delta_t = torch.full(
                    (batch_size,), delta_t_scalar, device=config.optimization.device
                )
                info = agent.update(act, obs, delta_t, act_0)
                lr_scheduler.step()

            for k, v in info.items():
                if isinstance(v, torch.Tensor):
                    info[k] = v.item()
            info_list.append(info)

        if ((n_gradient_step + 1) % 10) == 0:
            print("\n" + "=" * 80, flush=True)
            print(f"STEP {n_gradient_step + 1} - Detailed PA Prior Performance (avg last 10 steps)", flush=True)
            print("=" * 80, flush=True)
            if perf_times["pa_prior"]:
                recent_steps = min(10, len(perf_times["pa_prior"]))
                print(f"Total PA prior time:     {np.mean(perf_times['pa_prior'][-recent_steps:]):.2f} ms", flush=True)
                print(f"  ├─ Initialization:     {np.mean(perf_times['pa_init'][-recent_steps:]):.2f} ms", flush=True)
                print(f"  ├─ Random tensor:      {np.mean(perf_times['pa_randn'][-recent_steps:]):.2f} ms", flush=True)
                print(f"  ├─ Setup:              {np.mean(perf_times['pa_setup'][-recent_steps:]):.2f} ms", flush=True)
                print(f"  ├─ Vectorized batch processing: {np.mean(perf_times['pa_loop'][-recent_steps:]):.2f} ms", flush=True)
                if 'pa_collect_indices' in perf_times and perf_times['pa_collect_indices']:
                    print(f"  │   ├─ Collect indices:    {np.mean(perf_times['pa_collect_indices'][-recent_steps:]):.2f} ms", flush=True)
                    print(f"  │   ├─ Binary search (vectorized): {np.mean(perf_times['pa_searchsorted'][-recent_steps:]):.2f} ms", flush=True)
                    print(f"  │   ├─ Episode starts:     {np.mean(perf_times['pa_episode_starts'][-recent_steps:]):.2f} ms", flush=True)
                    print(f"  │   ├─ Validity check:     {np.mean(perf_times['pa_validity_check'][-recent_steps:]):.2f} ms", flush=True)
                    print(f"  │   └─ Data loading:       {np.mean(perf_times['pa_data_loading'][-recent_steps:]):.2f} ms", flush=True)
                print(f"  ├─ Stack arrays:       {np.mean(perf_times['pa_stack'][-recent_steps:]):.2f} ms", flush=True)
                print(f"  ├─ Normalize:          {np.mean(perf_times['pa_normalize'][-recent_steps:]):.2f} ms", flush=True)
                print(f"  ├─ Add noise:          {np.mean(perf_times['pa_noise'][-recent_steps:]):.2f} ms", flush=True)
                print(f"  ├─ To tensor:          {np.mean(perf_times['pa_to_tensor'][-recent_steps:]):.2f} ms", flush=True)
                print(f"  ├─ Assign:             {np.mean(perf_times['pa_assign'][-recent_steps:]):.2f} ms", flush=True)
                print(f"  └─ To device:          {np.mean(perf_times['pa_to_device'][-recent_steps:]):.2f} ms", flush=True)
                print(flush=True)
                print("Other timings:", flush=True)
                print(f"  Data load:             {np.mean(perf_times['data_load'][-recent_steps:]):.2f} ms", flush=True)
                print(f"  Preprocess:            {np.mean(perf_times['preprocess'][-recent_steps:]):.2f} ms", flush=True)
                print(f"  Update (training):     {np.mean(perf_times['update'][-recent_steps:]):.2f} ms", flush=True)
                print(f"  Total step:            {np.mean(perf_times['total_step'][-recent_steps:]):.2f} ms", flush=True)
            print("=" * 80 + "\n", flush=True)

        if ((n_gradient_step + 1) % config.log.log_freq) == 0:
            metrics = {
                "step": n_gradient_step,
                "total_time": time.time() - start_time,
                "lr": lr_scheduler.get_last_lr()[0],
                "delta_t": delta_t_scalar,
            }
            for key in info:
                try:
                    metrics[key] = np.nanmean([info[key] for info in info_list])
                except Exception:
                    metrics[key] = np.nan

            if perf_times["total_step"]:
                metrics["perf/data_load_ms"] = np.mean(perf_times["data_load"][-config.log.log_freq :]) * 1000
                metrics["perf/preprocess_ms"] = np.mean(perf_times["preprocess"][-config.log.log_freq :]) * 1000
                metrics["perf/pa_prior_ms"] = np.mean(perf_times["pa_prior"][-config.log.log_freq :]) * 1000
                metrics["perf/update_ms"] = np.mean(perf_times["update"][-config.log.log_freq :]) * 1000
                metrics["perf/total_step_ms"] = np.mean(perf_times["total_step"][-config.log.log_freq :]) * 1000
                metrics["perf/steps_per_sec"] = 1.0 / np.mean(perf_times["total_step"][-config.log.log_freq :])

            logger.log(metrics, category="train")
            info_list = []

            pbar.set_postfix({
                'loss': f"{metrics.get('loss', 0):.2f}",
                'lr': f"{metrics.get('lr', 0):.2e}",
                'step/s': f"{metrics.get('perf/steps_per_sec', 0):.2f}"
            })

        if ((n_gradient_step + 1) % config.log.save_freq) == 0:
            loguru.logger.info("Save model...")
            logger.save_agent(agent=agent, identifier="latest")

        completed_steps = n_gradient_step + 1
        current_epoch = completed_steps // steps_per_epoch
        should_eval = False
        if completed_steps % config.log.eval_freq == 0:
            should_eval = True
            loguru.logger.info(f"Step-based eval triggered at step {completed_steps} (epoch {current_epoch})")
        if current_epoch < config.log.eval_epoch_threshold:
            prev_epoch = n_gradient_step // steps_per_epoch
            if current_epoch != prev_epoch and current_epoch % config.log.eval_epoch_freq == 0:
                should_eval = True
                loguru.logger.info(f"Epoch-based eval triggered at epoch {current_epoch} (step {n_gradient_step})")

        if should_eval:
            loguru.logger.info("Evaluate model...")
            agent.eval()
            metrics = {"step": n_gradient_step}
            num_steps_list = get_default_step_list(config.optimization.loss_type)
            for num_steps in num_steps_list:
                metrics.update(eval(config, envs, dataset, agent, logger, num_steps,
                                    noise_cholesky_L=noise_cholesky_L, noise_cholesky_L_np=noise_cholesky_L_np))

            old_best_metrics = best_metrics.copy()
            best_metrics = update_best_metrics(best_metrics, metrics)
            eval_history.append(metrics.copy())
            avg_metrics = compute_average_metrics(eval_history)

            primary_metric_key = f"mean_success_{num_steps_list[0]}"
            if primary_metric_key in metrics:
                is_new_best = (
                    primary_metric_key not in old_best_metrics
                    or metrics[primary_metric_key] > old_best_metrics[primary_metric_key]
                )
                if is_new_best:
                    success_rate = metrics[primary_metric_key]
                    loguru.logger.info(f"New best model! {primary_metric_key} = {success_rate:.4f}")
                    logger.save_agent(agent=agent, identifier="best")

            for key, value in best_metrics.items():
                metrics[f"best_{key}"] = value
            for key, value in avg_metrics.items():
                metrics[key] = value

            loguru.logger.info("Best metrics so far:")
            for key, value in best_metrics.items():
                loguru.logger.info(f"  {key}: {value:.4f}")
            if avg_metrics:
                loguru.logger.info("Average metrics (last 5 evals):")
                for key, value in avg_metrics.items():
                    loguru.logger.info(f"  {key}: {value:.4f}")

            logger.log(metrics, category="eval")
            agent.train()


def eval(config: Config, envs, dataset, agent, logger, num_steps=1, noise_cholesky_L=None, noise_cholesky_L_np=None):
    sample_action = dataset.replay_buffer["action"][0]
    actual_act_dim = sample_action.shape[-1]

    deterministic_eval = getattr(config.warm_prior, "deterministic_eval", False)
    if deterministic_eval:
        loguru.logger.info("Deterministic eval mode: using warm prior directly without noise")

    episode_rewards = []
    episode_steps = []
    episode_success = []

    inference_times = {
        "normalize": [],
        "pa_prior": [],
        "sample": [],
        "unnormalize": [],
        "env_step": [],
    }

    from tqdm import tqdm
    num_rollouts = config.log.eval_episodes // config.task.num_envs

    for i in tqdm(range(num_rollouts), desc="Evaluating (Previous Action Warm Prior)", unit="rollout", position=0):
        ep_reward = [0.0] * config.task.num_envs
        obs, _ = envs.reset()
        t = 0

        prev_predictions = [None for _ in range(config.task.num_envs)]

        if config.log.save_video:
            logger.video_init(envs.envs[0], enable=True, video_id=str(i))

        pbar_steps = tqdm(
            total=config.task.max_episode_steps,
            desc=f"  Rollout {i+1} steps",
            unit="step",
            position=1,
            leave=False,
        )

        while t < config.task.max_episode_steps:
            with timed("normalize", inference_times):
                if config.task.obs_type == "state":
                    obs = obs.astype(np.float32)
                    obs = dataset.normalizer["obs"]["state"].normalize(obs)
                    obs = torch.tensor(obs, device=config.optimization.device, dtype=torch.float32)
                    obs = {"state": obs}
                else:
                    obs_raw = obs
                    obs = {}
                    for k in obs_raw:
                        obs[k] = obs_raw[k].astype(np.float32)
                        obs[k] = dataset.normalizer["obs"][k].normalize(obs[k])
                        obs[k] = torch.tensor(obs[k], device=config.optimization.device, dtype=torch.float32)

                act_0 = torch.zeros(
                    (config.task.num_envs, config.task.horizon, actual_act_dim),
                    device=config.optimization.device,
                )

                with timed("pa_prior", inference_times):
                    for env_idx in range(config.task.num_envs):
                        prev_pred = prev_predictions[env_idx]

                        if prev_pred is None:
                            if noise_cholesky_L is not None:
                                z = torch.randn(config.task.horizon, actual_act_dim, device=config.optimization.device)
                                act_0[env_idx] = z @ noise_cholesky_L.T
                            else:
                                act_0[env_idx] = torch.randn(config.task.horizon, actual_act_dim, device=config.optimization.device)
                        else:
                            if deterministic_eval:
                                warm_prior_norm = prev_pred
                            else:
                                z = np.random.normal(0, 1, prev_pred.shape).astype(np.float32)
                                noise = z @ noise_cholesky_L_np.T
                                warm_prior_norm = prev_pred + noise

                            act_0[env_idx] = torch.from_numpy(warm_prior_norm).to(config.optimization.device)

            with timed("sample", inference_times):
                act = agent.sample(act_0=act_0, obs=obs, num_steps=num_steps, use_ema=True)

            with timed("unnormalize", inference_times):
                act_normed = act.detach().to("cpu").numpy()

                for env_idx in range(config.task.num_envs):
                    prev_predictions[env_idx] = act_normed[env_idx].copy()

                act_unnorm = dataset.normalizer["action"].unnormalize(act_normed)

                start = config.task.obs_steps - 1
                end = start + config.task.act_steps

                act_unnorm_sliced = act_unnorm[:, start:end, :]

                if config.task.abs_action:
                    act_for_env = dataset.undo_transform_action(act_unnorm_sliced)
                else:
                    act_for_env = act_unnorm_sliced

            with timed("env_step", inference_times):
                obs, reward, terminated, truncated, info = envs.step(act_for_env)
                _ = terminated | truncated
                ep_reward += reward
                t += config.task.act_steps
                pbar_steps.update(config.task.act_steps)

        pbar_steps.close()
        success = [1.0 if s > 0 else 0.0 for s in ep_reward]

        episode_rewards.append(ep_reward)
        episode_steps.append(t)
        episode_success.append(success)

    loguru.logger.info(
        f"Nstep: {num_steps} Mean step: {np.nanmean(episode_steps)} "
        f"Mean reward: {np.nanmean(episode_rewards)} Mean success: {np.nanmean(episode_success)}"
    )

    if inference_times["sample"]:
        loguru.logger.info(
            f"Inference perf - Normalize: {np.mean(inference_times['normalize']) * 1000:.2f}ms, "
            f"PA prior: {np.mean(inference_times['pa_prior']) * 1000:.2f}ms, "
            f"Sample: {np.mean(inference_times['sample']) * 1000:.2f}ms, "
            f"Unnormalize: {np.mean(inference_times['unnormalize']) * 1000:.2f}ms, "
            f"Env step: {np.mean(inference_times['env_step']) * 1000:.2f}ms"
        )

    metrics = {
        f"mean_step_{num_steps}": np.nanmean(episode_steps),
        f"mean_reward_{num_steps}": np.nanmean(episode_rewards),
        f"mean_success_{num_steps}": np.nanmean(episode_success),
    }

    if inference_times["sample"]:
        metrics[f"perf/inference_normalize_ms_{num_steps}"] = np.mean(inference_times["normalize"]) * 1000
        metrics[f"perf/inference_pa_prior_ms_{num_steps}"] = np.mean(inference_times["pa_prior"]) * 1000
        metrics[f"perf/inference_sample_ms_{num_steps}"] = np.mean(inference_times["sample"]) * 1000
        metrics[f"perf/inference_unnormalize_ms_{num_steps}"] = np.mean(inference_times["unnormalize"]) * 1000
        metrics[f"perf/inference_env_step_ms_{num_steps}"] = np.mean(inference_times["env_step"]) * 1000

    return metrics


@hydra.main(version_base=None, config_path="configs/", config_name="mimicgen_main")
def main(config):
    os.environ["TORCHDYNAMO_INLINE_INBUILT_NN_MODULES"] = "1"

    if torch.cuda.is_available():
        torch.cuda.set_sync_debug_mode("warn")
        torch.set_float32_matmul_precision("high")

    set_seed(config.optimization.seed)
    limit_threads(1)
    logger = Logger(config, run_name_prefix=f"MG_PA_sigma{config.warm_prior.train_noise_std}_")
    loguru.logger.info("Finished setting up logger")

    loguru.logger.info("=" * 80)
    loguru.logger.info("Warm Prior Config: method=previous_action")
    loguru.logger.info(f"  - train_noise_std: {config.warm_prior.train_noise_std}")
    loguru.logger.info(f"  - deterministic_eval: {config.warm_prior.deterministic_eval}")
    loguru.logger.info("=" * 80)

    if config.network.network_type == "chiunet":
        old_horizon = config.task.horizon
        config.task.horizon = int(2 ** np.ceil(np.log2(old_horizon)))
        loguru.logger.warning(
            f"ChiUNet requires horizon to be a power of 2, old horizon: {old_horizon}, new horizon: {config.task.horizon}"
        )

    envs = make_vec_env(config.task, seed=config.optimization.seed)
    obs, info = envs.reset()
    if config.task.obs_type == "state":
        config.task.obs_dim = obs.shape[-1]
    else:
        config.task.obs_dim = config.network.emb_dim
    loguru.logger.info("Finished setting up env")

    dataset = make_dataset(config.task)
    loguru.logger.info("Finished setting up dataset")

    noise_L_np = compute_noise_cholesky(
        dataset,
        noise_cov_weight=config.warm_prior.noise_cov_weight,
        noise_identity_weight=config.warm_prior.noise_identity_weight,
    )
    noise_cholesky_L = torch.from_numpy(noise_L_np).float().to(config.optimization.device)
    loguru.logger.info(
        f"Noise Cholesky factor computed: shape={noise_cholesky_L.shape}, "
        f"a={config.warm_prior.noise_cov_weight}, b={config.warm_prior.noise_identity_weight}"
    )

    agent = TrainingAgent(config)
    resume_state = None

    if config.optimization.model_path and config.optimization.model_path != "None":
        loguru.logger.info(f"Loading model from {config.optimization.model_path}")
        resume_state = agent.load(config.optimization.model_path, load_optimizer=True)
    elif config.optimization.auto_resume:
        latest_checkpoint = logger._ckpt_dir / "model_latest.pt"
        if latest_checkpoint.exists():
            loguru.logger.info(f"Found checkpoint to resume from: {latest_checkpoint}")
            resume_state = agent.load(str(latest_checkpoint), load_optimizer=True)
        else:
            loguru.logger.info("No checkpoint found, starting training from scratch")
    elif config.mode == "train" and not config.optimization.auto_resume:
        loguru.logger.info("Auto-resume disabled, starting training from scratch")

    if config.mode == "train":
        train(config, envs, dataset, agent, logger,
              noise_cholesky_L=noise_cholesky_L, noise_cholesky_L_np=noise_L_np,
              resume_state=resume_state)
    elif config.mode == "eval":
        agent.eval()
        num_steps_list = get_default_step_list(config.optimization.loss_type)
        for num_steps in num_steps_list:
            metrics = {"step": num_steps}
            metrics.update(eval(config, envs, dataset, agent, logger, num_steps,
                                noise_cholesky_L=noise_cholesky_L, noise_cholesky_L_np=noise_L_np))
            logger.log(metrics, category="eval")
        for key, val in metrics.items():
            if "mean_success" in key:
                loguru.logger.info(f"{key} - {val}")
    else:
        raise ValueError("Illegal mode")


if __name__ == "__main__":
    main()
