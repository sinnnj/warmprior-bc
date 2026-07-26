"""Training pipeline for robomimic dataset with action chunk warm prior.

This script implements data-dependent prior using previous action chunk predictions.
The model predicts 17 actions [-1:16], uses [0:8] for execution, and [8:16] for
the next warm prior with added noise.

Author: Data-dependent prior implementation
Date: 2025-01-03
"""

import os
import time
from contextlib import contextmanager

import hydra
import loguru
import numpy as np
import torch
from torch.optim.lr_scheduler import CosineAnnealingLR

# Set MuJoCo rendering backend before importing any robomimic/mujoco modules
os.environ["MUJOCO_GL"] = "egl"  # noqa: E402

# Import mip modules after setting environment variables
from mip.agent import TrainingAgent  # noqa: E402
from mip.config import Config  # noqa: E402
from mip.dataset_utils import compute_noise_cholesky, loop_dataloader  # noqa: E402
from mip.datasets.robomimic_dataset import make_dataset  # noqa: E402
from mip.envs.robomimic.robomimic_env import make_vec_env  # noqa: E402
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
    """Context manager for timing code sections.

    Args:
        section: Name of the section being timed
        record_dict: Dictionary to store timing results
    """
    start = time.perf_counter()
    yield
    record_dict[section].append(time.perf_counter() - start)


def train(config: Config, envs, dataset, agent, logger, noise_cholesky_L=None, resume_state=None):
    """Training function with action chunk warm prior.

    Args:
        config: Configuration for training
        envs: Environment
        dataset: Training dataset
        agent: Agent to train
        logger: Logger for metrics
        noise_cholesky_L: Cholesky factor for covariance-based noise (act_dim, act_dim) torch tensor on device
        resume_state: Optional dict with training state to resume from
    """
    # Verify horizon is set correctly
    # Formula: prev (obs_steps-1) + exec (act_steps) + warm_prior (act_steps)
    if config.network.network_type == "chiunet":
        expected_horizon = 16
        if config.task.horizon != expected_horizon:
            loguru.logger.warning(
                f"ChiUNet action chunk warm prior: horizon is {config.task.horizon}, "
                f"expected {expected_horizon}. This should have been set in main()."
            )
    else:
        expected_horizon = (config.task.obs_steps - 1) + 2 * config.task.act_steps
        if config.task.horizon != expected_horizon:
            loguru.logger.warning(
                f"Action chunk warm prior requires horizon={expected_horizon}, "
                f"but got {config.task.horizon}. This should have been set in main()."
            )

    # dataloader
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

    # lr scheduler
    lr_scheduler = CosineAnnealingLR(
        agent.optimizer,
        T_max=config.optimization.gradient_steps,
    )

    # warmup scheduler
    warmup_scheduler = WarmupAnnealingScheduler(
        max_steps=config.optimization.gradient_steps,
        warmup_ratio=config.optimization.warmup_ratio,
        rampup_ratio=config.optimization.rampup_ratio,
        min_value=config.optimization.min_value,
        max_value=config.optimization.max_value,
    )

    # Resume from checkpoint if available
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

    # Calculate steps per epoch for hybrid eval schedule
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

    # Performance tracking
    perf_times = {
        "data_load": [],
        "preprocess": [],
        "update": [],
        "total_step": [],
        "ac_prior": [],
    }

    from tqdm import tqdm
    pbar = tqdm(
        range(start_step, config.optimization.gradient_steps),
        desc="Training (Action Chunk Warm Prior)",
        initial=start_step,
        total=config.optimization.gradient_steps,
    )

    for n_gradient_step in pbar:
        with timed("total_step", perf_times):
            # get batch from dataloader
            with timed("data_load", perf_times):
                batch = next(loop_loader)

            # preprocess data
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

                # Load actions for training
                act = batch["action"].to(config.optimization.device)
                act = act[:, : config.task.horizon, :]  # (B, horizon, act_dim)

            # Although obs_steps is already fixed to 1, we clarify this explicitly.
            if config.network.network_type == "chiunet":
                start = 0  # ChiUNet dataset starts from index 0
            else:
                start = config.task.obs_steps - 1  # typically 1
            end = start + config.task.act_steps  # typically 8

            with timed("ac_prior", perf_times):
                # Create warm prior: original action + covariance noise for [0:end], covariance noise for [end:]
                if noise_cholesky_L is not None:
                    z = torch.randn_like(act)  # (B, horizon, act_dim)
                    act_0 = z @ noise_cholesky_L.T  # covariance-based random noise
                    z_warm = torch.randn_like(act[:, :end, :])  # (B, end, act_dim)
                    noise = z_warm @ noise_cholesky_L.T  # covariance-based warm prior noise
                else:
                    act_0 = torch.randn_like(act)  # Initialize with random noise
                    noise = torch.randn_like(act[:, :end, :]) * config.warm_prior.train_noise_std
                act_0[:, :end, :] = act[:, :end, :] + noise  # act + noise for [0:end]
                # act_0[:, end:, :] remains as covariance-based noise

            # update diffusion with warm prior
            with timed("update", perf_times):
                delta_t_scalar = warmup_scheduler(n_gradient_step)
                batch_size = act.shape[0]
                delta_t = torch.full(
                    (batch_size,), delta_t_scalar, device=config.optimization.device
                )
                info = agent.update(act, obs, delta_t, act_0)  # Pass warm prior
                lr_scheduler.step()

            for k, v in info.items():
                if isinstance(v, torch.Tensor):
                    info[k] = v.item()
            info_list.append(info)

        # log metrics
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

            # Add performance metrics
            if perf_times["total_step"]:
                metrics["perf/data_load_ms"] = (
                    np.mean(perf_times["data_load"][-config.log.log_freq :]) * 1000
                )
                metrics["perf/preprocess_ms"] = (
                    np.mean(perf_times["preprocess"][-config.log.log_freq :]) * 1000
                )
                metrics["perf/update_ms"] = (
                    np.mean(perf_times["update"][-config.log.log_freq :]) * 1000
                )
                metrics["perf/total_step_ms"] = (
                    np.mean(perf_times["total_step"][-config.log.log_freq :]) * 1000
                )
                metrics["perf/steps_per_sec"] = 1.0 / np.mean(
                    perf_times["total_step"][-config.log.log_freq :]
                )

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

        # Hybrid eval schedule:
        #   - For first eval_epoch_threshold epochs: eval every eval_epoch_freq epochs
        #   - After that: eval every eval_freq steps (when actual step is a multiple of eval_freq)
        completed_steps = n_gradient_step + 1
        current_epoch = completed_steps // steps_per_epoch
        should_eval = False
        # Step-based eval: always active
        if completed_steps % config.log.eval_freq == 0:
            should_eval = True
            loguru.logger.info(f"Step-based eval triggered at step {completed_steps} (epoch {current_epoch})")
        # Epoch-based eval: additionally active during early training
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
                metrics.update(eval(config, envs, dataset, agent, logger, num_steps, noise_cholesky_L=noise_cholesky_L))

            # Update best metrics
            old_best_metrics = best_metrics.copy()
            best_metrics = update_best_metrics(best_metrics, metrics)
            eval_history.append(metrics.copy())
            avg_metrics = compute_average_metrics(eval_history)

            primary_metric_key = f"mean_success_{num_steps_list[0]}"
            if primary_metric_key in metrics:
                is_new_best = (
                    primary_metric_key not in old_best_metrics
                    or metrics[primary_metric_key]
                    > old_best_metrics[primary_metric_key]
                )
                if is_new_best:
                    success_rate = metrics[primary_metric_key]
                    loguru.logger.info(
                        f"New best model! {primary_metric_key} = {success_rate:.4f}"
                    )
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


def eval(config: Config, envs, dataset, agent, logger, num_steps=1, noise_cholesky_L=None):
    """Inference function with action chunk warm prior.

    Args:
        config: Configuration object
        envs: Environment
        dataset: Dataset
        agent: Trained agent
        logger: Logger for metrics
        num_steps: Number of sampling steps
        noise_cholesky_L: Cholesky factor for covariance-based noise (act_dim, act_dim) torch tensor on device

    Returns:
        dict: Metrics including mean step, reward, and success rate
    """
    # Get actual action dimension from dataset to avoid shape mismatch
    # Use the action dimension from replay buffer (in transformed space for abs_action tasks)
    sample_action = dataset.replay_buffer["action"][0]
    actual_act_dim = sample_action.shape[-1]
    loguru.logger.info(f"Action dimension: {actual_act_dim}")

    deterministic_eval = getattr(config.warm_prior, "deterministic_eval", False)
    if deterministic_eval:
        loguru.logger.info("Deterministic eval mode: using warm prior directly without noise")

    episode_rewards = []
    episode_steps = []
    episode_success = []
    episode_kit_success = []

    inference_times = {
        "normalize": [],
        "warm_prior": [],
        "sample": [],
        "unnormalize": [],
        "env_step": [],
    }

    from tqdm import tqdm
    num_rollouts = config.log.eval_episodes // config.task.num_envs

    for i in tqdm(range(num_rollouts), desc="Evaluating (Action Chunk Warm Prior)", unit="rollout", position=0):
        ep_reward = [0.0] * config.task.num_envs
        obs, _ = envs.reset()
        t = 0

        # Store previous predictions for warm prior (for each environment)
        # prev_predictions[env_idx] stores the [end:horizon] part from last prediction
        prev_predictions = [None for _ in range(config.task.num_envs)]

        if config.log.save_video:
            logger.video_init(envs.envs[0], enable=True, video_id=str(i))

        pbar_steps = tqdm(
            total=config.task.max_episode_steps,
            desc=f"  Rollout {i+1} steps",
            unit="step",
            position=1,
            leave=False
        )

        while t < config.task.max_episode_steps:
            with timed("normalize", inference_times):
                if config.task.obs_type == "state":
                    obs = obs.astype(np.float32)
                    obs = dataset.normalizer["obs"]["state"].normalize(obs)
                    obs = torch.tensor(
                        obs, device=config.optimization.device, dtype=torch.float32
                    )
                    obs = {"state": obs}
                else:  # image-based observation
                    obs_raw = obs
                    obs = {}
                    for k in obs_raw:
                        obs[k] = obs_raw[k].astype(np.float32)
                        obs[k] = dataset.normalizer["obs"][k].normalize(obs[k])
                        obs[k] = torch.tensor(
                            obs[k],
                            device=config.optimization.device,
                            dtype=torch.float32,
                        )

                # Create warm prior
                if noise_cholesky_L is not None:
                    z = torch.randn(
                        (config.task.num_envs, config.task.horizon, actual_act_dim),
                        device=config.optimization.device,
                    )
                    act_0 = z @ noise_cholesky_L.T  # covariance-based random noise
                else:
                    act_0 = torch.randn(
                        (config.task.num_envs, config.task.horizon, actual_act_dim),
                        device=config.optimization.device,
                    )

                with timed("warm_prior", inference_times):
                    for env_idx in range(config.task.num_envs):

                        prev_pred = prev_predictions[env_idx]
                        if prev_pred is None:
                            # First step: use covariance-based or standard random noise
                            if noise_cholesky_L is not None:
                                z = torch.randn(
                                    config.task.horizon, actual_act_dim,
                                    device=config.optimization.device
                                )
                                act_0[env_idx] = z @ noise_cholesky_L.T
                            else:
                                act_0[env_idx] = torch.randn(
                                    config.task.horizon, actual_act_dim,
                                    device=config.optimization.device
                                )
                        else:
                            # Use previous prediction [8:horizon] as warm prior
                            # For ChiUNet: horizon=16, so [8:16] = 8 elements
                            # For others: horizon=17, so [8:17] = 9 elements
                            prev_len = prev_pred.shape[0]

                            # Convert numpy array to tensor
                            prev_pred_tensor = torch.from_numpy(prev_pred).to(config.optimization.device)

                            if deterministic_eval:
                                # Deterministic mode: use warm prior directly without noise
                                warm_part = prev_pred_tensor
                            else:
                                # Add covariance-based noise to previous prediction
                                z = torch.randn_like(prev_pred_tensor)
                                noise = z @ noise_cholesky_L.T
                                warm_part = prev_pred_tensor + noise

                            # Fill in the warm prior
                            act_0[env_idx, :prev_len, :] = warm_part
                            # Rest is covariance-based noise
                            if prev_len < config.task.horizon:
                                if noise_cholesky_L is not None:
                                    z = torch.randn(
                                        config.task.horizon - prev_len, actual_act_dim,
                                        device=config.optimization.device
                                    )
                                    act_0[env_idx, prev_len:, :] = z @ noise_cholesky_L.T
                                else:
                                    act_0[env_idx, prev_len:, :] = torch.randn(
                                        config.task.horizon - prev_len, actual_act_dim,
                                        device=config.optimization.device
                                    )

            # run sampling (outputs horizon actions: 17 for normal, 16 for ChiUNet)
            with timed("sample", inference_times):
                act_normed = agent.sample(
                    act_0=act_0,
                    obs=obs,
                    num_steps=num_steps,
                    use_ema=True,
                )

            # unnormalize prediction
            with timed("unnormalize", inference_times):
                act_normed = act_normed.detach().to("cpu").numpy()
                act_unnormed = dataset.normalizer["action"].unnormalize(act_normed)

                # Get action by slicing [0:8] for execution
                # For ChiUNet, dataset uses [0:16], so we take [0:8]
                # For other networks, dataset uses [-1:16], so we take [1:9] which is [0:8] in actual time
                # Although obs_steps is already fixed to 1, we clarify this explicitly.
                if config.network.network_type == "chiunet":
                    start = 0  # ChiUNet dataset starts from index 0
                else:
                    start = config.task.obs_steps - 1  # typically 1
                end = start + config.task.act_steps  # typically 8
                act = act_unnormed[:, start:end, :]

                # Save extra future actions for next warm prior (in normalized space)
                # For ChiUNet, save [8:16] = [8:horizon] (total 8 actions for history)

                # For other networks, dataset uses [8:17] (= [7:16] in actual time)
                #   -> Note : We also have to save t=-1 action (total 9 actions for history)
                for env_idx in range(config.task.num_envs):
                    if config.network.network_type == "chiunet":
                        prev_predictions[env_idx] = act_normed[env_idx, end:, :].copy()
                    else:
                        prev_predictions[env_idx] = act_normed[env_idx, end-1:, :].copy()

                if config.task.abs_action and config.task.env_name in [
                    "can", "lift", "square", "tool_hang", "transport",
                ]:
                    act_for_env = dataset.undo_transform_action(act)

            with timed("env_step", inference_times):
                obs, reward, terminated, truncated, info = envs.step(act_for_env)
                _ = terminated | truncated
                ep_reward += reward
                t += config.task.act_steps
                pbar_steps.update(config.task.act_steps)

        pbar_steps.close()
        success = [1.0 if s > 0 else 0.0 for s in ep_reward]

        kit_success = []
        if "kitchen" in config.task.env_name:
            task_completion_counts = [
                len(info[i]["completed_tasks"][0]) for i in range(config.task.num_envs)
            ]
            for num in task_completion_counts:
                sublist = [1 if i < num else 0 for i in range(7)]
                kit_success.append(sublist)
            success = [1 if num >= 4 else 0 for num in task_completion_counts]

        episode_rewards.append(ep_reward)
        episode_steps.append(t)
        episode_success.append(success)
        episode_kit_success.append(kit_success)

    loguru.logger.info(
        f"Nstep: {num_steps} Mean step: {np.nanmean(episode_steps)} "
        f"Mean reward: {np.nanmean(episode_rewards)} Mean success: {np.nanmean(episode_success)}"
    )

    if inference_times["sample"]:
        loguru.logger.info(
            f"Inference perf - Normalize: {np.mean(inference_times['normalize']) * 1000:.2f}ms, "
            f"Warm prior: {np.mean(inference_times['warm_prior']) * 1000:.2f}ms, "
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
        metrics[f"perf/inference_normalize_ms_{num_steps}"] = (
            np.mean(inference_times["normalize"]) * 1000
        )
        metrics[f"perf/inference_warm_prior_ms_{num_steps}"] = (
            np.mean(inference_times["warm_prior"]) * 1000
        )
        metrics[f"perf/inference_sample_ms_{num_steps}"] = (
            np.mean(inference_times["sample"]) * 1000
        )
        metrics[f"perf/inference_unnormalize_ms_{num_steps}"] = (
            np.mean(inference_times["unnormalize"]) * 1000
        )
        metrics[f"perf/inference_env_step_ms_{num_steps}"] = (
            np.mean(inference_times["env_step"]) * 1000
        )

    if "kitchen" in config.task.env_name:
        mean_kit_success = np.mean(np.array(episode_kit_success), axis=(0, 1))
        kit_metrics = {}
        for i in range(7):
            kit_metrics[f"p{i + 1}_NFE{num_steps}"] = mean_kit_success[i]
        metrics.update(kit_metrics)
        loguru.logger.info(f"Kit metrics: {kit_metrics}")

    return metrics


@hydra.main(version_base=None, config_path="configs/", config_name="main")
def main(config):
    """Main pipeline function with action chunk warm prior.

    You can override warm prior noise parameters via command line:
        python train_robomimic_warm_ac.py warm_prior.train_noise_std=0.1
    """
    os.environ["TORCHDYNAMO_INLINE_INBUILT_NN_MODULES"] = "1"

    if torch.cuda.is_available():
        torch.cuda.set_sync_debug_mode("warn")
        torch.set_float32_matmul_precision("high")

    # General config setup
    set_seed(config.optimization.seed)
    limit_threads(1)
    logger = Logger(config, run_name_prefix="AC_")
    loguru.logger.info("Finished setting up logger")

    # Log warm prior configuration (can be overridden via command line)
    loguru.logger.info("=" * 80)
    loguru.logger.info(f"Warm Prior Config: method=action_chunk")
    loguru.logger.info(f"  - train_noise_std: {config.warm_prior.train_noise_std}")
    loguru.logger.info(f"  - deterministic_eval: {config.warm_prior.deterministic_eval}")
    loguru.logger.info("=" * 80)

    # Set horizon for action chunk method
    # Formula: prev (obs_steps-1) + exec (act_steps) + warm_prior (act_steps)
    # This ensures every predicted action serves a purpose (no unused future actions)
    if config.network.network_type == "chiunet":
        config.task.horizon = 16
        loguru.logger.info(f"ChiUNet: horizon set to {config.task.horizon} [0:{config.task.horizon-1}]")
    else:
        config.task.horizon = (config.task.obs_steps - 1) + 2 * config.task.act_steps
        loguru.logger.info(
            f"horizon set to {config.task.horizon} for action chunk warm prior "
            f"({config.task.obs_steps - 1} prev + {config.task.act_steps} exec + {config.task.act_steps} warm_prior)"
        )

    # env setup
    envs = make_vec_env(config.task, seed=config.optimization.seed)
    obs, info = envs.reset()
    if config.task.obs_type == "state":
        config.task.obs_dim = obs.shape[-1]
    else:
        config.task.obs_dim = config.network.emb_dim
    loguru.logger.info("Finished setting up env")

    # dataset setup
    # For ChiUNet with action chunk, we need to use [0:16] instead of [-1:15]
    # Set obs_steps=1 for both dataset and network (do NOT restore for image obs)
    if config.network.network_type == "chiunet":
        config.task.obs_steps = 1  # This makes pad_before = 0
        loguru.logger.warning(
            f"ChiUNet with action chunk: Creating dataset with sequence [0:{config.task.horizon}] "
            f"instead of [-1:{config.task.horizon-1}] (obs_steps set to 1 for consistency)"
        )
        dataset = make_dataset(config.task)
        # MultiImageObsEncoder uses actual data temporal dim, so network must match dataset.
        # For state obs, MLPEncoder reshapes to fixed To, so this wouldn't matter.
        loguru.logger.info(f"obs_steps kept at {config.task.obs_steps} for network initialization")
    else:
        dataset = make_dataset(config.task)
    loguru.logger.info("Finished setting up dataset")

    # Compute covariance-based noise Cholesky factor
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
        # Automatically look for checkpoint to resume from
        latest_checkpoint = logger._ckpt_dir / "model_latest.pt"
        if latest_checkpoint.exists():
            loguru.logger.info(f"Found checkpoint to resume from: {latest_checkpoint}")
            resume_state = agent.load(str(latest_checkpoint), load_optimizer=True)
        else:
            loguru.logger.info("No checkpoint found, starting training from scratch")
    elif config.mode == "train" and not config.optimization.auto_resume:
        loguru.logger.info("Auto-resume disabled, starting training from scratch")

    if config.mode == "train":
        train(config, envs, dataset, agent, logger, noise_cholesky_L=noise_cholesky_L, resume_state=resume_state)
    elif config.mode == "eval":
        agent.eval()

        num_steps_list = get_default_step_list(config.optimization.loss_type)
        for num_steps in num_steps_list:
            metrics = {"step": num_steps}
            metrics.update(eval(config, envs, dataset, agent, logger, num_steps, noise_cholesky_L=noise_cholesky_L))
            logger.log(metrics, category="eval")

        for key, val in metrics.items():
            if "mean_success" in key:
                loguru.logger.info(f"{key} - {val}")
    else:
        raise ValueError("Illegal mode")


if __name__ == "__main__":
    main()
