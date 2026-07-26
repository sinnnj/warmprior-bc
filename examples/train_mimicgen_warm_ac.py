"""Training pipeline for MimicGen tasks with action chunk warm prior.

Mirrors train_robomimic_warm_ac.py but uses MimicGen environments and datasets.
The model predicts 17 actions [-1:16], uses [0:8] for execution, and [8:16] for
the next warm prior with added noise.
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


def train(config: Config, envs, dataset, agent, logger, noise_cholesky_L=None, resume_state=None):
    if config.network.network_type == "chiunet":
        expected_horizon = 16
        if config.task.horizon != expected_horizon:
            loguru.logger.warning(
                f"ChiUNet action chunk warm prior: horizon is {config.task.horizon}, "
                f"expected {expected_horizon}. This should have been set in main()."
            )
    else:
        if config.task.horizon != 17:
            loguru.logger.warning(
                f"Action chunk warm prior requires horizon=17, but got {config.task.horizon}. "
                "This should have been set in main()."
            )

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

            if config.network.network_type == "chiunet":
                start = 0
            else:
                start = config.task.obs_steps - 1
            end = start + config.task.act_steps

            with timed("ac_prior", perf_times):
                if noise_cholesky_L is not None:
                    z = torch.randn_like(act)
                    act_0 = z @ noise_cholesky_L.T
                    z_warm = torch.randn_like(act[:, :end, :])
                    noise = z_warm @ noise_cholesky_L.T
                else:
                    act_0 = torch.randn_like(act)
                    noise = torch.randn_like(act[:, :end, :]) * config.warm_prior.train_noise_std
                act_0[:, :end, :] = act[:, :end, :] + noise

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
                metrics.update(eval(config, envs, dataset, agent, logger, num_steps, noise_cholesky_L=noise_cholesky_L))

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


def eval(config: Config, envs, dataset, agent, logger, num_steps=1, noise_cholesky_L=None):
    sample_action = dataset.replay_buffer["action"][0]
    actual_act_dim = sample_action.shape[-1]
    loguru.logger.info(f"Action dimension: {actual_act_dim}")

    deterministic_eval = getattr(config.warm_prior, "deterministic_eval", False)
    if deterministic_eval:
        loguru.logger.info("Deterministic eval mode: using warm prior directly without noise")

    episode_rewards = []
    episode_steps = []
    episode_success = []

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

                if noise_cholesky_L is not None:
                    z = torch.randn(
                        (config.task.num_envs, config.task.horizon, actual_act_dim),
                        device=config.optimization.device,
                    )
                    act_0 = z @ noise_cholesky_L.T
                else:
                    act_0 = torch.randn(
                        (config.task.num_envs, config.task.horizon, actual_act_dim),
                        device=config.optimization.device,
                    )

                with timed("warm_prior", inference_times):
                    for env_idx in range(config.task.num_envs):
                        prev_pred = prev_predictions[env_idx]
                        if prev_pred is None:
                            if noise_cholesky_L is not None:
                                z = torch.randn(config.task.horizon, actual_act_dim, device=config.optimization.device)
                                act_0[env_idx] = z @ noise_cholesky_L.T
                            else:
                                act_0[env_idx] = torch.randn(config.task.horizon, actual_act_dim, device=config.optimization.device)
                        else:
                            prev_len = prev_pred.shape[0]
                            prev_pred_tensor = torch.from_numpy(prev_pred).to(config.optimization.device)

                            if deterministic_eval:
                                warm_part = prev_pred_tensor
                            else:
                                z = torch.randn_like(prev_pred_tensor)
                                noise = z @ noise_cholesky_L.T
                                warm_part = prev_pred_tensor + noise

                            act_0[env_idx, :prev_len, :] = warm_part
                            if prev_len < config.task.horizon:
                                if noise_cholesky_L is not None:
                                    z = torch.randn(config.task.horizon - prev_len, actual_act_dim, device=config.optimization.device)
                                    act_0[env_idx, prev_len:, :] = z @ noise_cholesky_L.T
                                else:
                                    act_0[env_idx, prev_len:, :] = torch.randn(config.task.horizon - prev_len, actual_act_dim, device=config.optimization.device)

            with timed("sample", inference_times):
                act_normed = agent.sample(act_0=act_0, obs=obs, num_steps=num_steps, use_ema=True)

            with timed("unnormalize", inference_times):
                act_normed = act_normed.detach().to("cpu").numpy()
                act_unnormed = dataset.normalizer["action"].unnormalize(act_normed)

                if config.network.network_type == "chiunet":
                    start = 0
                else:
                    start = config.task.obs_steps - 1
                end = start + config.task.act_steps
                act = act_unnormed[:, start:end, :]

                for env_idx in range(config.task.num_envs):
                    if config.network.network_type == "chiunet":
                        prev_predictions[env_idx] = act_normed[env_idx, end:, :].copy()
                    else:
                        prev_predictions[env_idx] = act_normed[env_idx, end - 1:, :].copy()

                if config.task.abs_action:
                    act = dataset.undo_transform_action(act)

            with timed("env_step", inference_times):
                obs, reward, terminated, truncated, info = envs.step(act)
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
        metrics[f"perf/inference_normalize_ms_{num_steps}"] = np.mean(inference_times["normalize"]) * 1000
        metrics[f"perf/inference_warm_prior_ms_{num_steps}"] = np.mean(inference_times["warm_prior"]) * 1000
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
    logger = Logger(config, run_name_prefix="MG_AC_")
    loguru.logger.info("Finished setting up logger")

    loguru.logger.info("=" * 80)
    loguru.logger.info("Warm Prior Config: method=action_chunk")
    loguru.logger.info(f"  - train_noise_std: {config.warm_prior.train_noise_std}")
    loguru.logger.info(f"  - deterministic_eval: {config.warm_prior.deterministic_eval}")
    loguru.logger.info("=" * 80)

    if config.network.network_type == "chiunet":
        config.task.horizon = 16
        loguru.logger.info(f"ChiUNet: horizon set to {config.task.horizon} [0:15]")
    else:
        config.task.horizon = 17
        loguru.logger.info(f"horizon set to {config.task.horizon} for action chunk warm prior [-1:16]")

    envs = make_vec_env(config.task, seed=config.optimization.seed)
    obs, info = envs.reset()
    if config.task.obs_type == "state":
        config.task.obs_dim = obs.shape[-1]
    else:
        config.task.obs_dim = config.network.emb_dim
    loguru.logger.info("Finished setting up env")

    if config.network.network_type == "chiunet":
        config.task.obs_steps = 1
        loguru.logger.warning(
            f"ChiUNet with action chunk: Creating dataset with sequence [0:{config.task.horizon}] "
            f"instead of [-1:{config.task.horizon-1}] (obs_steps set to 1 for consistency)"
        )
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
