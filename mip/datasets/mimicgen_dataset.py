"""MimicGen dataset module.

Reuses RobomimicDataset / RobomimicImageDataset since MimicGen produces
HDF5 files with the identical structure (data/demo_*/actions, obs, etc.).
The only difference is the HuggingFace repo and task-name mapping.
"""

import os

from huggingface_hub import hf_hub_download
from loguru import logger

from mip.datasets.robomimic_dataset import RobomimicDataset, RobomimicImageDataset


MIMICGEN_HF_REPO = "amandlek/mimicgen_datasets"


def make_dataset(task_config, mode="train"):
    """Create a dataset for a MimicGen task.

    Supports both HuggingFace download and local dataset paths.
    Reuses the robomimic dataset classes since the HDF5 format is identical.
    """
    if hasattr(task_config, "dataset_path") and task_config.dataset_path:
        dataset_path = os.path.expanduser(task_config.dataset_path)
        logger.info(f"Using local dataset: {dataset_path}")
    elif hasattr(task_config, "dataset_repo") and task_config.dataset_repo and \
         hasattr(task_config, "dataset_filename") and task_config.dataset_filename:
        logger.info(
            f"Downloading dataset from {task_config.dataset_repo}/{task_config.dataset_filename}"
        )
        dataset_path = hf_hub_download(
            repo_id=task_config.dataset_repo,
            filename=task_config.dataset_filename,
            repo_type="dataset",
        )
        logger.info(f"Downloaded dataset to: {dataset_path}")
    else:
        raise ValueError(
            "Either dataset_repo/dataset_filename or dataset_path must be provided"
        )

    if task_config.obs_type == "state":
        return RobomimicDataset(
            dataset_path,
            horizon=task_config.horizon,
            obs_keys=task_config.obs_keys,
            pad_before=task_config.obs_steps - 1,
            pad_after=task_config.act_steps - 1,
            abs_action=task_config.abs_action,
            mode=mode,
            val_dataset_percentage=task_config.val_dataset_percentage,
            use_action_history=getattr(task_config, "use_action_history", False),
            action_history_steps=getattr(task_config, "action_history_steps", 1),
        )
    elif task_config.obs_type == "image":
        return RobomimicImageDataset(
            dataset_path,
            horizon=task_config.horizon,
            shape_meta=task_config.shape_meta,
            n_obs_steps=task_config.obs_steps,
            pad_before=task_config.obs_steps - 1,
            pad_after=task_config.act_steps - 1,
            abs_action=task_config.abs_action,
            val_dataset_percentage=task_config.val_dataset_percentage,
            mode=mode,
        )
    else:
        raise ValueError(f"Invalid observation type: {task_config.obs_type}")
