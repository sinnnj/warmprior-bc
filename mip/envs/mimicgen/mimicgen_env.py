"""Environment factory for MimicGen benchmark tasks.

Mirrors the structure of mip/envs/robomimic/robomimic_env.py but registers
MimicGen custom environments (Coffee, Threading, Stack variants, etc.) by
importing the mimicgen package before creating any robosuite environment.
"""

import collections
import io
import multiprocessing
import os
import sys

import gymnasium as gym
from loguru import logger

from mip.config import TaskConfig
from mip.env_utils import MultiStepWrapper, VideoRecorder, VideoRecordingWrapper


# All MimicGen-registered environment names (D-variant reset distributions)
MIMICGEN_ENVS = {
    "Coffee_D0", "Coffee_D1", "Coffee_D2",
    "CoffeePreparation_D0", "CoffeePreparation_D1",
    "Stack_D0", "Stack_D1",
    "StackThree_D0", "StackThree_D1",
    "Square_D0", "Square_D1", "Square_D2",
    "Threading_D0", "Threading_D1", "Threading_D2",
    "ThreePieceAssembly_D0", "ThreePieceAssembly_D1", "ThreePieceAssembly_D2",
    "NutAssembly_D0",
    "MugCleanup_D0", "MugCleanup_D1", "MugCleanup_O1", "MugCleanup_O2",
    "PickPlace_D0",
    # Base envs (no distribution variant)
    "Coffee", "Threading", "ThreePieceAssembly", "MugCleanup",
    "CoffeePreparation", "StackThree",
}


def make_env(task_config: TaskConfig, idx, render=False, seed=None):
    if task_config.env_name in MIMICGEN_ENVS:
        return make_mimicgen_env(task_config, idx, render, seed=seed)
    else:
        raise ValueError(f"Environment {task_config.env_name} not supported by MimicGen wrapper")


def make_vec_env(task_config: TaskConfig, seed=None):
    original_stdout = sys.stdout
    sys.stdout = io.StringIO()

    if task_config.num_envs == 1 or task_config.save_video:
        vnc_env_class = gym.vector.SyncVectorEnv
        init_lock = None
    else:
        vnc_env_class = gym.vector.AsyncVectorEnv
        if task_config.obs_type == "image":
            init_lock = multiprocessing.Lock()
        else:
            init_lock = None

    try:
        if vnc_env_class == gym.vector.AsyncVectorEnv:
            envs = vnc_env_class(
                [
                    make_mimicgen_env(task_config, idx, False, seed=seed, init_lock=init_lock)
                    for idx in range(task_config.num_envs)
                ],
                shared_memory=False,
            )
        else:
            envs = vnc_env_class(
                [
                    make_mimicgen_env(task_config, idx, False, seed=seed, init_lock=init_lock)
                    for idx in range(task_config.num_envs)
                ],
            )
    finally:
        sys.stdout = original_stdout
    return envs


def _patch_egl_probe():
    """Monkey-patch egl_probe to skip slow device probing.

    When MUJOCO_EGL_DEVICE_ID is set, returns that device directly instead of
    probing all EGL devices (which can take minutes on multi-GPU machines with
    problematic devices).
    """
    device_id = os.environ.get("MUJOCO_EGL_DEVICE_ID", None)
    if device_id is None:
        return
    try:
        import egl_probe
        egl_probe.get_available_devices = lambda: [int(device_id)]
    except ImportError:
        pass


_mesh_inertia_patched = False


def _patch_mesh_inertia():
    """Set inertia="shell" on all <mesh> elements to fix MuJoCo 3.x errors.

    MuJoCo 3.x raises ValueError for meshes with very small volumes
    (e.g. Sawyer robot head visual meshes). Adding inertia="shell" to the
    <mesh> XML element tells MuJoCo to use shell-based inertia computation,
    which avoids the volume check entirely.

    We patch mujoco.MjModel.from_xml_string globally so it applies to both
    standalone robot model compilation and full environment model compilation.
    """
    global _mesh_inertia_patched
    if _mesh_inertia_patched:
        return
    _mesh_inertia_patched = True

    try:
        import xml.etree.ElementTree as ET

        import mujoco

        _original_from_xml_string = mujoco.MjModel.from_xml_string

        def _patched_from_xml_string(xml_string, assets=None):
            root = ET.fromstring(xml_string)
            for mesh_elem in root.iter("mesh"):
                if mesh_elem.get("inertia") is None:
                    mesh_elem.set("inertia", "shell")
            xml_string = ET.tostring(root, encoding="unicode")
            if assets is not None:
                return _original_from_xml_string(xml_string, assets)
            return _original_from_xml_string(xml_string)

        mujoco.MjModel.from_xml_string = staticmethod(_patched_from_xml_string)
    except Exception:
        pass


def make_mimicgen_env(task_config: TaskConfig, idx, render=False, seed=None, init_lock=None):
    from mip.envs.robomimic.robomimic_image_wrapper import RobomimicImageWrapper
    from mip.envs.robomimic.robomimic_lowdim_wrapper import RobomimicLowdimWrapper

    def thunk():
        env_idx = idx
        import multiprocessing
        pid = os.getpid()
        is_main_process = multiprocessing.parent_process() is None

        _patch_egl_probe()
        _patch_mesh_inertia()

        if is_main_process and init_lock is not None:
            logger.info(f"Env {env_idx} in Main PID {pid}: Creating dummy env (no rendering)")
        else:
            logger.info(f"Thunk starting for Env {env_idx} in PID {pid}")

        # Register MimicGen environments in robosuite
        import mimicgen  # noqa: F401
        import robomimic.utils.env_utils as EnvUtils
        import robomimic.utils.file_utils as FileUtils
        import robomimic.utils.obs_utils as ObsUtils

        def create_env(env_meta, obs_keys=None, shape_meta=None, enable_render=True):
            if is_main_process and init_lock is not None:
                enable_render = False

            if task_config.obs_type == "state":
                ObsUtils.initialize_obs_modality_mapping_from_dict(
                    {"low_dim": obs_keys}
                )
            else:
                modality_mapping = collections.defaultdict(list)
                for key, attr in shape_meta["obs"].items():
                    modality_mapping[attr.get("type", "low_dim")].append(key)
                ObsUtils.initialize_obs_modality_mapping_from_dict(modality_mapping)

            need_render_offscreen = (
                task_config.obs_type == "image" or task_config.save_video
            )

            env = EnvUtils.create_env_from_metadata(
                env_meta=env_meta,
                render=False,
                render_offscreen=need_render_offscreen and enable_render,
                use_image_obs=enable_render if task_config.obs_type == "image" else False,
            )
            return env

        # Get dataset path
        if hasattr(task_config, "dataset_repo") and task_config.dataset_repo and \
           hasattr(task_config, "dataset_filename") and task_config.dataset_filename:
            from huggingface_hub import hf_hub_download
            dataset_path = hf_hub_download(
                repo_id=task_config.dataset_repo,
                filename=task_config.dataset_filename,
                repo_type="dataset",
            )
        elif hasattr(task_config, "dataset_path") and task_config.dataset_path:
            dataset_path = os.path.expanduser(task_config.dataset_path)
        else:
            raise ValueError(
                "Either dataset_repo/dataset_filename or dataset_path must be provided"
            )

        env_meta = FileUtils.get_env_metadata_from_dataset(dataset_path)

        # Convert old-style controller config to v1.5 composite format.
        # MimicGen datasets store {"type": "OSC_POSE", ...} directly,
        # but robosuite v1.5+ expects {"type": "BASIC", "body_parts": {"right": {...}}}.
        cc = env_meta["env_kwargs"].get("controller_configs", {})
        if isinstance(cc, dict) and cc.get("type") in ("OSC_POSE", "OSC_POSITION", "IK_POSE", "JOINT_POSITION", "JOINT_VELOCITY", "JOINT_TORQUE"):
            old_type = cc["type"]
            part_config = dict(cc)
            if "control_delta" in part_config:
                del part_config["control_delta"]
            if "gripper" not in part_config:
                part_config["gripper"] = {"type": "GRIP"}
            env_meta["env_kwargs"]["controller_configs"] = {
                "type": "BASIC",
                "body_parts": {
                    "right": part_config,
                },
            }
            logger.info(f"Converted legacy controller config (type={old_type}) to BASIC composite format")

        if task_config.obs_type == "image":
            env_meta["env_kwargs"]["use_object_obs"] = False
        abs_action = task_config.abs_action
        if abs_action:
            right_cfg = env_meta["env_kwargs"]["controller_configs"].get("body_parts", {}).get("right", env_meta["env_kwargs"]["controller_configs"])
            right_cfg["control_delta"] = False

        if init_lock is not None and not is_main_process:
            init_lock.acquire()
            logger.info(f"Env {env_idx}: Acquired init lock, starting rendering context setup")

        try:
            if task_config.obs_type == "state":
                env = create_env(env_meta=env_meta, obs_keys=task_config.obs_keys)
                env = RobomimicLowdimWrapper(
                    env=env,
                    obs_keys=task_config.obs_keys,
                    init_state=None,
                    render_hw=(256, 256),
                    render_camera_name="agentview",
                )
            else:
                logger.info(f"Env {env_idx}: Step 1 - Before create_env")
                env = create_env(
                    env_meta=env_meta, shape_meta=task_config.shape_meta
                )
                logger.info(f"Env {env_idx}: Step 2 - After create_env")
                env.env.hard_reset = False
                logger.info(f"Env {env_idx}: Step 3 - Before RobomimicImageWrapper")
                env = RobomimicImageWrapper(
                    env=env,
                    shape_meta=task_config.shape_meta,
                    init_state=None,
                    render_obs_key=task_config.render_obs_key,
                )
                logger.info(f"Env {env_idx}: Step 4 - After RobomimicImageWrapper")
        finally:
            if init_lock is not None and not is_main_process:
                logger.info(f"Env {env_idx}: Rendering context initialized, releasing lock")
                init_lock.release()

        video_recoder = VideoRecorder.create_h264(
            fps=10,
            codec="h264",
            input_pix_fmt="rgb24",
            crf=22,
            thread_type="FRAME",
            thread_count=1,
        )
        file_path = None if not render else "results/video.mp4"
        env = VideoRecordingWrapper(
            env, video_recoder, file_path=file_path, steps_per_render=2
        )
        env = MultiStepWrapper(
            env,
            n_obs_steps=task_config.obs_steps,
            n_action_steps=task_config.act_steps,
            max_episode_steps=task_config.max_episode_steps,
        )
        if seed is not None:
            env.seed(seed + env_idx)
            logger.info(f"Env {env_idx} seed: {seed + env_idx}")
        return env

    return thunk
