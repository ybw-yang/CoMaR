import os
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

_SERVER_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_CONFIG = _SERVER_ROOT / "config.yaml"

_raw_config: Optional[Dict[str, Any]] = None
_resolved_paths: Optional[Dict[str, str]] = None
_bert_config_cache = None
_loaded_config_path: Optional[Path] = None


def server_root() -> Path:
    return _SERVER_ROOT


def config_file() -> Path:
    override = os.environ.get("COMAR_SERVER_CONFIG")
    return Path(override) if override else _DEFAULT_CONFIG


def init_paths(config_path: Optional[os.PathLike] = None) -> None:
    global _raw_config, _resolved_paths, _bert_config_cache, _loaded_config_path
    path = Path(config_path) if config_path else config_file()
    with open(path, encoding="utf-8") as f:
        _raw_config = yaml.safe_load(f)
    _resolved_paths = {
        key: resolve_path(value)
        for key, value in _raw_config["paths"].items()
    }
    _loaded_config_path = path
    _bert_config_cache = None


def load_raw_config(config_path: Optional[os.PathLike] = None) -> Dict[str, Any]:
    path = Path(config_path) if config_path else config_file()
    if _raw_config is None or _loaded_config_path != path:
        init_paths(config_path)
    return _raw_config


def resolve_path(path: str) -> str:
    p = Path(path)
    if p.is_absolute():
        return str(p)
    return str((_SERVER_ROOT / p).resolve())


def get_path(name: str) -> str:
    if _resolved_paths is None:
        init_paths()
    if name not in _resolved_paths:
        raise KeyError(f"Unknown path key '{name}' in config.yaml paths section")
    return _resolved_paths[name]


def get_bert_config():
    global _bert_config_cache
    if _bert_config_cache is None:
        from transformers import BertModel

        _bert_config_cache = BertModel.config_class.from_pretrained(
            get_path("bert_config")
        )
    return _bert_config_cache


def build_trainer_config(config_path: Optional[os.PathLike] = None) -> Dict[str, Any]:
    init_paths(config_path)
    cfg = _raw_config
    paths = cfg["paths"]
    model = cfg["model"]
    il = cfg["il"]
    server = cfg["server"]

    camera = cfg.get("camera", {})
    deployment = cfg.get("deployment", {})

    return {
        "SEED": server["seed"],
        "Server_IP": server["server_ip"],
        "Robot_IP": server["robot_ip"],
        "FASTAPI_PORT": int(server.get("port", 5000)),
        "COMM_DEBUG": bool(server.get("comm_debug", False)),
        "DEPLOYMENT": {
            "reuse_spatial_memory": deployment.get("reuse_spatial_memory", True),
            "skip_observe_when_reusing": deployment.get("skip_observe_when_reusing", True),
            "save_step_viz": deployment.get("save_step_viz", False),
            "save_detailed_viz": deployment.get("save_detailed_viz", False),
            "occupancy_height_thresh": float(deployment.get("occupancy_height_thresh", 0.0)),
        },
        "CAMERA": {
            "fx": float(camera.get("fx", 606.53)),
            "fy": float(camera.get("fy", 321.41)),
            "width": int(camera.get("width", 640)),
            "height": int(camera.get("height", 480)),
            "depth_unit": camera.get("depth_unit", "auto"),
        },
        "MODEL": {
            "task_type": model["task_type"],
            "pretrained_path": resolve_path(paths["model_weights"]),
            "clip_path": resolve_path(paths["clip"]),
            "bert_config": resolve_path(paths["bert_config"]),
            "bert_config_rxr": resolve_path(paths["bert_config_rxr"]),
            "fix_lang_embedding": model["fix_lang_embedding"],
            "fix_pano_embedding": model["fix_pano_embedding"],
            "use_depth_embedding": model["use_depth_embedding"],
            "use_sprels": model["use_sprels"],
            "merge_ghost": model["merge_ghost"],
            "consume_ghost": model["consume_ghost"],
            "spatial_output": model["spatial_output"],
            "RGB_ENCODER": model["rgb_encoder"],
            "VISUAL_DIM": model["visual_dim"],
            "INSTRUCTION_ENCODER": model["instruction_encoder"],
        },
        "IL": {
            "ckpt_to_load": resolve_path(paths["ckpt"]),
            "max_traj_len": il["max_traj_len"],
            "max_text_len": il["max_text_len"],
            "loc_noise": il["loc_noise"],
            "back_algo": il["back_algo"],
        },
        "PATHS": {key: resolve_path(value) for key, value in paths.items()},
    }
