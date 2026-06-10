import os
from pathlib import Path
from typing import Any, Dict, Optional

import yaml
from ament_index_python.packages import get_package_share_directory

_raw_config: Optional[Dict[str, Any]] = None
_loaded_config_path: Optional[Path] = None


def default_config_path() -> Path:
    override = os.environ.get("COMAR_ROBOT_CONFIG")
    if override:
        return Path(override)
    share_dir = Path(get_package_share_directory("robot_code"))
    return share_dir / "config.yaml"


def load_robot_config(config_path: Optional[os.PathLike] = None) -> Dict[str, Any]:
    global _raw_config, _loaded_config_path
    path = Path(config_path) if config_path else default_config_path()
    if _raw_config is None or _loaded_config_path != path:
        with open(path, encoding="utf-8") as f:
            _raw_config = yaml.safe_load(f)
        _loaded_config_path = path
    return _raw_config


def build_server_url(config: Optional[Dict[str, Any]] = None) -> str:
    cfg = config or load_robot_config()
    server = cfg["server"]
    ip = server["server_ip"]
    port = server["port"]
    path = server.get("process_path", "/process")
    if not path.startswith("/"):
        path = "/" + path
    return f"http://{ip}:{port}{path}"
