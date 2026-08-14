"""
配置读取模块。

职责：
- 读取项目根目录下的 config.yaml
- 把里面的相对路径解析成绝对路径
- 暴露一个 get_config() 函数给其他模块使用

设计说明：
- 用 pathlib 处理路径，跨平台兼容
- 配置只读一次，缓存为模块级变量，避免重复 IO
"""
from pathlib import Path
from typing import Any, Dict

import yaml

# 项目根目录：本文件位于 hermes-agent/config.py，根目录是上一级
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# 配置文件绝对路径
CONFIG_PATH = PROJECT_ROOT / "config.yaml"

# 缓存：避免每次调用都重新读盘
_config_cache: Dict[str, Any] | None = None


def _resolve_paths(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """
    把 config.yaml 里 paths 段的相对路径全部转成绝对路径。

    原因：工具模块（file/terminal/memory）后面需要绝对路径来读写，
    在这里统一解析，其他地方就不用各自处理了。
    """
    paths = cfg.get("paths", {})
    resolved = {}
    for key, rel in paths.items():
        # 相对路径基于项目根目录拼接；如果用户填的本来就是绝对路径，直接用
        p = Path(rel)
        resolved[key] = str(p if p.is_absolute() else (PROJECT_ROOT / p))
    cfg["paths"] = resolved
    return cfg


def get_config() -> Dict[str, Any]:
    """
    读取并返回完整配置字典。

    首次调用时读盘 + 解析路径，之后返回缓存。
    """
    global _config_cache
    if _config_cache is not None:
        return _config_cache

    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    cfg = _resolve_paths(cfg)
    _config_cache = cfg
    return cfg


def get_soul_prompt() -> str:
    """
    读取 SOUL.md 作为系统人格 prompt。

    单独拿出来是因为 system prompt 由 agent/graph.py 在构建消息时拼进去。
    """
    cfg = get_config()
    soul_path = Path(cfg["paths"]["soul"])
    if not soul_path.exists():
        # 人格文件缺失不致命，给个默认 prompt 兜底
        return "你是一个本地开发 Agent，请用中文回复。"
    return soul_path.read_text(encoding="utf-8")
