"""
工具装配层。

职责：根据 config.yaml 里 tools 段的开关，把启用的工具收集成一个列表
返回给 agent/graph.py 绑定给 LLM。

新增工具时：
1. 在对应模块里用 @tool 定义
2. 在下面 get_tools() 里按开关拼进列表
"""
from tools import file, terminal


def get_tools():
    """
    返回当前启用的工具列表。

    根据 config.tools 的布尔开关决定是否包含某类工具。
    """
    from config import get_config

    cfg = get_config()
    tools_cfg = cfg.get("tools", {})

    enabled = []
    if tools_cfg.get("file", True):
        enabled += [file.list_directory, file.read_file, file.write_file]
    if tools_cfg.get("terminal", True):
        enabled += [terminal.run_command, terminal.run_dev_server]
    return enabled
