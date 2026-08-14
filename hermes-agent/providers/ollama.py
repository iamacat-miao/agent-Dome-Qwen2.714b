"""
Ollama 供应商适配。

职责：把 config.yaml 里 provider 段的配置打包成 ChatOllama 实例。
只负责"造模型"，不负责绑定工具（工具绑定在 agent/graph.py 里做）。
"""
from langchain_ollama import ChatOllama


def build_llm():
    """
    根据配置构建 ChatOllama 实例。
    """
    from config import get_config

    cfg = get_config()
    return ChatOllama(
        model=cfg["model"],
        temperature=cfg.get("temperature", 0.1),
        base_url=cfg.get("base_url", "http://localhost:11434"),
    )
