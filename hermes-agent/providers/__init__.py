"""
Provider 适配层。

职责：根据 config.yaml 里的 provider 字段，返回对应的 LLM 实例。
现在只实现了 ollama，以后要接 deepseek/OpenAI/anthropic 时，
新增一个模块文件 + 在 get_llm() 里加一个分支即可。
"""
from providers import ollama


def get_llm():
    """
    LLM 工厂函数。

    根据 config 的 provider 字段选择适配器。
    返回一个已绑定工具的 LangChain LLM 实例（绑定由 agent/graph.py 负责）。
    """
    from config import get_config

    cfg = get_config()
    provider = cfg.get("provider", "ollama")

    if provider == "ollama":
        return ollama.build_llm()
    # 未来扩展：
    # elif provider == "deepseek":
    #     return deepseek.build_llm()
    raise ValueError(f"不支持的 provider: {provider}")
