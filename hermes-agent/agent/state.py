"""
LangGraph 状态定义。

State 只有一个字段 messages，用 add_messages reducer 累加：
每次节点返回的新消息会被追加到列表，而不是覆盖。
这是 LangGraph 多轮对话的标准写法。
"""
from typing import Annotated
from typing_extensions import TypedDict
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class State(TypedDict):
    """对话状态：消息历史。"""
    messages: Annotated[list[BaseMessage], add_messages]
