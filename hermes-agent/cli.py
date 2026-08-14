"""
Hermes Agent CLI 入口。

启动后进入交互式 REPL：
- 直接输入文字与 Agent 对话
- /new          开新会话
- /list         列出历史会话
- /use <id>     切换到某个历史会话（载入其消息历史）
- /help         显示命令
- q / quit      退出

每轮对话会持久化到 state.db，重启后用 /use 可以接着聊。
"""
import sys
from pathlib import Path

# 把 hermes-agent 目录加入 sys.path，
# 让各模块的绝对导入（from config import ... / from tools import ...）生效
sys.path.insert(0, str(Path(__file__).resolve().parent))

from agent.graph import build_graph  # noqa: E402
from config import get_config  # noqa: E402
from memory import get_store  # noqa: E402


def print_help():
    print("命令: /new 开新会话 | /list 列会话 | /use <id> 切会话 | /help | q 退出")


def session_exists(store, sid: str) -> bool:
    return any(s["id"] == sid for s in store.list_sessions())


def main():
    cfg = get_config()
    app = build_graph()
    store = get_store()

    # 启动即新建一个会话
    session_id = store.create_session()
    print(f"🚀 Hermes 已启动 (会话 {session_id})，模型 {cfg['model']}")
    print_help()

    # 当前会话的消息历史（LangChain 可接受 (role, content) 元组）
    chat_history = []

    # recursion_limit：LangGraph 每次思考循环走 2 个节点(chatbot+tools)，
    # 配置里的 max_iterations 是"思考轮数"，这里换算成节点步数并留一点余量
    max_iter = cfg.get("agent", {}).get("max_iterations", 10)
    recursion_limit = max_iter * 2 + 2

    while True:
        try:
            user_input = input("\n👤 你: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n👋 再见")
            break

        if not user_input:
            continue

        # ---------- 命令 ----------
        if user_input.lower() in ("q", "quit", "exit"):
            print("👋 再见")
            break
        if user_input == "/new":
            session_id = store.create_session()
            chat_history = []
            print(f"✅ 新会话 {session_id}")
            continue
        if user_input == "/list":
            rows = store.list_sessions()
            if not rows:
                print("  (暂无历史会话)")
            for s in rows:
                print(f"  {s['id']}  {s['created_at']}  {s['title']}")
            continue
        if user_input.startswith("/use "):
            sid = user_input[5:].strip()
            if not session_exists(store, sid):
                print(f"⚠️ 没找到会话 {sid}")
                continue
            session_id = sid
            msgs = store.get_messages(sid)
            chat_history = [(role, content) for role, content in msgs]
            print(f"✅ 切换到会话 {session_id}，载入 {len(msgs)} 条历史")
            continue
        if user_input == "/help":
            print_help()
            continue

        # ---------- 普通对话 ----------
        store.add_message(session_id, "user", user_input)
        chat_history.append(("user", user_input))

        final_state = None
        for event in app.stream(
            {"messages": chat_history},
            config={"recursion_limit": recursion_limit},
        ):
            for node_name, node_state in event.items():
                latest = node_state["messages"][-1]
                if node_name == "tools":
                    preview = str(latest.content)[:100].replace("\n", " ")
                    print(f"  🛠️ [{latest.name}] {preview}")
                elif node_name == "chatbot" and not latest.tool_calls:
                    print(f"\n🤖 {latest.content}")
            final_state = event

        # 用图里最终的 messages 列表更新内存历史
        if final_state:
            chat_history = list(final_state.values())[0]["messages"]
            # 持久化最后一条 assistant 文本回复（跳过工具调用消息）
            for msg in reversed(chat_history):
                if (
                    getattr(msg, "type", "") == "ai"
                    and msg.content
                    and not msg.tool_calls
                ):
                    store.add_message(session_id, "assistant", msg.content)
                    break


if __name__ == "__main__":
    main()
