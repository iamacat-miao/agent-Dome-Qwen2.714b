"""
SQLite 会话/消息存储。

对应架构里的 state.db。负责把每次对话的会话和消息持久化，
让 Agent 能跨会话回忆历史。

表结构：
- sessions:  id(主键) / title / created_at
- messages:  id(主键) / session_id(外键) / role(user|assistant|tool) / content / created_at

设计说明：
- 用 sqlite3 标准库，零依赖
- 单例 store，整个进程共用一个连接
"""
import sqlite3
import uuid
from datetime import datetime
from pathlib import Path


class MemoryStore:
    """会话与消息的持久化存储。"""

    def __init__(self, db_path: str):
        # 确保父目录存在（state.db 可能配置在还不存在的目录里）
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        # check_same_thread=False：LangGraph 可能在不同线程回调，放宽限制
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_tables()

    def _init_tables(self):
        """建表（已存在则跳过）。"""
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                id         TEXT PRIMARY KEY,
                title      TEXT,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS messages (
                id         TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                role       TEXT NOT NULL,
                content    TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (session_id) REFERENCES sessions(id)
            );
            CREATE INDEX IF NOT EXISTS idx_messages_session
                ON messages(session_id);
            """
        )
        self.conn.commit()

    # ---------- 会话 ----------

    def create_session(self, title: str = "") -> str:
        """新建一个会话，返回 session_id。"""
        session_id = uuid.uuid4().hex[:12]
        self.conn.execute(
            "INSERT INTO sessions (id, title, created_at) VALUES (?, ?, ?)",
            (session_id, title, datetime.now().isoformat(timespec="seconds")),
        )
        self.conn.commit()
        return session_id

    def list_sessions(self):
        """列出所有会话（最新的在前）。"""
        cur = self.conn.execute(
            "SELECT id, title, created_at FROM sessions ORDER BY created_at DESC"
        )
        return [dict(row) for row in cur.fetchall()]

    # ---------- 消息 ----------

    def add_message(self, session_id: str, role: str, content: str):
        """追加一条消息到指定会话。"""
        self.conn.execute(
            "INSERT INTO messages (id, session_id, role, content, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (
                uuid.uuid4().hex[:12],
                session_id,
                role,
                content,
                datetime.now().isoformat(timespec="seconds"),
            ),
        )
        self.conn.commit()

    def get_messages(self, session_id: str):
        """
        取出指定会话的全部消息，按时间正序。
        返回 [(role, content), ...]，供 agent 重建对话上下文。
        """
        cur = self.conn.execute(
            "SELECT role, content FROM messages WHERE session_id = ? "
            "ORDER BY created_at ASC",
            (session_id,),
        )
        return [(row["role"], row["content"]) for row in cur.fetchall()]


# ---------- 单例 ----------

_store: MemoryStore | None = None


def get_store() -> MemoryStore:
    """
    获取全局唯一的 MemoryStore 实例。
    首次调用时根据 config 的 state_db 路径创建。
    """
    global _store
    if _store is None:
        from config import get_config

        cfg = get_config()
        _store = MemoryStore(cfg["paths"]["state_db"])
    return _store
