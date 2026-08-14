"""
幻觉拦截器（独立模块）。

针对 qwen2.5-coder:7b 等小模型不正经调用工具、
而是把工具调用打印成纯文本的情况，做兜底转换。

支持四类拦截：
1. JSON 代码块                ```json ... ```                  —— 捕获 run_command 等短命令
2. 带 filepath 的代码块       ```lang filepath="..." ```       —— 捕获 write_file（避开 JSON 转义大代码）
3. 口语化"动词+路径"          "读取文件 D:\\xxx"               —— 中文自然语言强转
4. 纯意图+上下文路径回退      "请先列出目录内容" + 上下文有路径 —— 用最近对话里的路径补参数
5. 报错兜底                   "Can't resolve 'xxx'"            —— 自动 npm install xxx
6. 重复失败动作拦截           上次 run_dev_server + 用户报错    —— 清掉重复的 run_dev_server

辅助函数：
- extract_paths_from_messages      从 messages 提取最近路径
- has_error_in_last_user_message   判断用户是否在报错
- extract_last_tool_name           取最近一次工具调用名
- dedupe_tool_calls                去掉完全相同的重复工具调用
- explore_for_task                 改造任务探索补全（模型不读 src/package.json 时补上）

抽成独立模块的原因：
- graph.py 的 chatbot 节点保持干净
- 以后可以单独开关 / 替换拦截策略
"""
import json
import re
import uuid

# Windows 绝对路径正则（盘符开头，遇到空白/中文标点/引号/中文汉字/>即止）
# 关键排除项：
# - \u4e00-\u9fff 中文汉字：防止把"D:\xxx改造成yyy"里的中文吃进路径
# - >  箭头右半边：防止把"D:\xxx->做某事"的 -> 吃进路径（- 本身不排除，因为合法路径如 D:\my-project 含 -）
_PATH_RE = re.compile(
    r"[A-Za-z]:\\[^\s，。！？；：,`\"'()\[\]{}\u4e00-\u9fff>]+"
)

# 常见文件扩展名（用于判断路径是文件还是目录）
_FILE_EXT_RE = re.compile(
    r"\.(md|py|js|ts|tsx|jsx|json|txt|vue|html|css|scss|less|yaml|yml|xml|toml|ini|cfg|sh|bat|ps1)$",
    re.IGNORECASE,
)


def _extract_paths(text: str) -> list[str]:
    """从一段文本里提取所有 Windows 绝对路径。"""
    if not isinstance(text, str):
        return []
    return _PATH_RE.findall(text)


def _is_file_path(path: str) -> bool:
    """根据扩展名粗略判断路径指向的是文件还是目录。"""
    return bool(_FILE_EXT_RE.search(path))


def fix_hallucinated_tool_calls(content, context_paths=None, last_tool=None):
    """
    从模型的文本输出里提取"伪工具调用"，转成标准 tool_calls 结构。

    参数:
        content:       模型当前回复的文本
        context_paths: 最近对话里出现过的路径列表（由 graph.py 从 messages 提取），
                       用于"纯意图+无路径"时回退补参数。最新的路径排在前面。
        last_tool:     上一轮调用的工具名（由 graph.py 从 messages 提取），
                       用于"报错时禁止重复失败动作"判断。

    返回 list[dict]，每项形如:
        {"name": str, "args": dict, "id": str}
    没有匹配则返回空列表。
    """
    if not isinstance(content, str):
        return []

    context_paths = context_paths or []
    calls = []

    def _has(name, **kwargs):
        """判断是否已经生成过相同的工具调用，避免重复。"""
        return any(
            c["name"] == name
            and all(c["args"].get(k) == v for k, v in kwargs.items())
            for c in calls
        )

    # ---------- 1. 纯 JSON 块（捕获 run_command / run_dev_server 等短命令）----------
    for block in re.findall(r"```json\n([\s\S]*?)\n```", content):
        try:
            data = json.loads(block)
            calls.append(
                {
                    "name": data["name"],
                    "args": data["arguments"],
                    "id": f"call_{uuid.uuid4().hex[:8]}",
                }
            )
        except Exception:
            pass

    # ---------- 2. Markdown 代码块带 filepath（捕获 write_file，避开 JSON 转义大代码）----------
    for match in re.finditer(
        r'```(?:[\w-]+)\s+filepath="([^"]+)"\n([\s\S]*?)\n```', content
    ):
        file_path = match.group(1)
        code_content = match.group(2)
        if not _has("write_file", file_path=file_path):
            calls.append(
                {
                    "name": "write_file",
                    "args": {"file_path": file_path, "content": code_content},
                    "id": f"call_{uuid.uuid4().hex[:8]}",
                }
            )

    # ---------- 3. 口语化"动词+路径"（中文自然语言强转）----------
    # read_file: "读取/看看/查看/读一下 文件 X"
    for match in re.finditer(
        r"(?:读取|看看|查看|读一下|我(?:要|来|需要)(?:读取|读|看|查看))(?:一下)?(?:文件|README)?\s*[`\"']?([A-Za-z]:\\[^`\"'\s，。！？；：,\n]+)[`\"']?",
        content,
    ):
        path = match.group(1)
        if not _has("read_file", file_path=path):
            calls.append(
                {
                    "name": "read_file",
                    "args": {"file_path": path},
                    "id": f"call_{uuid.uuid4().hex[:8]}",
                }
            )

    # list_directory: "列(出)?(一下)?(目录|文件夹|结构) X" 或 "看看 X 目录"
    for match in re.finditer(
        r"(?:列(?:出)?(?:一下)?|看看|查看|浏览|检查)(?:目录|文件夹|结构|有什么)?\s*[`\"']?([A-Za-z]:\\[^`\"'\s，。！？；：,\n]+)[`\"']?",
        content,
    ):
        path = match.group(1)
        if not _has("list_directory", path=path):
            calls.append(
                {
                    "name": "list_directory",
                    "args": {"path": path},
                    "id": f"call_{uuid.uuid4().hex[:8]}",
                }
            )

    # run_command: "运行/执行/跑(一下)? 命令 'X'"
    for match in re.finditer(
        r"(?:运行|执行|跑(?:一下)?)(?:命令|一下|)?\s*[`\"']([^`\"'\n]+)[`\"']",
        content,
    ):
        cmd = match.group(1).strip()
        if cmd and not _has("run_command", command=cmd):
            calls.append(
                {
                    "name": "run_command",
                    "args": {"command": cmd},
                    "id": f"call_{uuid.uuid4().hex[:8]}",
                }
            )

    # ---------- 4. 纯意图+上下文路径回退 ----------
    # 当前面 1/2/3 都没匹配到路径，但模型说了"列出目录内容"、"读取文件"等纯意图，
    # 且最近对话里出现过路径时，用最新的路径补参数。
    if not calls and context_paths:
        latest_path = context_paths[0]
        latest_is_dir = not _is_file_path(latest_path)

        # list_directory 意图：列出/查看 + 目录/文件夹/结构/内容/有什么/项目
        if re.search(r"(?:列出|列一下|查看|看看|浏览|检查|了解).*(?:目录|文件夹|结构|内容|有什么|项目)", content):
            # 目录路径直接用；文件路径则取其所在目录
            dir_path = latest_path if latest_is_dir else latest_path.rsplit("\\", 1)[0]
            if not _has("list_directory", path=dir_path):
                calls.append(
                    {
                        "name": "list_directory",
                        "args": {"path": dir_path},
                        "id": f"call_{uuid.uuid4().hex[:8]}",
                    }
                )
        # read_file 意图：读取/查看 + 文件/内容/README
        elif re.search(r"(?:读取|读一下|查看|看看|阅读).*(?:文件|内容|README)", content):
            if latest_is_dir:
                # 路径是目录但意图是读：改用 list_directory 让模型先看结构再挑文件
                # （read_file 工具本身也能降级返回目录内容，但 list_directory 语义更清晰）
                if not _has("list_directory", path=latest_path):
                    calls.append(
                        {
                            "name": "list_directory",
                            "args": {"path": latest_path},
                            "id": f"call_{uuid.uuid4().hex[:8]}",
                        }
                    )
            else:
                # 文件路径直接读
                if not _has("read_file", file_path=latest_path):
                    calls.append(
                        {
                            "name": "read_file",
                            "args": {"file_path": latest_path},
                            "id": f"call_{uuid.uuid4().hex[:8]}",
                        }
                    )

    # ---------- 5. 报错兜底 ----------
    # 当用户消息里出现 "Module not found: Can't resolve 'xxx'" 等缺依赖报错，
    # 模型却没生成 npm install 调用时，自动补一个。
    # 这是 7B 模型的高频失误：看到报错只会重复启动服务器，不会装包。
    if not calls:
        # Module not found: Can't resolve 'react-dnd'
        m = re.search(r"Can't resolve '([^']+)'", content)
        if m:
            pkg = m.group(1)
            cmd = f"npm install {pkg}"
            if not _has("run_command", command=cmd):
                calls.append(
                    {
                        "name": "run_command",
                        "args": {"command": cmd},
                        "id": f"call_{uuid.uuid4().hex[:8]}",
                    }
                )
        # 找不到模块（中文报错）"找不到模块 'xxx'" / "无法解析模块 'xxx'"
        elif re.search(r"(?:找不到|无法解析|未能解析).*(?:模块|依赖)", content):
            m2 = re.search(r"['\"]([^'\"]+)['\"]", content)
            if m2:
                pkg = m2.group(1)
                cmd = f"npm install {pkg}"
                if not _has("run_command", command=cmd):
                    calls.append(
                        {
                            "name": "run_command",
                            "args": {"command": cmd},
                            "id": f"call_{uuid.uuid4().hex[:8]}",
                        }
                    )

    # ---------- 6. 重复失败动作拦截 ----------
    # 如果上一轮调用了 run_dev_server，且当前用户消息在报错，
    # 强制不要让模型再次走 run_dev_server（上面 1-5 如果生成了 run_dev_server 就清掉）。
    # 防止"启动失败 → 报错 → 又启动"的死循环。
    if last_tool == "run_dev_server" and re.search(
        r"(?:Error|报错|失败|Can't resolve|Module not found|Cannot find)", content
    ):
        calls = [c for c in calls if c["name"] != "run_dev_server"]

    return calls


def extract_paths_from_messages(messages) -> list[str]:
    """
    从 LangGraph 的 messages 列表里提取最近出现过的 Windows 路径。

    用于第 4 类回退：模型说"列出目录"但没带路径时，从这里取最近的路径补上。
    顺序：最新的消息在前（倒序扫描，越早出现的路径优先级越高）。
    """
    paths = []
    # messages 可能是 BaseMessage 列表，也可能混合 (role, content) 元组
    for msg in reversed(messages):
        # 只从 user 消息提取路径，避免 AI 回复或工具结果干扰
        if _role(msg) != "user":
            continue
        if hasattr(msg, "content"):
            text = msg.content
        elif isinstance(msg, tuple) and len(msg) == 2:
            text = msg[1]
        else:
            continue
        for p in _extract_paths(text if isinstance(text, str) else str(text)):
            if p not in paths:
                paths.append(p)
    return paths


def _role(msg) -> str:
    """
    兼容 LangChain 消息对象和 (role, content) 元组。

    LangChain HumanMessage.type == "human"，AIMessage.type == "ai"；
    但本地历史可能存成 ("user", ...) / ("assistant", ...) 元组，所以统一归一化。
    """
    raw = getattr(msg, "type", "") or (msg[0] if isinstance(msg, tuple) else "")
    # 归一化
    if raw in ("human",):
        return "user"
    if raw in ("ai",):
        return "assistant"
    return raw


# 报错关键词（用于判断用户消息是否在报错）
_ERROR_KEYWORDS_RE = re.compile(
    r"(?:Error|error|ERROR|报错|失败|Can't resolve|Cannot find module|"
    r"Module not found|SyntaxError|TypeError|未定义|无法找到|找不到)"
)


def has_error_in_last_user_message(messages) -> bool:
    """
    判断最后一条 user 消息是否包含报错关键词。

    用于"重复失败动作拦截"：用户在报错时，禁止模型再次调用上次失败的工具。
    """
    for msg in reversed(messages):
        if _role(msg) == "user":
            content = getattr(msg, "content", None)
            if content is None and isinstance(msg, tuple):
                content = msg[1]
            text = content if isinstance(content, str) else str(content)
            return bool(_ERROR_KEYWORDS_RE.search(text))
    return False


def extract_last_tool_name(messages) -> str | None:
    """
    从 messages 里找出最近一次工具调用的名字。

    用于"重复失败动作拦截"：如果上次调了 run_dev_server 且用户在报错，
    就禁止模型再次调 run_dev_server。

    扫描顺序：倒序找第一个带 tool_calls 的 AIMessage。
    """
    for msg in reversed(messages):
        # AIMessage 对象有 tool_calls 属性
        tool_calls = getattr(msg, "tool_calls", None)
        if tool_calls:
            # tool_calls 是 list[ToolCall]，每个 ToolCall 有 name 字段
            return tool_calls[0].get("name") if isinstance(tool_calls[0], dict) else tool_calls[0].name
    return None


# ---------- 改造任务探索拦截 ----------

# 触发"改造任务"的关键词：用户消息含这些词 + 路径时，强制探索项目结构
_TASK_KEYWORDS_RE = re.compile(
    r"(?:改造|改一下|实现|做一个|做个|做一|开发|构建|搭建|写一个|写成|转成|变成|"
    r"加个|加一个|添加|修改成|重构|升级)"
)


def _is_task_request(user_text: str) -> bool:
    """判断用户消息是否是改造/开发任务。"""
    return bool(_TASK_KEYWORDS_RE.search(user_text))


def _get_latest_dir_path(context_paths: list[str]) -> str | None:
    """从上下文路径里取最近的目录路径（无扩展名的）。"""
    for p in context_paths:
        if not _is_file_path(p):
            return p
    # 全是文件路径就取第一个的所在目录
    if context_paths:
        return context_paths[0].rsplit("\\", 1)[0]
    return None


def explore_for_task(user_text: str, context_paths: list[str], existing_calls: list[dict]) -> list[dict]:
    """
    改造任务探索补全。

    当用户提出改造/开发任务并提到项目路径时，如果模型没有主动读取
    package.json 和 src 目录，拦截器替它补上这些探索动作。

    逻辑：
    1. 判断用户消息是否是改造任务 + 有项目路径
    2. 检查 existing_calls 里是否已经包含对这些关键文件的读取
    3. 缺哪个补哪个：package.json、src 目录列表

    返回需要补充的 tool_calls 列表（可能为空）。
    """
    if not _is_task_request(user_text):
        return []

    project_dir = _get_latest_dir_path(context_paths)
    if not project_dir:
        return []

    # 需要探索的关键文件/目录
    pkg_json = f"{project_dir}\\package.json"
    src_dir = f"{project_dir}\\src"

    # 已有的工具调用里，检查是否已经覆盖了这些探索点
    existing_targets = set()
    for call in existing_calls:
        name = call.get("name")
        args = call.get("args", {})
        if name == "read_file" and args.get("file_path"):
            existing_targets.add(("read_file", args["file_path"].lower()))
        elif name == "list_directory" and args.get("path"):
            existing_targets.add(("list_directory", args["path"].lower()))

    # 同时检查历史 messages 里已经读过的（避免重复读）
    # 这里简化处理：existing_calls 已经反映了模型本轮想做的事，
    # 历史读取由模型自己记住（如果记不住，下一轮会再触发）

    to_add = []
    # 补 package.json 读取
    if ("read_file", pkg_json.lower()) not in existing_targets:
        to_add.append(
            {
                "name": "read_file",
                "args": {"file_path": pkg_json},
                "id": f"call_{uuid.uuid4().hex[:8]}",
            }
        )
    # 补 src 目录列表
    if ("list_directory", src_dir.lower()) not in existing_targets:
        to_add.append(
            {
                "name": "list_directory",
                "args": {"path": src_dir},
                "id": f"call_{uuid.uuid4().hex[:8]}",
            }
        )

    return to_add


def dedupe_tool_calls(tool_calls: list[dict]) -> list[dict]:
    """
    去掉完全相同的重复工具调用。

    7B 模型经常在同一轮里生成两个一模一样的 list_directory，
    这里按 (name, args) 去重，保留第一个。
    """
    seen = set()
    result = []
    for call in tool_calls:
        name = call.get("name")
        args = call.get("args", {})
        # 把 args 转成可哈希的元组
        key = (name, tuple(sorted(args.items())) if isinstance(args, dict) else str(args))
        if key not in seen:
            seen.add(key)
            result.append(call)
    return result


# ---------- 路径合法性校验 ----------

# Windows 绝对路径格式：盘符:\...  （如 D:\project\...）
_WIN_PATH_RE = re.compile(r"^[A-Za-z]:\\")

# 工具参数里哪些 key 是路径
_PATH_ARG_KEYS = {"path", "file_path", "cwd"}


def validate_and_fix_paths(tool_calls: list[dict], context_paths: list[str]) -> list[dict]:
    """
    校验 tool_calls 里的路径参数，修正非法路径。

    7B 模型经常幻觉出 Linux 路径（如 /home/user/projects/xxx）或相对路径，
    这里检测到非 Windows 绝对路径时，用上下文里最近的 Windows 路径替换。

    需要路径参数的工具：list_directory(path) / read_file(file_path) / write_file(file_path) / run_dev_server(cwd)
    """
    if not context_paths:
        return tool_calls  # 没有上下文路径可替换，直接返回

    latest_win_path = context_paths[0]
    fixed = []
    for call in tool_calls:
        name = call.get("name", "")
        args = call.get("args", {})
        if not isinstance(args, dict):
            fixed.append(call)
            continue

        new_args = dict(args)
        for key in _PATH_ARG_KEYS:
            if key in new_args:
                val = new_args[key]
                if isinstance(val, str) and not _WIN_PATH_RE.match(val):
                    # 非 Windows 绝对路径 → 用上下文路径替换
                    new_args[key] = latest_win_path

        fixed.append({**call, "args": new_args})
    return fixed


# npm 命令正则
_NPM_COMMANDS_RE = re.compile(r"\bnpm\s+(install|i|start|run|test|ci)\b", re.IGNORECASE)


def _guess_project_root(context_paths: list[str]) -> str | None:
    """
    从上下文路径中猜测项目根目录。

    策略：去掉常见的子目录后缀（src/app/lib/dist/build），
    然后取最短的路径，通常最短的就是项目根目录。
    """
    if not context_paths:
        return None

    normalized = []
    for p in context_paths:
        parts = p.split("\\")
        while parts and parts[-1].lower() in {"src", "source", "app", "lib", "dist", "build"}:
            parts.pop()
        normalized.append("\\".join(parts) if parts else p)

    unique = []
    for p in normalized:
        if p not in unique:
            unique.append(p)
    return min(unique, key=len)


def ensure_cwd_for_npm(tool_calls: list[dict], context_paths: list[str]) -> list[dict]:
    """
    如果 run_command 执行 npm 命令但没有 cwd，自动补上项目根目录。

    防止 npm install 装到 Agent 自身目录，而不是用户的项目目录。
    """
    if not context_paths:
        return tool_calls

    root = _guess_project_root(context_paths)
    if not root:
        return tool_calls

    fixed = []
    for call in tool_calls:
        name = call.get("name", "")
        args = call.get("args", {})
        if name == "run_command" and isinstance(args, dict) and "cwd" not in args:
            command = args.get("command", "")
            if isinstance(command, str) and _NPM_COMMANDS_RE.search(command):
                new_args = dict(args)
                new_args["cwd"] = root
                fixed.append({**call, "args": new_args})
                print(f"  [调试] 自动补全 run_command cwd: {root}")
                continue
        fixed.append(call)
    return fixed


def detect_loop(messages, current_response) -> bool:
    """
    检测模型是否陷入"只回系统提示/不调用工具"的循环。

    判断标准：当前回复 + 最近 2 条 assistant 消息都是系统提示文本，
    说明拦截器在连续自嗨，模型本身没有产出。

    用于 graph.py 的 chatbot 节点：检测到循环时强制结束图，避免无限刷屏。
    """
    cur = getattr(current_response, "content", "") or ""
    if not (isinstance(cur, str) and cur.startswith("[系统提示：")):
        return False

    hint_count = 1  # 当前这条算 1 条
    for msg in reversed(messages):
        if _role(msg) != "assistant":
            continue
        content = getattr(msg, "content", "") or ""
        if isinstance(content, str) and content.startswith("[系统提示："):
            hint_count += 1
        else:
            break
    return hint_count >= 3


# 工具权限分级：根据用户意图，过滤掉越界的工具调用
_READ_KEYWORDS_RE = re.compile(
    r"(?:读|看|了解|介绍|分析|告诉|是什么|干什么|什么|目录|结构|内容)",
    re.IGNORECASE,
)
_WRITE_KEYWORDS_RE = re.compile(
    r"(?:改|改造|写|创建|编辑|保存|覆盖|生成|做|制作|实现|开发|构建)",
    re.IGNORECASE,
)
_RUN_KEYWORDS_RE = re.compile(
    r"(?:启动|运行|执行|跑|开启|开始)",
    re.IGNORECASE,
)

_WRITE_TOOLS = {"write_file"}
_RUN_TOOLS = {"run_command", "run_dev_server"}


def is_dependency_error(text: str) -> bool:
    """
    判断用户消息是否为依赖类报错（Module not found / Can't resolve 等）。
    """
    if not text:
        return False
    patterns = [
        r"module not found",
        r"can't resolve",
        r"cannot find module",
        r"找不到模块",
        r"无法解析",
    ]
    lowered = text.lower()
    return any(re.search(p, lowered) for p in patterns)


def filter_tools_by_permission(user_text: str, tool_calls: list, messages=None) -> list:
    """
    根据用户意图过滤模型生成的 tool_calls。

    默认只读：只允许 read/list 工具。
    只有用户明确说"改/写/创建"时才放行 write_file；
    只有用户明确说"启动/运行"时才放行 run_command/run_dev_server。

    会同时扫描当前句子和历史 user 消息，避免用户先说"启动项目"、后只说路径时
    把运行工具误拦截。

    这是防止模型"想太多"擅自改代码或启动服务。
    """
    if not tool_calls:
        return tool_calls

    # 收集所有 user 消息的文本（当前 + 历史）
    texts = [user_text or ""]
    if messages:
        for msg in messages:
            if _role(msg) == "user":
                content = getattr(msg, "content", None)
                if content is None and isinstance(msg, tuple) and len(msg) == 2:
                    content = msg[1]
                if isinstance(content, str):
                    texts.append(content)

    combined_text = "\n".join(texts)
    has_write_intent = bool(_WRITE_KEYWORDS_RE.search(combined_text))
    has_run_intent = bool(_RUN_KEYWORDS_RE.search(combined_text))

    filtered = []
    for call in tool_calls:
        name = call.get("name", "")
        if name in _WRITE_TOOLS and not has_write_intent:
            print(f"  [调试] 权限过滤：拦截 {name}（用户未要求写入）")
            continue
        if name in _RUN_TOOLS and not has_run_intent:
            print(f"  [调试] 权限过滤：拦截 {name}（用户未要求运行）")
            continue
        filtered.append(call)

    # 兜底：如果过滤后一个都不剩，但原调用里有读工具，保留读工具
    if not filtered:
        for call in tool_calls:
            if call.get("name", "") not in _WRITE_TOOLS | _RUN_TOOLS:
                filtered.append(call)

    return filtered
