"""
思考循环（LangGraph 编排）。

职责：把"模型思考 -> 工具执行 -> 回到模型"的循环用 LangGraph 串起来。

节点：
- chatbot: 拼系统人格 prompt + 历史，调 LLM，过拦截器兜底
- tools:   执行 LLM 调用的工具（ToolNode 预置）

边：
- START -> chatbot
- chatbot -> (有工具调用? tools : END)   由 tools_condition 自动判断
- tools -> chatbot                        工具结果回灌给模型继续思考
"""
from langchain_core.messages import SystemMessage, AIMessage
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode, tools_condition

from agent.state import State
from agent.interceptor import (
    fix_hallucinated_tool_calls,
    extract_paths_from_messages,
    extract_last_tool_name,
    has_error_in_last_user_message,
    dedupe_tool_calls,
    explore_for_task,
    validate_and_fix_paths,
    ensure_cwd_for_npm,
    detect_loop,
    filter_tools_by_permission,
    is_dependency_error,
    _role,
)
from config import get_soul_prompt
from providers import get_llm
from tools import get_tools


# 工具使用强制约束（和 SOUL.md 叠加，双保险）
# 7B 小模型容易"说工具"而不是"调用工具"，这里用强指令+反例堵死这条路
_TOOL_ENFORCER = """

【系统硬约束 - 工具使用】
你已经绑定了以下工具，需要时必须直接调用，绝对不能用自然语言描述：
- list_directory(path)  列目录
- read_file(file_path)  读文件内容
- write_file(file_path, content)  写文件
- run_command(command)  执行终端命令
- run_dev_server(cwd)   启动前端开发服务器

错误示范(严禁出现)：
  "我来读取一下文件 XXX"
  "让我看看目录里有什么"
  "请使用 list_directory 工具"
  "需要先调用 read_file 读取"

正确做法：
  直接生成 tool_calls 调用，不要在回复文本里提到工具名。

如果你回复的文本里出现"读取/查看/执行/写入/列出"等字样但没调用工具，就是错误行为。
"""


def build_graph():
    """
    构建并编译 LangGraph，返回可调用的 app。

    每次调用都会重新读 config + 装配工具 + 造模型，
    所以改完 config.yaml 重启 CLI 即可生效。
    """
    tools = get_tools()
    llm = get_llm()
    llm_with_tools = llm.bind_tools(tools)

    # 系统人格 prompt 只读一次，闭包捕获，避免每轮重复读盘
    # SOUL.md（人格）+ _TOOL_ENFORCER（硬约束）双保险叠加
    system_prompt = SystemMessage(content=get_soul_prompt() + _TOOL_ENFORCER)

    def chatbot(state: State):
        """思考节点：拼上下文 -> 调模型 -> 拦截器兜底。"""
        messages = [system_prompt] + state["messages"]
        response = llm_with_tools.invoke(messages)

        # 提取上下文信息，供拦截器判断
        context_paths = extract_paths_from_messages(state["messages"])
        last_tool = extract_last_tool_name(state["messages"])
        is_error_report = has_error_in_last_user_message(state["messages"])
        last_user_text = _last_user_text(state["messages"])

        # 调试输出：帮助定位问题
        print(f"  [调试] context_paths={context_paths}")
        print(f"  [调试] last_tool={last_tool}, is_error={is_error_report}")
        print(f"  [调试] 模型回复 tool_calls={response.tool_calls}")
        print(f"  [调试] 模型回复 content={str(response.content)[:80]}...")

        # 拦截 1：模型若把工具调用打印成文本，强转为正式 tool_calls
        # 但要跳过已经被拦截器改写过的系统提示，否则会出现"系统提示被再次拦截"的自循环
        is_system_hint = (
            response.content
            and isinstance(response.content, str)
            and response.content.startswith("[系统提示：")
        )
        if not response.tool_calls and response.content and not is_system_hint:
            fixed = fix_hallucinated_tool_calls(
                response.content, context_paths, last_tool
            )
            if fixed:
                print(f"  [调试] 拦截1(文本兜底) 触发，生成 {len(fixed)} 个调用")
                # 文本兜底出来的 tool_calls 也可能含幻觉路径（如 Linux 路径），先校验
                if context_paths:
                    fixed = validate_and_fix_paths(fixed, context_paths)
                response = AIMessage(
                    content="[系统提示：已自动拦截纯文本工具调用并转换]",
                    tool_calls=fixed,
                    id=response.id if hasattr(response, "id") else None,
                )

        # 拦截 2：用户报依赖类错误时，禁止模型启动 dev_server
        # 即使这是第一次启动，只要用户在报 Module not found / Can't resolve，
        # 就说明问题没解决，启动服务器只会重复失败。强制改为安装缺失依赖。
        if (
            is_error_report
            and is_dependency_error(last_user_text)
            and response.tool_calls
        ):
            risky = {"run_dev_server"}
            risky_calls = [tc for tc in response.tool_calls if tc["name"] in risky]
            if risky_calls:
                print(f"  [调试] 拦截2(依赖报错禁止启动服务器) 触发")
                kept = [tc for tc in response.tool_calls if tc["name"] not in risky]
                fixed = fix_hallucinated_tool_calls(
                    last_user_text, context_paths, last_tool
                )
                response = AIMessage(
                    content="[系统提示：依赖类报错时禁止启动服务器，已改为安装缺失依赖]",
                    tool_calls=kept + fixed,
                    id=response.id if hasattr(response, "id") else None,
                )

        # 拦截 3：改造任务探索补全
        # 用户提出改造任务时，如果模型没主动读 package.json 和 src 目录，补上
        if response.tool_calls:
            extra = explore_for_task(
                last_user_text, context_paths, response.tool_calls
            )
            if extra:
                print(f"  [调试] 拦截3(改造探索-有calls) 触发，补充 {len(extra)} 个")
                merged = dedupe_tool_calls(response.tool_calls + extra)
                response = AIMessage(
                    content=response.content + "\n[系统提示：已补充读取项目关键文件，动手改代码前先了解现状]",
                    tool_calls=merged,
                    id=response.id if hasattr(response, "id") else None,
                )
            else:
                print(f"  [调试] 拦截3(改造探索-有calls) 未补充（已覆盖或非任务）")
        else:
            # 模型没调工具 → 检查是否是改造任务，是的话补探索调用
            extra = explore_for_task(last_user_text, context_paths, [])
            if extra:
                print(f"  [调试] 拦截3(改造探索-无calls) 触发，补充 {len(extra)} 个")
                response = AIMessage(
                    content="[系统提示：检测到改造任务，自动补充读取项目关键文件]",
                    tool_calls=extra,
                    id=response.id if hasattr(response, "id") else None,
                )
            else:
                print(f"  [调试] 拦截3(改造探索-无calls) 未补充（非任务或无路径）")

        # 拦截 4：去掉完全相同的重复工具调用
        if response.tool_calls and len(response.tool_calls) > 1:
            deduped = dedupe_tool_calls(response.tool_calls)
            if len(deduped) != len(response.tool_calls):
                print(f"  [调试] 拦截4(去重) 触发，{len(response.tool_calls)} -> {len(deduped)}")
                response = AIMessage(
                    content=response.content,
                    tool_calls=deduped,
                    id=response.id if hasattr(response, "id") else None,
                )

        # 拦截 5：权限分级过滤
        # 防止模型"想太多"擅自改代码或启动服务：用户只问"是什么"时，只保留读工具。
        if response.tool_calls:
            user_text = _last_user_text(state["messages"])
            permitted = filter_tools_by_permission(
                user_text, response.tool_calls, state["messages"]
            )
            if len(permitted) != len(response.tool_calls):
                print(f"  [调试] 拦截5(权限过滤) 触发，{len(response.tool_calls)} -> {len(permitted)}")
                response = AIMessage(
                    content=response.content,
                    tool_calls=permitted,
                    id=response.id if hasattr(response, "id") else None,
                )

        # 拦截 6：npm 命令自动补全 cwd
        # 防止 npm install 装到 Agent 自身目录，而不是用户的项目目录。
        if response.tool_calls and context_paths:
            with_cwd = ensure_cwd_for_npm(response.tool_calls, context_paths)
            if with_cwd != response.tool_calls:
                print(f"  [调试] 拦截6(npm cwd 补全) 触发")
                response = AIMessage(
                    content=response.content,
                    tool_calls=with_cwd,
                    id=response.id if hasattr(response, "id") else None,
                )

        # 拦截 7：路径合法性校验
        # 模型可能幻觉出 Linux 路径（/home/user/...），用上下文 Windows 路径替换
        if response.tool_calls and context_paths:
            validated = validate_and_fix_paths(response.tool_calls, context_paths)
            if validated != response.tool_calls:
                print(f"  [调试] 拦截7(路径校验) 触发，修正了非法路径")
                response = AIMessage(
                    content=response.content,
                    tool_calls=validated,
                    id=response.id if hasattr(response, "id") else None,
                )

        # 拦截 8：死循环检测
        # 如果模型连续 N 轮都不自己生成 tool_calls，全靠拦截器兜底，
        # 再继续只会刷屏。强制退出并提示用户换模型或人工干预。
        if detect_loop(state["messages"], response):
            print(f"  [调试] 拦截8(死循环检测) 触发，强制退出")
            response = AIMessage(
                content=(
                    "[系统提示：检测到模型陷入循环，无法继续自动执行。\n"
                    "原因：当前模型对 tool_calls 的遵从度太低，"
                    "连续多轮都只回复文本而不调用工具，拦截器已无法推进。\n"
                    "建议：1) 换用更强的模型，如 deepseek/deepseek-chat 或本地 14B；"
                    "2) 或让我（上层 Agent）直接帮你完成这个改造任务。]"
                )
            )

        return {"messages": [response]}

    def _last_user_text(messages) -> str:
        """取最后一条 user 消息的文本，用于报错兜底提取包名。"""
        for msg in reversed(messages):
            if _role(msg) == "user":
                content = getattr(msg, "content", None)
                if content is None and isinstance(msg, tuple):
                    content = msg[1]
                return content if isinstance(content, str) else str(content)
        return ""

    tool_node = ToolNode(tools=tools)

    # 组装图
    builder = StateGraph(State)
    builder.add_node("chatbot", chatbot)
    builder.add_node("tools", tool_node)
    builder.add_edge(START, "chatbot")
    builder.add_conditional_edges("chatbot", tools_condition)
    builder.add_edge("tools", "chatbot")

    return builder.compile()
