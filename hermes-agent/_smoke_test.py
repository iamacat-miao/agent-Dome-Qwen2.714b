"""
非交互式冒烟测试：不启动完整 CLI，只验证核心拦截逻辑是否生效。
1. dedupe_tool_calls 去重
2. explore_for_task 改造任务补 package.json/src
3. fix_hallucinated_tool_calls 报错兜底

直接输出结果，不依赖 Ollama / LangGraph。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from agent.interceptor import (
    dedupe_tool_calls,
    explore_for_task,
    fix_hallucinated_tool_calls,
    validate_and_fix_paths,
    ensure_cwd_for_npm,
    has_error_in_last_user_message,
    extract_paths_from_messages,
    detect_loop,
    filter_tools_by_permission,
    is_dependency_error,
    _extract_paths,
)

# -------- 1. dedupe_tool_calls --------
print("=" * 50)
print("[测试 1] 去重：两个相同 list_directory 应只保留一个")
dupe = [
    {"name": "list_directory", "args": {"path": "D:\\a\\b"}},
    {"name": "list_directory", "args": {"path": "D:\\a\\b"}},
    {"name": "read_file", "args": {"file_path": "D:\\a\\b\\c.txt"}},
]
result = dedupe_tool_calls(dupe)
print(f"  输入 {len(dupe)} 个，输出 {len(result)} 个")
assert len(result) == 2, f"去重失败: {result}"
names = [r["name"] for r in result]
assert names.count("list_directory") == 1
print("  ✅ 通过")

# -------- 2. explore_for_task --------
print("=" * 50)
print("[测试 2] 改造任务补全：模型没调工具时，补 package.json + src")
user_text = "我希望你把D:\\project\\react\\home改造成一个页面，有画布和导出"
context_paths = ["D:\\project\\react\\home"]
extra = explore_for_task(user_text, context_paths, [])
print(f"  生成了 {len(extra)} 个补充调用")
assert len(extra) == 2, f"应该生成 2 个，实际 {len(extra)}: {extra}"
targets = {(c["name"], list(c["args"].values())[0]) for c in extra}
expected = {
    ("read_file", "D:\\project\\react\\home\\package.json"),
    ("list_directory", "D:\\project\\react\\home\\src"),
}
assert targets == expected, f"期望 {expected}，实际 {targets}"
print("  ✅ 通过（package.json + src）")

print("=" * 50)
print("[测试 3] 改造任务去重：模型自己调了 package.json，只补 src")
existing = [
    {"name": "read_file", "args": {"file_path": "D:\\project\\react\\home\\package.json"}}
]
extra2 = explore_for_task(user_text, context_paths, existing)
print(f"  模型已调 read_file(pkg)，补充了 {len(extra2)} 个")
assert len(extra2) == 1, f"应只补 1 个 src: {extra2}"
assert extra2[0]["name"] == "list_directory"
assert "src" in extra2[0]["args"]["path"]
print("  ✅ 通过（只补 src）")

# -------- 3. 报错兜底 --------
print("=" * 50)
print("[测试 4] 报错兜底：Can't resolve 'react-dnd' → npm install react-dnd")
error_text = "有报错Module not found: Error: Can't resolve 'react-dnd' in 'D:\\...' "
fixed = fix_hallucinated_tool_calls(error_text, [])
assert len(fixed) == 1, f"应生成 1 个: {fixed}"
assert fixed[0]["name"] == "run_command"
assert "react-dnd" in fixed[0]["args"]["command"]
print(f"  生成命令: {fixed[0]['args']['command']}")
print("  ✅ 通过")

# -------- 5. 路径提取（针对用户报的 bug）--------
print("=" * 50)
print("[测试 5] 路径提取：中文+箭头不应进入路径")
text = "我希望你把D:\\project\\react\\home改造成这样->页面功能：有画布和导出"
paths = _extract_paths(text)
print(f"  提取到: {paths}")
assert paths == ["D:\\project\\react\\home"], f"应只提取干净路径，实际: {paths}"
print("  ✅ 通过（中文和 -> 没被吃进路径）")

print("=" * 50)
print("[测试 6] 路径提取：合法连字符路径不受影响")
text2 = "看看 D:\\my-project\\src 目录"
paths2 = _extract_paths(text2)
print(f"  提取到: {paths2}")
assert paths2 == ["D:\\my-project\\src"], f"连字符路径应保留，实际: {paths2}"
print("  ✅ 通过（连字符路径正常）")

print("=" * 50)
print("🎉 全部 6 个测试通过！")

# -------- 7. 路径合法性校验 --------
print("=" * 50)
print("[测试 7] 路径校验：Linux 路径 → 用上下文 Windows 路径替换")
bad_calls = [
    {"name": "list_directory", "args": {"path": "/home/user/projects/my-project"}, "id": "call_1"},
    {"name": "read_file", "args": {"file_path": "src/App.js"}, "id": "call_2"},
    {"name": "run_command", "args": {"command": "npm install"}, "id": "call_3"},
]
ctx = ["D:\\project\\react\\home"]
fixed_calls = validate_and_fix_paths(bad_calls, ctx)
# 前两个路径应被替换为 Windows 路径，第三个（run_command）不含路径参数不受影响
assert fixed_calls[0]["args"]["path"] == "D:\\project\\react\\home", f"Linux路径未修正: {fixed_calls[0]}"
assert fixed_calls[1]["args"]["file_path"] == "D:\\project\\react\\home", f"相对路径未修正: {fixed_calls[1]}"
assert fixed_calls[2]["args"]["command"] == "npm install", f"非路径参数被误改: {fixed_calls[2]}"
print(f"  Linux路径 → {fixed_calls[0]['args']['path']}")
print(f"  相对路径 → {fixed_calls[1]['args']['file_path']}")
print(f"  命令参数不变 → {fixed_calls[2]['args']['command']}")
print("  ✅ 通过")

print("=" * 50)
print("🎉 全部 7 个测试通过！")

# -------- 8. role 兼容性：LangChain HumanMessage 能识别为 user --------
print("=" * 50)
print("[测试 8] role 兼容：LangChain HumanMessage 被识别为 user")


class FakeHumanMessage:
    type = "human"
    content = "Module not found: Can't resolve 'react-dnd' in 'D:\\project\\react\\home\\src'"


class FakeAIMessage:
    type = "ai"
    content = "好的"


msgs = [FakeAIMessage(), FakeHumanMessage()]
assert has_error_in_last_user_message(msgs) is True, "HumanMessage 应被识别为 user 并报错"
paths = extract_paths_from_messages(msgs)
assert paths == ["D:\\project\\react\\home\\src"], f"应从 HumanMessage 提取路径: {paths}"
print("  ✅ 通过（human 识别为 user + 路径提取）")

# -------- 9. role 兼容性：tuple 形式也能识别 --------
print("=" * 50)
print("[测试 9] role 兼容：tuple 形式也能识别")
tuple_msgs = [("assistant", "好的"), ("user", "报错 Error in D:\\project")]
assert has_error_in_last_user_message(tuple_msgs) is True
paths2 = extract_paths_from_messages(tuple_msgs)
assert paths2 == ["D:\\project"], f"tuple 路径提取失败: {paths2}"
print("  ✅ 通过（tuple 识别 + 路径提取）")

print("=" * 50)
print("🎉 全部 9 个测试通过！")

# -------- 10. 死循环检测 --------
print("=" * 50)
print("[测试 10] 死循环检测：连续 3 条系统提示应触发")


class FakeSystemHint:
    type = "ai"
    content = "[系统提示：xxx]"


class FakeUserMsg:
    type = "human"
    content = "继续"


class FakeNormalAI:
    type = "ai"
    content = "好的"


# 场景 A：连续 2 条历史系统提示 + 当前也是系统提示 → 触发
history_a = [FakeUserMsg(), FakeSystemHint(), FakeSystemHint()]
current_a = FakeSystemHint()
assert detect_loop(history_a, current_a) is True, "应检测到循环"
print("  ✅ 场景 A：连续 3 条系统提示 → 触发循环检测")

# 场景 B：当前是系统提示，但历史只有 1 条系统提示 → 不触发
history_b = [FakeUserMsg(), FakeSystemHint(), FakeNormalAI()]
current_b = FakeSystemHint()
assert detect_loop(history_b, current_b) is False, "不足 3 条不应触发"
print("  ✅ 场景 B：不足 3 条系统提示 → 不触发")

# 场景 C：当前是普通回复 → 不触发
history_c = [FakeUserMsg(), FakeSystemHint(), FakeSystemHint()]
current_c = FakeNormalAI()
assert detect_loop(history_c, current_c) is False, "普通回复不应触发"
print("  ✅ 场景 C：当前是普通回复 → 不触发")

print("=" * 50)
print("🎉 全部 10 个测试通过！")

# -------- 11. 工具权限分级过滤 --------
print("=" * 50)
print("[测试 11] 权限过滤：只读询问应拦截 write/run 工具")

read_call = {"name": "read_file", "args": {"file_path": "D:\\a.txt"}}
write_call = {"name": "write_file", "args": {"file_path": "D:\\a.txt", "content": "x"}}
run_call = {"name": "run_dev_server", "args": {"cwd": "D:\\proj"}}

# 只读询问 → 拦截 write/run，保留 read
filtered = filter_tools_by_permission("这个项目是干什么的", [read_call, write_call, run_call])
assert len(filtered) == 1 and filtered[0]["name"] == "read_file", f"只读模式应只保留 read_file: {filtered}"
print("  ✅ 场景 A：只读询问 → 只保留 read_file")

# 改造询问 → 放行 write，但 run 仍被拦截
filtered2 = filter_tools_by_permission("帮我改造这个项目", [read_call, write_call, run_call])
names2 = [c["name"] for c in filtered2]
assert "write_file" in names2 and "run_dev_server" not in names2, f"改造模式应放行 write 但拦截 run: {filtered2}"
print("  ✅ 场景 B：改造询问 → 放行 write_file，拦截 run_dev_server")

# 启动询问 → 放行 run
filtered3 = filter_tools_by_permission("帮我启动服务器", [read_call, write_call, run_call])
names3 = [c["name"] for c in filtered3]
assert "run_dev_server" in names3, f"启动模式应放行 run_dev_server: {filtered3}"
print("  ✅ 场景 C：启动询问 → 放行 run_dev_server")

# 历史意图：当前只给路径，但之前说过"启动"
history = [("user", "帮我启动这个项目"), ("user", "D:\\project\\react\\home")]
filtered4 = filter_tools_by_permission("D:\\project\\react\\home", [run_call], history)
assert len(filtered4) == 1, f"应基于历史意图放行 run_dev_server: {filtered4}"
print("  ✅ 场景 D：当前只给路径，但历史有启动意图 → 放行 run")

print("=" * 50)
print("🎉 全部 11 个测试通过！")

# -------- 12. 依赖报错识别 --------
print("=" * 50)
print("[测试 12] 依赖报错识别：Module not found / Can't resolve 等")
assert is_dependency_error("Module not found: Can't resolve 'react-dnd'") is True
assert is_dependency_error("Cannot find module 'lodash'") is True
assert is_dependency_error("找不到模块 'axios'") is True
assert is_dependency_error("服务器端口被占用") is False
assert is_dependency_error("SyntaxError: Unexpected token") is False
print("  ✅ 通过")

print("=" * 50)
print("🎉 全部 12 个测试通过！")

# -------- 13. npm 命令自动补全 cwd --------
print("=" * 50)
print("[测试 13] npm cwd 补全：run_command 执行 npm install 应自动补 cwd")

calls = [{"name": "run_command", "args": {"command": "npm install react-dnd"}}]
fixed = ensure_cwd_for_npm(calls, ["D:\\project\\react\\home\\src"])
assert fixed[0]["args"].get("cwd") == "D:\\project\\react\\home", f"cwd 补全失败: {fixed}"
print("  ✅ 场景 A：npm install 补全到项目根目录")

# 已经有 cwd 的不覆盖
calls2 = [{"name": "run_command", "args": {"command": "npm install", "cwd": "D:\\other"}}]
fixed2 = ensure_cwd_for_npm(calls2, ["D:\\project\\react\\home"])
assert fixed2[0]["args"].get("cwd") == "D:\\other", f"不应覆盖已有 cwd: {fixed2}"
print("  ✅ 场景 B：已有 cwd 不被覆盖")

# 非 npm 命令不补
calls3 = [{"name": "run_command", "args": {"command": "python main.py"}}]
fixed3 = ensure_cwd_for_npm(calls3, ["D:\\project\\react\\home"])
assert "cwd" not in fixed3[0]["args"], f"非 npm 不应补 cwd: {fixed3}"
print("  ✅ 场景 C：非 npm 命令不补 cwd")

print("=" * 50)
print("🎉 全部 13 个测试通过！")
