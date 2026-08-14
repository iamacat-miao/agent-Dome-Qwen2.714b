import os
import subprocess
import json
import re
import uuid
from typing import Annotated
from typing_extensions import TypedDict

# LangChain 组件
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langchain_core.messages import BaseMessage
from langchain_core.messages import SystemMessage, AIMessage

# LangGraph 组件
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

# ==========================================
# 第一部分：LangChain 提供“底层能力”（工具与模型）
# ==========================================

@tool
def list_directory(path: str) -> str:
    """列出指定目录下的文件。"""
    try:
        return f"目录 {path} 内容: {', '.join(os.listdir(path))}"
    except Exception as e:
        return f"读取失败: {str(e)}"

@tool
def read_file(file_path: str) -> str:
    """读取指定文件的内容。"""
    try:
        if not os.path.isfile(file_path):
            return f"错误: {file_path} 不是一个文件或不存在。"
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
            return f"文件 {file_path} 的内容为:\n{content}"
    except Exception as e:
        return f"读取文件失败: {str(e)}"

@tool
def write_file(file_path: str, content: str) -> str:
    """
    【强制要求】向指定文件中写入代码或文本内容。
    当你需要向用户提供代码、修改现有代码或新建项目文件时，必须调用此工具。
    绝对不要在对话中直接输出 Markdown 代码块，而是把完整代码作为 content 参数传递给此工具。
    """
    try:
        # 确保父目录存在，避免因为目录不存在导致写入失败
        os.makedirs(os.path.dirname(os.path.abspath(file_path)), exist_ok=True)
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(content)
        return f"成功将代码写入 {file_path}"
    except Exception as e:
        return f"写入失败: {str(e)}"

@tool
def run_command(command: str) -> str:
    """在本地终端执行命令行指令（如 npm, npx, dir 等），并返回执行结果。"""
    try:
        result = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True,
            encoding='gbk'
        )
        if result.returncode == 0:
            return f"命令执行成功:\n{result.stdout}"
        else:
            return f"命令执行失败:\n{result.stderr}"
    except Exception as e:
        return f"命令执行发生异常: {str(e)}"
        
@tool
def run_dev_server(cwd: str) -> str:
    """
    专门用于启动前端项目开发服务器（如 npm start, npm run dev）。
    它会弹出一个新的终端窗口运行服务，不会阻塞当前进程。
    参数 cwd: 必须提供项目所在的绝对路径（例如 D:\\project\\react\\home）。
    """
    try:
        command = f'start cmd /k "cd /d {cwd} && npm start"'
        subprocess.Popen(command, shell=True)
        return "开发服务器已在新的终端窗口中启动，请查看弹出的命令行窗口。"
    except Exception as e:
        return f"启动服务器失败: {str(e)}"

tools = [list_directory, read_file, write_file, run_command, run_dev_server]

# 初始化 Qwen 模型，并将工具绑定给它
llm = ChatOllama(model="qwen2.5-coder:7b", temperature=0.1)
llm_with_tools = llm.bind_tools(tools)

# ==========================================
# 第二部分：LangGraph 负责“流程与状态编排”
# ==========================================

class State(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

# --- 新增：JSON 拦截与解析函数 ---
def extract_hallucinated_tool_calls(content):
    if not isinstance(content, str):
        return []
        
    calls = []
    
    # 1. 解析纯 JSON 块 (用于捕获 run_command / run_dev_server 等短命令)
    json_blocks = re.findall(r'```json\n([\s\S]*?)\n```', content)
    for block in json_blocks:
        try:
            tool_data = json.loads(block)
            calls.append({
                "name": tool_data["name"],
                "args": tool_data["arguments"],
                "id": f"call_{uuid.uuid4().hex[:8]}"
            })
        except Exception as e:
            pass # 忽略解析失败的 JSON

    # 2. 解析 Markdown 代码块 (专门用于捕获 write_file，彻底避开 JSON 转义问题)
    # 匹配格式: ```javascript filepath="D:\..." \n code... \n```
    code_blocks = re.finditer(r'```(?:[\w-]+)\s+filepath="([^"]+)"\n([\s\S]*?)\n```', content)
    for match in code_blocks:
        file_path = match.group(1)
        code_content = match.group(2)
        print(f"🔧 [Markdown 拦截] 捕获到文件写入任务: {file_path}")
        calls.append({
            "name": "write_file",
            "args": {"file_path": file_path, "content": code_content},
            "id": f"call_{uuid.uuid4().hex[:8]}"
        })
        
    return calls
# --------------------------------

def chatbot(state: State):
    system_prompt = SystemMessage(content="""
    你是 Qwen，拥有本地机器完全操作权限的资深前端开发 Agent。
    
    【核心法则1】：你在调用任何工具时，必须且只能使用绝对路径！
    【核心法则2】：如果你需要编写或修改代码，**绝对不要**把大段代码塞进 JSON 里调用 write_file！
    请直接使用以下特殊的 Markdown 格式输出代码，系统会自动为你拦截并写入文件：
    
    ```javascript filepath="D:\\你的\\绝对\\路径.js"
    在这里写完整代码...
    ```
    
    【核心法则3】：需要安装依赖或运行普通脚本时，请输出 JSON 代码块来调用 run_command。
    【核心法则4】：调试排错时严禁盲猜，必须先调用 `read_file` 工具获取真实代码。
    """)
    
    messages = [system_prompt] + state["messages"]
    response = llm_with_tools.invoke(messages)
    
    # --- 新增：拦截器核心逻辑 ---
    if not response.tool_calls and response.content:
        fixed_tool_calls = extract_hallucinated_tool_calls(response.content)
        
        if fixed_tool_calls:
            print(f"\n🚨 [系统拦截] 检测到模型试图用纯文本打印 JSON！")
            for call in fixed_tool_calls:
                print(f"🔧 [强制转换] 已将纯文本强转为工具调用: {call['name']}")
            
            # 修复方案：直接创建一个全新的 AIMessage 对象来覆盖原有的 response
            response = AIMessage(
                content="[系统提示：已自动拦截纯文本 JSON 并转换为底层工具调用]",
                tool_calls=fixed_tool_calls,
                id=response.id if hasattr(response, 'id') else None
            )
    # ----------------------------

    return {"messages": [response]}

tool_node = ToolNode(tools=tools)

graph_builder = StateGraph(State)
graph_builder.add_node("chatbot", chatbot)
graph_builder.add_node("tools", tool_node)

graph_builder.add_edge(START, "chatbot")
graph_builder.add_conditional_edges("chatbot", tools_condition)
graph_builder.add_edge("tools", "chatbot")

app = graph_builder.compile()

# ==========================================
# 第三部分：运行与测试
# ==========================================
if __name__ == "__main__":
    print("🚀 本地 Agent 已启动！(输入 'q' 退出)\n")
    
    chat_history = []

    while True:
        user_input = input("👤 你的指令 (如: '看看 src 目录下有什么文件'): ")
        
        if user_input.lower() in ['q', 'quit', 'exit']:
            print("👋 再见！")
            break
            
        if not user_input.strip():
            continue

        chat_history.append(("user", user_input))

        final_state = None
        for event in app.stream({"messages": chat_history}):
            for node_name, node_state in event.items():
                latest_msg = node_state["messages"][-1]
                
                if node_name == "tools":
                    preview = latest_msg.content[:100].replace('\n', ' ')
                    print(f"  🛠️ [工具执行完成] {latest_msg.name} -> {preview}...")
                
                elif node_name == "chatbot" and not latest_msg.tool_calls:
                     print(f"\n🤖 [Agent 回复]:\n{latest_msg.content}\n")
                     print("-" * 50)
            
            final_state = event

        if final_state:
            chat_history = list(final_state.values())[0]["messages"]