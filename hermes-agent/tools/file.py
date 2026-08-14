"""
文件操作工具集。

提供三个基础工具：
- list_directory: 列目录
- read_file:      读文件
- write_file:     写文件（会自动建父目录）

用 LangChain 的 @tool 装饰器声明，agent/graph.py 会把它们绑定给 LLM。
"""
import os

from langchain_core.tools import tool


@tool
def list_directory(path: str) -> str:
    """列出指定目录下的文件和子目录。参数 path 必须是绝对路径。"""
    try:
        items = os.listdir(path)
        return f"目录 {path} 内容: {', '.join(items)}"
    except Exception as e:
        return f"读取目录失败: {e}"


@tool
def read_file(file_path: str) -> str:
    """
    读取指定文件的内容。参数 file_path 必须是绝对路径。
    如果路径指向目录，会降级返回目录内容列表（而不是报错），方便继续探索。
    """
    try:
        # 降级 1：路径是目录 → 返回目录内容，避免卡住
        if os.path.isdir(file_path):
            items = os.listdir(file_path)
            return f"{file_path} 是一个目录，内容为: {', '.join(items)}"
        # 降级 2：路径不存在 → 明确告知
        if not os.path.exists(file_path):
            return f"错误: {file_path} 不存在。"
        # 正常读文件
        with open(file_path, "r", encoding="utf-8") as f:
            return f"文件 {file_path} 的内容为:\n{f.read()}"
    except Exception as e:
        return f"读取文件失败: {e}"


@tool
def write_file(file_path: str, content: str) -> str:
    """
    向指定文件写入内容（覆盖写）。需要写代码或新建文件时调用本工具。
    参数 file_path 必须是绝对路径；父目录不存在时会自动创建。
    """
    try:
        # 自动建父目录，避免目录不存在导致写入失败
        os.makedirs(os.path.dirname(os.path.abspath(file_path)), exist_ok=True)
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(content)
        return f"成功写入 {file_path}"
    except Exception as e:
        return f"写入失败: {e}"
