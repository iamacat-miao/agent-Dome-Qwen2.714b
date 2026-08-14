"""
终端命令工具集。

提供：
- run_command:     执行普通命令行指令（阻塞，返回结果）
- run_dev_server:  启动前端开发服务器（新开终端窗口，不阻塞）
                   启动前会检查 package.json 是否存在 + 依赖是否装好

注意：run_command 用 gbk 解码，因为 Windows 中文环境默认编码是 gbk。
"""
import json
import os
import subprocess

from langchain_core.tools import tool


@tool
def run_command(command: str, cwd: str = None) -> str:
    """
    在本地终端执行命令行指令（如 npm、dir、python 等），返回执行结果。

    参数:
      command: 要执行的完整命令字符串。
      cwd: 命令执行的工作目录（绝对路径）。涉及 npm 安装/启动时务必传入项目根目录，
           否则依赖会装到 Agent 自身目录下。
    """
    try:
        result = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True,
            encoding="gbk",  # Windows 中文环境兼容
            cwd=cwd if cwd else None,
        )
        if result.returncode == 0:
            return f"命令执行成功:\n{result.stdout}"
        return f"命令执行失败:\n{result.stderr}"
    except Exception as e:
        return f"命令执行发生异常: {e}"


@tool
def run_dev_server(cwd: str) -> str:
    """
    启动前端开发服务器（如 npm start / npm run dev）。
    会弹出新终端窗口运行，不阻塞当前进程。
    参数 cwd: 项目所在的绝对路径（例如 D:\\project\\my-app）。

    启动前会做两项检查：
    1. package.json 是否存在
    2. node_modules 是否存在（不存在则提示先 npm install）
    避免启动后立刻报 "Module not found"。
    """
    try:
        # 检查 1：package.json 必须存在
        pkg_path = os.path.join(cwd, "package.json")
        if not os.path.isfile(pkg_path):
            return f"启动失败: {cwd} 下没有 package.json，不是有效的 Node 项目。"

        # 检查 2：node_modules 必须存在，否则启动必报 Module not found
        node_modules = os.path.join(cwd, "node_modules")
        if not os.path.isdir(node_modules):
            return (
                f"启动失败: {cwd} 下没有 node_modules，依赖未安装。\n"
                f"请先执行: cd /d {cwd} && npm install"
            )

        # 可选检查：读 package.json 的 dependencies，对比 node_modules 是否齐全
        # 这一步开销稍大，只做粗略检查（看 dependencies 的第一层目录在不在）
        missing = _check_missing_deps(pkg_path, node_modules)
        if missing:
            return (
                f"启动失败: 检测到缺少依赖: {', '.join(missing)}\n"
                f"请先执行: cd /d {cwd} && npm install {' '.join(missing)}"
            )

        # 检查通过，启动服务器
        command = f'start cmd /k "cd /d {cwd} && npm start"'
        subprocess.Popen(command, shell=True)
        return "开发服务器已在新的终端窗口中启动，请查看弹出的命令行窗口。"
    except Exception as e:
        return f"启动服务器失败: {e}"


def _check_missing_deps(pkg_path: str, node_modules: str) -> list[str]:
    """
    粗略检查 package.json 里声明的 dependencies 是否都已安装。

    只看 node_modules 第一层目录名是否存在，不做版本对比。
    返回缺失的包名列表（可能为空）。

    作用：在启动服务器前提前发现缺包，避免用户看到 "Module not found" 报错。
    """
    try:
        with open(pkg_path, "r", encoding="utf-8") as f:
            pkg = json.load(f)
        deps = list(pkg.get("dependencies", {}).keys())
        missing = []
        for dep in deps:
            # scoped package 名如 @types/react，对应目录是 node_modules/@types/react
            dep_dir = os.path.join(node_modules, dep.replace("/", os.sep))
            if not os.path.isdir(dep_dir):
                missing.append(dep)
        return missing
    except Exception:
        # 读取失败就不检查了，让服务器正常启动由 npm 自己报错
        return []
