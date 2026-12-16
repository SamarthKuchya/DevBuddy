import pathlib
import re
import shutil
import subprocess
from typing import Tuple
from langchain_core.tools import tool

_project_root = pathlib.Path.cwd() / "generated_project"

def clean_relative_path(path: str) -> str:
    """Strip model/proxy artifacts (e.g. '<value#...>') and invalid filename chars."""
    cleaned = re.sub(r"</?value#[^>]*>\s*", "", str(path))
    cleaned = cleaned.strip().strip("\"'`").replace("\r", "").replace("\n", "")
    # Remove any remaining characters invalid in Windows file paths
    cleaned = re.sub(r'[<>:"|?*]', "", cleaned)
    return cleaned.strip()


def clean_file_content(content: str) -> str:
    """Strip model/proxy artifacts (<value#...>, <think>, wrapping fences) from file content."""
    cleaned = re.sub(r"</?value#[^>]*>\s*", "", str(content))
    cleaned = re.sub(r"<think>.*?</think>\s*", "", cleaned, flags=re.DOTALL | re.IGNORECASE)
    stripped = cleaned.strip()
    fence = re.match(r"^```[a-zA-Z0-9_-]*\r?\n(.*?)\r?\n```\s*$", stripped, flags=re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    return cleaned

def set_project_root(path: pathlib.Path):
    """Set the project root for the current generation run."""
    global _project_root
    _project_root = path
    _project_root.mkdir(parents=True, exist_ok=True)

def get_project_root() -> pathlib.Path:
    return _project_root

def safe_path_for_project(path: str) -> pathlib.Path:
    root = get_project_root().resolve()
    cleaned = clean_relative_path(path)
    if not cleaned or cleaned == "..":
        raise ValueError(f"Invalid relative file path: {path!r}")
    p = (get_project_root() / cleaned).resolve()
    if root not in p.parents and root != p.parent and root != p:
        raise ValueError(f"Path {p} is not within the project root {root}")
    return p


@tool
def write_file(path: str, content: str) -> str:
    """Writes content to a file at the given path. The path should be relative to the project root."""
    p = safe_path_for_project(path)
    if p == get_project_root().resolve():
        raise ValueError(f"Cannot overwrite project root directory with a file: {path!r}")
    if p.exists() and p.is_dir():
        shutil.rmtree(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    cleaned_content = clean_file_content(content)
    with open(p, "w", encoding="utf-8") as f:
        f.write(cleaned_content)
    return f"WROTE TO FILE {p}"


@tool
def read_file(path: str) -> str:
    """Reads the content of a file at the given path. The path should be relative to the project root."""
    p = safe_path_for_project(path)
    if not p.exists() or p.is_dir():
        return ""
    with open(p, "r", encoding="utf-8") as f:
        return f.read()


@tool
def get_current_directory() -> str:
    """Returns the current project root directory."""
    return str(get_project_root())


@tool
def list_files(directory: str = ".") -> str:
    """List files in a directory.

    IMPORTANT: The tool name is EXACTLY 'list_files' (NOT 'repo_browser.list_files', NOT 'browse_files', NOT any other name).

    Args:
        directory: Directory path relative to project root (default: '.')

    Returns:
        Newline-separated list of file paths, or 'No files found' if empty.
    """
    root = get_project_root()
    p = safe_path_for_project(directory)
    if not p.is_dir():
        return f"Error: {p} is not a directory"
    files = [
        str(f.relative_to(root))
        for f in p.rglob("*")
        if f.is_file()
        and f.name not in ("tasks.json", "supervisor.log")
        and "traces" not in f.relative_to(root).parts
    ]
    return "\n".join(files) if files else "No files found"


@tool
def run_cmd(cmd: str, cwd: str = None, timeout: int = 30) -> Tuple[int, str, str]:
    """Runs a shell command in the specified directory and returns the result."""
    cwd_dir = safe_path_for_project(cwd) if cwd else get_project_root()
    result = subprocess.run(
        cmd, shell=True, capture_output=True, text=True, cwd=str(cwd_dir), timeout=timeout
    )
    return result.returncode, result.stdout, result.stderr