import datetime
import json
import subprocess
import sys
from langchain_core.tools import tool
from agent.tools import get_project_root, safe_path_for_project, clean_file_content
from agent.harness import (
    load_tasks_json,
    update_task_status,
    mark_supervisor_verified,
    check_written_file,
    verify_all_tasks,
)

_session_logs: list[str] = []


def clear_supervisor_logs() -> None:
    _session_logs.clear()


def get_supervisor_logs() -> list[str]:
    return list(_session_logs)


def append_supervisor_log(message: str) -> str:
    """Append a timestamped entry to supervisor.log in the project root and session logs."""
    root = get_project_root()
    ts = datetime.datetime.now().strftime("%H:%M:%S")
    entry = f"[{ts}] {message}"
    _session_logs.append(entry)
    log_path = root / "supervisor.log"
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(entry + "\n")
    return entry


@tool
def supervisor_read_tasks() -> str:
    """Read tasks.json for the current project and return its JSON contents."""
    data = load_tasks_json(get_project_root())
    return json.dumps(data, indent=2)


@tool
def supervisor_update_task(task_id: int, status: str, error: str = "") -> str:
    """Update a task's status ('completed', 'failed', 'pending') and optional error in tasks.json."""
    err_val = error.strip() or None
    update_task_status(get_project_root(), task_id, status, error=err_val)
    append_supervisor_log(f"Updated task #{task_id} -> {status}" + (f" ({err_val})" if err_val else ""))
    return f"Task #{task_id} updated to '{status}'."


@tool
def supervisor_sanitize_file(file_path: str) -> str:
    """Strip model artifacts (<value#...>, <think>, wrapping code fences) from a project file."""
    p = safe_path_for_project(file_path)
    if not p.exists() or p.is_dir():
        return f"Cannot sanitize '{file_path}': file does not exist."
    raw = p.read_text(encoding="utf-8", errors="replace")
    cleaned = clean_file_content(raw)
    if cleaned != raw:
        p.write_text(cleaned, encoding="utf-8")
        append_supervisor_log(f"Sanitized artifacts from '{file_path}'")
        return f"Sanitized '{file_path}' ({len(raw)} -> {len(cleaned)} chars)."
    return f"'{file_path}' had no artifacts to clean."


@tool
def supervisor_run_checks(file_path: str = "") -> str:
    """
    Run harness checks on a single file (if file_path is provided) or on all tasks in tasks.json.
    Returns JSON with pass/fail status and any issues found.
    """
    root = get_project_root()
    if file_path.strip():
        issues = check_written_file(root, file_path)
        result = {"file_path": file_path, "ok": len(issues) == 0, "issues": issues}
        append_supervisor_log(f"Checked '{file_path}': {'PASS' if result['ok'] else issues}")
        return json.dumps(result, indent=2)

    all_ok, failed = verify_all_tasks(root)
    result = {"all_ok": all_ok, "failed": failed}
    append_supervisor_log(f"Verified all tasks: {'ALL PASS' if all_ok else f'{len(failed)} issue(s)'}")
    return json.dumps(result, indent=2)


@tool
def supervisor_run_python_fix(python_code: str) -> str:
    """
    Execute a short Python script inside the current project directory to inspect or fix files/JSON.
    Use this when a custom Python fix is needed.
    """
    root = get_project_root()
    res = subprocess.run(
        [sys.executable, "-c", python_code],
        cwd=str(root),
        capture_output=True,
        text=True,
        timeout=15,
    )
    output = (res.stdout or "") + (res.stderr or "")
    append_supervisor_log(f"Ran Python fix (exit={res.returncode})")
    return f"exit_code={res.returncode}\n{output.strip()}"


@tool
def supervisor_log(message: str) -> str:
    """Write a log entry to supervisor.log and stream it to the user console."""
    return append_supervisor_log(message)


@tool
def supervisor_finalize(verified: bool, summary: str) -> str:
    """Mark supervisor_verified in tasks.json and record the final summary in supervisor.log."""
    issues = [] if verified else [summary]
    mark_supervisor_verified(get_project_root(), verified, issues=issues)
    append_supervisor_log(f"Finalized: verified={verified} — {summary}")
    return f"Supervisor finalized: verified={verified}"
