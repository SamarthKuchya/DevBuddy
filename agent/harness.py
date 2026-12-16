import json
import pathlib
import re
import shutil
import subprocess
from typing import Optional
from agent.states import Plan, TaskPlan
from agent.tools import clean_relative_path

_ARTIFACT_RE = re.compile(r"</?value#[^>]*>|<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_CODE_FENCE_LINE_RE = re.compile(r"^\s*```[a-zA-Z0-9_-]*\s*$", re.MULTILINE)
_PLACEHOLDER_RE = re.compile(r"//\s*TODO\b|//\s*implement later\b", re.IGNORECASE)


def _tasks_file(project_dir: pathlib.Path) -> pathlib.Path:
    return project_dir / "tasks.json"


def write_tasks_json(project_dir: pathlib.Path, app_name: str, task_plan: TaskPlan) -> pathlib.Path:
    """Create tasks.json in project_dir from the Architect's TaskPlan."""
    tasks = []
    for idx, step in enumerate(task_plan.implementation_steps, start=1):
        tasks.append({
            "id": idx,
            "file_path": clean_relative_path(step.file_path),
            "task_description": step.task_description.strip(),
            "status": "pending",
            "attempts": 0,
            "error": None,
        })
    payload = {
        "app_name": app_name,
        "supervisor_verified": False,
        "supervisor_issues": [],
        "tasks": tasks,
    }
    path = _tasks_file(project_dir)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def load_tasks_json(project_dir: pathlib.Path) -> dict:
    """Load tasks.json from project_dir."""
    path = _tasks_file(project_dir)
    if not path.exists():
        return {"app_name": "", "supervisor_verified": False, "supervisor_issues": [], "tasks": []}
    return json.loads(path.read_text(encoding="utf-8"))


def save_tasks_json(project_dir: pathlib.Path, data: dict) -> None:
    """Persist tasks.json to project_dir."""
    _tasks_file(project_dir).write_text(json.dumps(data, indent=2), encoding="utf-8")


def update_task_status(
    project_dir: pathlib.Path,
    task_id: int,
    status: str,
    attempts: Optional[int] = None,
    error: Optional[str] = None,
) -> dict:
    """Update a single task's status, attempts, and error in tasks.json."""
    data = load_tasks_json(project_dir)
    for task in data.get("tasks", []):
        if task.get("id") == task_id:
            task["status"] = status
            if attempts is not None:
                task["attempts"] = attempts
            task["error"] = error
            break
    save_tasks_json(project_dir, data)
    return data


def mark_supervisor_verified(
    project_dir: pathlib.Path,
    verified: bool,
    issues: Optional[list[str]] = None,
) -> dict:
    """Record the Supervisor's final verification outcome in tasks.json."""
    data = load_tasks_json(project_dir)
    data["supervisor_verified"] = verified
    data["supervisor_issues"] = issues or []
    save_tasks_json(project_dir, data)
    return data


def validate_plan(plan: Plan) -> list[str]:
    """Check the Planner LLM output for missing fields, invalid paths, or duplicates."""
    issues = []
    if not plan.name or not plan.name.strip():
        issues.append("Plan.name is empty.")
    if not plan.files:
        issues.append("Plan.files is empty.")
    seen = set()
    for f in plan.files:
        cleaned = clean_relative_path(f.path)
        if not cleaned:
            issues.append(f"Invalid file path in Plan: {f.path!r}")
        elif cleaned in seen:
            issues.append(f"Duplicate file path in Plan: {cleaned}")
        seen.add(cleaned)
    return issues


def validate_task_plan(task_plan: TaskPlan) -> list[str]:
    """Check the Architect LLM output for empty steps, invalid paths, or duplicates."""
    issues = []
    if not task_plan.implementation_steps:
        issues.append("TaskPlan.implementation_steps is empty.")
    seen = set()
    for step in task_plan.implementation_steps:
        cleaned = clean_relative_path(step.file_path)
        if not cleaned:
            issues.append(f"Invalid file_path in TaskPlan: {step.file_path!r}")
        elif cleaned in seen:
            issues.append(f"Duplicate file_path in TaskPlan: {cleaned}")
        seen.add(cleaned)
        if not step.task_description or not step.task_description.strip():
            issues.append(f"Empty task_description for {cleaned or step.file_path}")
    return issues


def _has_balanced_delimiters(code: str, pairs: dict[str, str]) -> bool:
    """Check balanced braces/brackets/parens while skipping strings and line comments."""
    stack: list[str] = []
    closing = {v: k for k, v in pairs.items()}
    in_quote: Optional[str] = None
    escaped = False
    i = 0
    n = len(code)
    while i < n:
        ch = code[i]
        if in_quote:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == in_quote:
                in_quote = None
            i += 1
            continue
        if ch in ('"', "'", "`"):
            in_quote = ch
            i += 1
            continue
        if ch == "/" and i + 1 < n and code[i + 1] == "/":
            nl = code.find("\n", i)
            i = n if nl == -1 else nl + 1
            continue
        if ch == "/" and i + 1 < n and code[i + 1] == "*":
            end = code.find("*/", i + 2)
            i = n if end == -1 else end + 2
            continue
        if ch in pairs:
            stack.append(ch)
        elif ch in closing:
            if not stack or stack[-1] != closing[ch]:
                return False
            stack.pop()
        i += 1
    return len(stack) == 0


def check_written_file(project_dir: pathlib.Path, file_path: str) -> list[str]:
    """Verify a generated file exists, is clean, and passes basic syntax/structure checks."""
    cleaned = clean_relative_path(file_path)
    if not cleaned:
        return [f"Invalid file path: {file_path!r}"]

    target = project_dir / cleaned
    if not target.exists():
        return [f"File '{cleaned}' was not created."]
    if target.is_dir():
        return [f"'{cleaned}' is a directory instead of a file."]

    content = target.read_text(encoding="utf-8", errors="replace")
    if not content.strip():
        return [f"File '{cleaned}' is empty."]

    issues: list[str] = []
    if _ARTIFACT_RE.search(content):
        issues.append(f"File '{cleaned}' contains raw model artifacts (<value#...> or <think>).")
    if _CODE_FENCE_LINE_RE.search(content):
        issues.append(f"File '{cleaned}' contains markdown code fences (```).")
    if _PLACEHOLDER_RE.search(content):
        issues.append(f"File '{cleaned}' contains unfinished placeholder comments (TODO / implement later).")

    suffix = target.suffix.lower()
    if suffix in (".html", ".htm"):
        lower = content.lower()
        if "<html" not in lower and "<!doctype" not in lower and "<body" not in lower:
            issues.append(f"HTML file '{cleaned}' is missing basic HTML structure (<!DOCTYPE>, <html>, or <body>).")
    elif suffix == ".css":
        if not _has_balanced_delimiters(content, {"{": "}"}):
            issues.append(f"CSS file '{cleaned}' has unbalanced curly braces.")
    elif suffix == ".js":
        node_bin = shutil.which("node")
        if node_bin:
            res = subprocess.run(
                [node_bin, "--check", str(target)],
                capture_output=True,
                text=True,
                timeout=10,
            )
            if res.returncode != 0:
                err = (res.stderr or res.stdout).strip().splitlines()[0] if (res.stderr or res.stdout) else "Syntax error"
                issues.append(f"JS syntax error in '{cleaned}': {err}")
        elif not _has_balanced_delimiters(content, {"{": "}", "(": ")", "[": "]"}):
            issues.append(f"JS file '{cleaned}' has unbalanced brackets/braces/parentheses.")

    return issues


def check_cross_file_consistency(project_dir: pathlib.Path) -> list[str]:
    """Verify HTML links/scripts exist and JS getElementById targets exist in index.html."""
    issues: list[str] = []
    index_path = project_dir / "index.html"
    if not index_path.exists() or index_path.is_dir():
        return issues

    html = index_path.read_text(encoding="utf-8", errors="replace")
    html_ids = set(re.findall(r'\bid\s*=\s*["\']([^"\']+)["\']', html, re.IGNORECASE))

    # Check local <script src="..."> and <link href="...">
    for ref in re.findall(r'(?:src|href)\s*=\s*["\']([^"\']+)["\']', html, re.IGNORECASE):
        if ref.startswith(("http://", "https://", "//", "data:", "#")):
            continue
        cleaned_ref = clean_relative_path(ref.split("?")[0])
        if cleaned_ref and not (project_dir / cleaned_ref).exists():
            issues.append(f"index.html references missing file '{cleaned_ref}'.")

    # Check document.getElementById('...') in JS files
    for js_file in project_dir.glob("*.js"):
        js_text = js_file.read_text(encoding="utf-8", errors="replace")
        for target_id in re.findall(r'getElementById\(\s*["\']([^"\']+)["\']\s*\)', js_text):
            if target_id not in html_ids:
                issues.append(
                    f"{js_file.name} calls getElementById('{target_id}'), which does not exist in index.html."
                )

    return issues


def verify_all_tasks(project_dir: pathlib.Path) -> tuple[bool, list[dict]]:
    """
    Supervisor check: verify every task in tasks.json is completed and its file passes checks.
    Returns (all_ok, failed_items).
    """
    data = load_tasks_json(project_dir)
    tasks = data.get("tasks", [])
    failed: list[dict] = []

    if not tasks:
        return False, [{"id": 0, "file_path": "tasks.json", "issues": ["tasks.json has no tasks."]}]

    for task in tasks:
        task_issues: list[str] = []
        if task.get("status") != "completed":
            task_issues.append(f"Task status is '{task.get('status')}' (expected 'completed').")
        task_issues.extend(check_written_file(project_dir, task.get("file_path", "")))
        if task_issues:
            failed.append({
                "id": task.get("id"),
                "file_path": task.get("file_path"),
                "issues": task_issues,
            })

    if not (project_dir / "index.html").exists():
        failed.append({
            "id": 0,
            "file_path": "index.html",
            "issues": ["Missing entry file 'index.html'."],
        })
    else:
        cross_issues = check_cross_file_consistency(project_dir)
        if cross_issues:
            failed.append({
                "id": 0,
                "file_path": "index.html",
                "issues": cross_issues,
            })

    return len(failed) == 0, failed
