import uvicorn
import asyncio
import json
import uuid
import os
import io
import zipfile
import pathlib
from fastapi import FastAPI, BackgroundTasks
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse, StreamingResponse
from agent.graph import run_agent, GENERATED_BASE
from agent.llm_providers import get_models_for_provider

GENERATED_BASE.mkdir(parents=True, exist_ok=True)

app = FastAPI()

MAX_PROMPT_LENGTH = 2200

tasks = {}

@app.get("/api/providers/{provider}/models")
async def list_models(provider: str):
    """
    Returns the available model list for the requested provider.
    Provider values: xkiro | gemini | groq | ollama
    """
    try:
        models = get_models_for_provider(provider)
        return JSONResponse(content={"models": models})
    except ValueError as e:
        return JSONResponse(status_code=400, content={"error": str(e)})
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})


async def _notify_task(task_id: str):
    """Wake up any SSE listeners waiting on task_id."""
    task = tasks.get(task_id)
    if task and "condition" in task:
        async with task["condition"]:
            task["condition"].notify_all()


async def run_agent_background(task_id: str, prompt: str, provider: str, model: str):
    """
    Runs the agent in a background thread and updates the shared tasks dict
    with progress logs, app_name, and project_dir.
    """
    tasks[task_id]["status"] = "running"
    loop = asyncio.get_running_loop()
    await _notify_task(task_id)

    def notify():
        asyncio.run_coroutine_threadsafe(_notify_task(task_id), loop)

    def agent_process():
        try:
            def on_update(event):
                if "planner" in event:
                    app_name = event["planner"].get("app_name")
                    project_dir = event["planner"].get("project_dir")
                    if app_name:
                        tasks[task_id]["app_name"] = app_name
                        tasks[task_id]["logs"].append(
                            f"🏷  App name decided: \"{app_name}\""
                        )
                    if project_dir:
                        tasks[task_id]["project_dir"] = project_dir
                        folder = pathlib.Path(project_dir).name
                        tasks[task_id]["logs"].append(
                            f"📁  Project folder: generated_project/{folder}"
                        )
                elif "architect" in event:
                    tasks[task_id]["logs"].append(
                        "📋  Architect created tasks.json"
                    )
                elif "coder" in event:
                    coder_out = event["coder"]
                    notes = coder_out.get("autofix_notes") or []
                    if notes:
                        last_note = notes[-1]
                        if last_note not in tasks[task_id]["logs"]:
                            tasks[task_id]["logs"].append(f"🛠  {last_note}")
                elif "supervisor" in event:
                    sup_out = event["supervisor"]
                    for sup_log in sup_out.get("supervisor_logs") or []:
                        tasks[task_id]["logs"].append(f"🛡  {sup_log}")
                    if sup_out.get("supervisor_ok"):
                        tasks[task_id]["logs"].append(
                            "🛡  Supervisor verified all tasks in tasks.json"
                        )
                    else:
                        issues = sup_out.get("supervisor_issues") or []
                        tasks[task_id]["logs"].append(
                            f"🔍  Supervisor requested repair: {'; '.join(issues)}"
                        )
                notify()

            meta = run_agent(prompt, on_update, provider=provider, model=model)

            # Store metadata in the task for the frontend to consume
            tasks[task_id]["app_name"]    = meta.get("app_name")
            tasks[task_id]["project_dir"] = meta.get("project_dir")
            tasks[task_id]["status"]      = "done"
            tasks[task_id]["logs"].append(
                f"✅  \"{meta.get('app_name', 'App')}\" generated successfully!"
            )
            notify()

        except Exception as e:
            tasks[task_id]["status"] = "error"
            tasks[task_id]["logs"].append(str(e))
            notify()

    await loop.run_in_executor(None, agent_process)

@app.post("/generate")
async def generate_app(prompt_data: dict, background_tasks: BackgroundTasks):
    """
    Starts a new agent generation task in the background and returns a task ID.

    Expected body:
        {
            "prompt":   "...",
            "provider": "xkiro" | "gemini" | "groq" | "ollama",
            "model":    "<model-name>"
        }
    """
    prompt   = prompt_data.get("prompt",   "").strip()
    provider = prompt_data.get("provider", "xkiro").strip().lower()
    model    = prompt_data.get("model",    "qwen/qwen3.8-omni-flash:free").strip()

    if not prompt:
        return JSONResponse(status_code=400, content={"error": "Prompt is required"})
    if len(prompt) > MAX_PROMPT_LENGTH:
        return JSONResponse(
            status_code=400,
            content={"error": f"Prompt too long. Max {MAX_PROMPT_LENGTH} characters."},
        )
    if provider not in ("xkiro", "gemini", "groq", "ollama"):
        return JSONResponse(status_code=400, content={"error": f"Unknown provider: {provider}"})

    task_id = str(uuid.uuid4())
    tasks[task_id] = {
        "status":      "starting",
        "logs":        [],
        "app_name":    None,
        "project_dir": None,
        "condition":   asyncio.Condition(),
    }

    background_tasks.add_task(run_agent_background, task_id, prompt, provider, model)
    return JSONResponse(content={"task_id": task_id})

@app.get("/events/{task_id}")
async def stream_events(task_id: str):
    """Server-Sent Events (SSE) stream pushing live logs and completion status."""
    if task_id not in tasks:
        return JSONResponse(status_code=404, content={"error": "Task not found"})

    def _sse(event_name: str, payload: dict) -> str:
        return f"event: {event_name}\ndata: {json.dumps(payload)}\n\n"

    async def event_stream():
        sent_logs = 0
        sent_app_name = False
        sent_project_dir = False

        while True:
            task = tasks.get(task_id)
            if not task:
                break

            logs = task["logs"]
            while sent_logs < len(logs):
                yield _sse("log", {"message": logs[sent_logs]})
                sent_logs += 1

            meta_payload = {}
            if task.get("app_name") and not sent_app_name:
                meta_payload["app_name"] = task["app_name"]
                sent_app_name = True
            if task.get("project_dir") and not sent_project_dir:
                meta_payload["project_dir"] = task["project_dir"]
                sent_project_dir = True
            if meta_payload:
                yield _sse("meta", meta_payload)

            if task["status"] in ("done", "error"):
                yield _sse("status", {
                    "status":      task["status"],
                    "app_name":    task.get("app_name"),
                    "project_dir": task.get("project_dir"),
                    "error":       logs[-1] if task["status"] == "error" and logs else None,
                })
                tasks.pop(task_id, None)
                break

            try:
                async with task["condition"]:
                    await asyncio.wait_for(task["condition"].wait(), timeout=15.0)
            except asyncio.TimeoutError:
                yield ": keepalive\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )

@app.get("/traces/{folder_name}")
async def get_traces(folder_name: str):
    """Return parsed LLM/tool trace events and tasks.json summary for a generated project."""
    project_path = (GENERATED_BASE / folder_name).resolve()
    if GENERATED_BASE.resolve() not in project_path.parents or not project_path.is_dir():
        return JSONResponse(status_code=404, content={"error": f"Project '{folder_name}' not found."})

    trace_file = project_path / "traces" / "llm_traces.jsonl"
    traces = []
    if trace_file.exists():
        for line in trace_file.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                traces.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    tasks_file = project_path / "tasks.json"
    tasks_data = None
    if tasks_file.exists():
        try:
            tasks_data = json.loads(tasks_file.read_text(encoding="utf-8", errors="replace"))
        except json.JSONDecodeError:
            tasks_data = None

    return JSONResponse(content={"folder": folder_name, "traces": traces, "tasks": tasks_data})


@app.get("/download/{folder_name}")
async def download_project(folder_name: str):
    """
    Zips the requested project subfolder (generated_project/<folder_name>)
    and streams it back as a .zip attachment.
    """
    project_path = GENERATED_BASE / folder_name

    if not project_path.exists() or not project_path.is_dir():
        return JSONResponse(
            status_code=404,
            content={"error": f"Project '{folder_name}' not found."},
        )

    # Build ZIP in memory — exclude tasks.json and traces/
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        for file_path in project_path.rglob("*"):
            if file_path.is_file():
                arcname = file_path.relative_to(project_path)
                if arcname.name == "tasks.json" or (arcname.parts and arcname.parts[0] == "traces"):
                    continue
                zf.write(file_path, arcname)
    buffer.seek(0)

    zip_filename = f"{folder_name}.zip"
    headers = {"Content-Disposition": f'attachment; filename="{zip_filename}"'}
    return StreamingResponse(
        buffer,
        media_type="application/zip",
        headers=headers,
    )

# Serve ALL generated projects under /generated_project/<app-slug>/
app.mount(
    "/generated_project",
    StaticFiles(directory=str(GENERATED_BASE)),
    name="generated_project",
)

app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)