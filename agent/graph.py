import warnings
import os
import re
import pathlib
from typing import TypedDict, Any, Optional
from dotenv import load_dotenv
from agent.prompts import *
from agent.states import *
from langgraph.constants import END
from langgraph.graph import StateGraph
from agent.tools import write_file, read_file, list_files, get_current_directory, run_cmd, set_project_root, clean_relative_path
from agent.llm_providers import init_llm
from agent.structured import invoke_structured
from agent.tracer import ProjectTraceCallbackHandler
from agent.harness import (
    write_tasks_json,
    update_task_status,
    mark_supervisor_verified,
    validate_plan,
    validate_task_plan,
    check_written_file,
    verify_all_tasks,
)
from agent.supervisor_tools import (
    clear_supervisor_logs,
    get_supervisor_logs,
    append_supervisor_log,
    supervisor_read_tasks,
    supervisor_update_task,
    supervisor_sanitize_file,
    supervisor_run_checks,
    supervisor_run_python_fix,
    supervisor_log,
    supervisor_finalize,
)
from langgraph.prebuilt import create_react_agent
from langsmith import traceable

warnings.filterwarnings("ignore")

load_dotenv()

GENERATED_BASE = pathlib.Path.cwd() / "generated_project"

@traceable(run_type="tool")
def _slugify(name: str) -> str:
    """Convert an app name to a safe folder name, e.g. 'My Cool App!' → 'my-cool-app'."""
    slug = name.lower().strip()
    slug = re.sub(r"[^\w\s-]", "", slug)   
    slug = re.sub(r"[\s_]+", "-", slug)     
    slug = re.sub(r"-+", "-", slug).strip("-")
    return slug



class AgentState(TypedDict, total=False):
    user_prompt: str
    plan: Plan
    app_name: str
    project_dir: str
    task_plan: TaskPlan
    tasks_file: str
    coder_state: CoderState
    status: str
    autofix_notes: list[str]
    supervisor_round: int
    supervisor_ok: bool
    supervisor_issues: list[str]
    supervisor_logs: list[str]


@traceable(run_type="chain")
def build_agent(
    provider: str = "xkiro",
    model: str = "qwen/qwen3.8-omni-flash:free",
    tracer: Optional[ProjectTraceCallbackHandler] = None,
):
    """
    Build and return a compiled LangGraph agent using the specified provider + model.

    Args:
        provider: 'xkiro', 'groq', 'gemini', or 'ollama'
        model:    model name for the chosen provider
        tracer:   optional ProjectTraceCallbackHandler to log all LLM I/O under project_dir
    """
    llm = init_llm(provider, model)
    if tracer is not None:
        llm = llm.with_config(callbacks=[tracer])

    @traceable(run_type="chain")
    def planner_agent(state: dict) -> dict:
        """
        Converts the user's prompt into a structured Plan.
        Also derives a unique app_name slug and project_dir for this run.
        """
        user_prompt = state["user_prompt"]
        prompt_text = planner_prompt(user_prompt)
        plan: Plan = invoke_structured(llm, Plan, prompt_text)
        plan_issues = validate_plan(plan)
        if plan_issues:
            plan = invoke_structured(
                llm,
                Plan,
                f"{prompt_text}\n\nFix these validation issues: {'; '.join(plan_issues)}",
            )

        base_slug = _slugify(plan.name)

        # Handling case for duplicate folder names
        candidate = GENERATED_BASE / base_slug
        counter = 1
        while candidate.exists():
            candidate = GENERATED_BASE / f"{base_slug}-{counter}"
            counter += 1

        project_dir = candidate
        project_dir.mkdir(parents=True, exist_ok=True)

        set_project_root(project_dir)
        if tracer is not None:
            tracer.set_project_dir(project_dir)

        return {
            "plan": plan,
            "app_name": plan.name,
            "project_dir": str(project_dir),
        }
    
    @traceable(run_type="chain")
    def architect_agent(state: dict) -> dict:
        """Creates TaskPlan from the Plan and writes tasks.json."""
        plan: Plan = state["plan"]
        prompt_text = architect_prompt(plan=plan.model_dump_json())
        task_plan: TaskPlan = invoke_structured(llm, TaskPlan, prompt_text)
        task_issues = validate_task_plan(task_plan)
        if task_issues:
            task_plan = invoke_structured(
                llm,
                TaskPlan,
                f"{prompt_text}\n\nFix these validation issues: {'; '.join(task_issues)}",
            )
        task_plan.plan = plan

        project_dir = pathlib.Path(state["project_dir"])
        tasks_path = write_tasks_json(project_dir, plan.name, task_plan)
        return {"task_plan": task_plan, "tasks_file": str(tasks_path)}

    @traceable(run_type="chain")
    def coder_agent(state: dict) -> dict:
        """LangGraph tool-using coder agent with per-task checker and session autofix."""
        coder_state: CoderState = state.get("coder_state")
        if coder_state is None:
            coder_state = CoderState(task_plan=state["task_plan"], current_step_idx=0)

        steps = coder_state.task_plan.implementation_steps
        if coder_state.current_step_idx >= len(steps):
            return {"coder_state": coder_state, "status": "CHECK"}

        project_dir = pathlib.Path(state["project_dir"])
        current_task = steps[coder_state.current_step_idx]
        target_path = clean_relative_path(current_task.file_path)
        task_id = getattr(current_task, "task_id", coder_state.current_step_idx + 1)

        coder_tools = [write_file, read_file, list_files, get_current_directory, run_cmd]
        react_agent = create_react_agent(llm, coder_tools)
        system_prompt = coder_prompt()

        max_attempts = 3
        last_error: str | None = None
        autofix_notes: list[str] = list(state.get("autofix_notes", []))

        for attempt in range(1, max_attempts + 1):
            update_task_status(project_dir, task_id, "in_progress", attempts=attempt, error=last_error)
            existing_content = ""
            try:
                existing_content = read_file.run(target_path)
            except Exception:
                existing_content = ""

            error_section = ""
            if last_error:
                error_section = (
                    f"\n\n=== AUTOFIX REQUIRED (Attempt {attempt}/{max_attempts}) ===\n"
                    f"The previous attempt failed with:\n{last_error}\n"
                    f"Fix this issue completely and write a valid '{target_path}' using write_file(path='{target_path}', content=...).\n"
                )

            user_prompt = (
                f"Task: {current_task.task_description}\n"
                f"File to write: {target_path}\n"
                f"Existing file content (empty if new file):\n{existing_content}\n"
                f"{error_section}\n"
                f"Implement the task fully and save the result using write_file."
            )

            try:
                react_agent.invoke({
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user",   "content": user_prompt},
                    ]
                })
                issues = check_written_file(project_dir, target_path)
                if not issues:
                    update_task_status(project_dir, task_id, "completed", attempts=attempt, error=None)
                    if last_error:
                        autofix_notes.append(f"Autofixed '{target_path}' on attempt {attempt}.")
                    coder_state.current_step_idx += 1
                    return {
                        "coder_state": coder_state,
                        "status": "CODING",
                        "autofix_notes": autofix_notes,
                    }
                last_error = "; ".join(issues)
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"

            update_task_status(project_dir, task_id, "retrying", attempts=attempt, error=last_error)

        update_task_status(project_dir, task_id, "failed", attempts=max_attempts, error=last_error)
        autofix_notes.append(f"Task '{target_path}' failed after {max_attempts} attempts: {last_error}")
        coder_state.current_step_idx += 1
        return {
            "coder_state": coder_state,
            "status": "CODING",
            "autofix_notes": autofix_notes,
        }

    @traceable(run_type="chain")
    def supervisor_agent(state: dict) -> dict:
        """
        Tool-using Supervisor agent: ALWAYS inspects tasks.json and reads all generated
        HTML/CSS/JS files to check layout, logic, and cross-file consistency before presenting.
        """
        project_dir = pathlib.Path(state["project_dir"])
        user_prompt = state.get("user_prompt", "")
        supervisor_round = state.get("supervisor_round", 0) + 1
        max_rounds = 2
        clear_supervisor_logs()

        all_ok, failed_items = verify_all_tasks(project_dir)

        # Run Supervisor ReAct agent with its own Python tools to review & fix all code
        sup_tools = [
            supervisor_read_tasks,
            supervisor_sanitize_file,
            supervisor_run_checks,
            supervisor_run_python_fix,
            supervisor_update_task,
            supervisor_log,
            supervisor_finalize,
            read_file,
            write_file,
        ]
        sup_agent = create_react_agent(llm, sup_tools)
        sup_system = (
            "You are the Supervisor Agent. Before the app is presented to the user, you MUST "
            "inspect tasks.json and read ALL generated files (index.html, style.css, script.js, etc.) "
            "to verify that the app is visually, structurally, and functionally correct.\n"
            "Workflow:\n"
            "1. Call supervisor_read_tasks() to see all tasks.\n"
            "2. Call read_file(path) on EVERY file in the project (index.html, style.css, script.js).\n"
            "3. Carefully review:\n"
            "   - UI & Grid Layout: Check that buttons/elements are in the right order and rows "
            "(for example, in a 4-column calculator grid, operators and digits must align properly "
            "without shifting rows or leaving awkward blank cells).\n"
            "   - Cross-file wiring: Verify every ID/class used in script.js and style.css exists in index.html.\n"
            "   - Functionality: Verify event handlers, edge cases, and user prompt requirements work.\n"
            "4. If you find ANY bug, layout misalignment, or artifact, fix the file directly using "
            "write_file(path, full_corrected_content) or supervisor_sanitize_file(path) / supervisor_run_python_fix(...), "
            "and log what you fixed using supervisor_log(...).\n"
            "5. Call supervisor_run_checks() at the end to verify everything passes, then call supervisor_finalize(...)."
        )
        sup_user = (
            f"Original user request: {user_prompt}\n"
            f"Supervisor Round {supervisor_round}.\n"
            f"Initial automated check status: {'PASS' if all_ok else f'FAILED: {failed_items}'}\n\n"
            "Read all generated files now, verify layout and logic, fix any issues, and log your review."
        )
        try:
            sup_agent.invoke({
                "messages": [
                    {"role": "system", "content": sup_system},
                    {"role": "user",   "content": sup_user},
                ]
            })
        except Exception as exc:
            append_supervisor_log(f"Supervisor tool loop error: {exc}")

        # Re-verify after Supervisor's Python tool fixes
        all_ok, failed_items = verify_all_tasks(project_dir)
        if all_ok:
            mark_supervisor_verified(project_dir, True)
            return {
                "status": "DONE",
                "supervisor_ok": True,
                "supervisor_issues": [],
                "supervisor_logs": get_supervisor_logs(),
                "supervisor_round": supervisor_round,
            }

        issue_summaries = [
            f"{item['file_path']}: {'; '.join(item['issues'])}"
            for item in failed_items
        ]

        if supervisor_round <= max_rounds:
            repair_steps = []
            for item in failed_items:
                fpath = item["file_path"]
                step = ImplementationPlan(
                    file_path=fpath,
                    task_description=(
                        f"Repair '{fpath}' to fix these supervisor check failures: "
                        f"{'; '.join(item['issues'])}"
                    ),
                )
                step.__dict__["task_id"] = item.get("id") or 0
                repair_steps.append(step)

            repair_plan = TaskPlan(implementation_steps=repair_steps)
            return {
                "coder_state": CoderState(task_plan=repair_plan, current_step_idx=0),
                "status": "REPAIR",
                "supervisor_ok": False,
                "supervisor_issues": issue_summaries,
                "supervisor_logs": get_supervisor_logs(),
                "supervisor_round": supervisor_round,
            }

        mark_supervisor_verified(project_dir, False, issues=issue_summaries)
        return {
            "status": "DONE",
            "supervisor_ok": False,
            "supervisor_issues": issue_summaries,
            "supervisor_logs": get_supervisor_logs(),
            "supervisor_round": supervisor_round,
        }

    graph = StateGraph(AgentState)
    graph.add_node("planner",    planner_agent)
    graph.add_node("architect",  architect_agent)
    graph.add_node("coder",      coder_agent)
    graph.add_node("supervisor", supervisor_agent)

    graph.add_edge("planner",   "architect")
    graph.add_edge("architect", "coder")

    graph.add_conditional_edges(
        "coder",
        lambda s: "supervisor" if s.get("status") == "CHECK" else "coder",
        {"supervisor": "supervisor", "coder": "coder"},
    )
    graph.add_conditional_edges(
        "supervisor",
        lambda s: "coder" if s.get("status") == "REPAIR" else "END",
        {"coder": "coder", "END": END},
    )

    graph.set_entry_point("planner")
    return graph.compile()

@traceable
def run_agent(
    user_prompt: str,
    on_state_update,
    provider: str = "xkiro",
    model: str = "qwen/qwen3.8-omni-flash:free",
) -> dict:
    """
    Runs the agent and calls callback with each state update.

    Returns:
        A dict with 'app_name' and 'project_dir' set by the planner node.
    """
    import uuid
    tracer = ProjectTraceCallbackHandler()
    llm = init_llm(provider, model)
    intent_prompt = (
        "Determine if the user's input is a request to build or code a mini app, web application, "
        "game, dashboard, or software tool (including short app names like 'calculator', 'todo list', 'snake game').\n"
        "Return is_mini_app_request=true ONLY for app/coding requests. Return false for general questions, "
        "chat, trivia, explanations, essays, or anything unrelated to coding a mini app.\n\n"
        f"User input: {user_prompt}"
    )
    intent: CodingRequestCheck = invoke_structured(llm, CodingRequestCheck, intent_prompt)
    if not intent.is_mini_app_request:
        raise ValueError("Please ask me to code only")

    compiled_agent = build_agent(provider, model, tracer=tracer)
    thread = {
        "configurable": {"thread_id": str(uuid.uuid4())},
        "callbacks": [tracer],
    }

    result_meta = {"app_name": None, "project_dir": None}

    try:
        stream = compiled_agent.stream(
            {"user_prompt": user_prompt}, thread, stream_mode="updates"
        )
        for event in stream:
            on_state_update(event)
            # Capture app_name / project_dir from the planner node output
            if "planner" in event:
                planner_out = event["planner"]
                result_meta["app_name"]    = planner_out.get("app_name")
                result_meta["project_dir"] = planner_out.get("project_dir")
    except GeneratorExit:
        raise
    except Exception:
        raise

    return result_meta