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
from agent.tools import write_file, read_file, clean_relative_path, clean_file_content, set_project_root
from agent.llm_providers import init_llm
from agent.structured import invoke_structured, _message_text
from agent.tracer import ProjectTraceCallbackHandler
from agent.harness import (
    write_tasks_json,
    load_tasks_json,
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
    supervisor_update_task,
    supervisor_run_checks,
    supervisor_finalize,
)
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
        if not plan.is_mini_app_request:
            raise ValueError("Please ask me to code only")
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
        """Direct single-call coder agent with per-task checker and session autofix."""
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
        system_prompt = coder_prompt()

        # Gather already-written sibling files locally (0 tokens for tool discovery)
        sibling_context_parts = []
        for f in sorted(project_dir.iterdir()):
            if f.is_file() and f.name not in ("tasks.json", "supervisor.log", target_path):
                sibling_context_parts.append(f"--- {f.name} ---\n{f.read_text(encoding='utf-8', errors='replace')}")
        sibling_context = "\n\n".join(sibling_context_parts)

        max_attempts = 3
        last_error: str | None = None
        autofix_notes: list[str] = list(state.get("autofix_notes", []))

        for attempt in range(1, max_attempts + 1):
            update_task_status(project_dir, task_id, "in_progress", attempts=attempt, error=last_error)
            existing_content = read_file.run(target_path) if (project_dir / target_path).is_file() else ""

            error_section = ""
            if last_error:
                error_section = (
                    f"\n=== AUTOFIX REQUIRED (Attempt {attempt}/{max_attempts}) ===\n"
                    f"Previous attempt failed with: {last_error}\n"
                    f"Fix this completely.\n"
                )

            user_prompt = (
                f"Target file: {target_path}\n"
                f"Task: {current_task.task_description}\n"
                + (f"\nExisting project files:\n{sibling_context}\n" if sibling_context else "")
                + (f"\nCurrent content of {target_path}:\n{existing_content}\n" if existing_content else "")
                + f"{error_section}\nOutput ONLY the complete raw code for {target_path}."
            )

            try:
                raw_resp = llm.invoke([
                    {"role": "system", "content": system_prompt},
                    {"role": "user",   "content": user_prompt},
                ])
                code = clean_file_content(_message_text(raw_resp))
                write_file.run({"path": target_path, "content": code})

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
        Single-call Supervisor agent: loads tasks.json and all generated files locally,
        performs 1 structured review, applies any fixes with its Python tools, and logs to supervisor.log.
        """
        project_dir = pathlib.Path(state["project_dir"])
        user_prompt = state.get("user_prompt", "")
        supervisor_round = state.get("supervisor_round", 0) + 1
        max_rounds = 2
        clear_supervisor_logs()

        all_ok, failed_items = verify_all_tasks(project_dir)
        tasks_data = load_tasks_json(project_dir)

        files_bundle = []
        for f in sorted(project_dir.iterdir()):
            if f.is_file() and f.name not in ("tasks.json", "supervisor.log"):
                files_bundle.append(f"=== {f.name} ===\n{f.read_text(encoding='utf-8', errors='replace')}")

        review_prompt = (
            "You are the Supervisor Agent. Review ALL generated files below for layout, cross-file wiring, and logic.\n"
            "- Check UI/grid layout (e.g. calculator buttons aligned in rows, no shifted numbers or awkward blank cells).\n"
            "- Check every ID/class in JS and CSS exists in index.html.\n"
            "- Check the app satisfies the user request.\n"
            "If everything is good, set approved=true and fixes=[].\n"
            "If any file needs a fix, set approved=false and include the complete corrected_content in fixes.\n\n"
            f"User request: {user_prompt}\n"
            f"Automated check status: {'PASS' if all_ok else failed_items}\n\n"
            + "\n\n".join(files_bundle)
        )

        try:
            review: SupervisorReview = invoke_structured(llm, SupervisorReview, review_prompt)
            append_supervisor_log(f"Review: {review.summary}")
            for fix in review.fixes:
                fpath = clean_relative_path(fix.file_path)
                if fpath:
                    write_file.run({"path": fpath, "content": fix.corrected_content})
                    append_supervisor_log(f"Applied Supervisor fix to '{fpath}'")
                    for t in tasks_data.get("tasks", []):
                        if t.get("file_path") == fpath:
                            supervisor_update_task.run({"task_id": t["id"], "status": "completed", "error": ""})
        except Exception as exc:
            append_supervisor_log(f"Supervisor review error: {exc}")

        # Run Python harness check after fixes
        supervisor_run_checks.run({"file_path": ""})
        all_ok, failed_items = verify_all_tasks(project_dir)
        if all_ok:
            supervisor_finalize.run({"verified": True, "summary": "All tasks verified."})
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