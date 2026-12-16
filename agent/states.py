from pydantic import BaseModel,Field,ConfigDict
from typing import Optional

class File(BaseModel):
    path: str = Field(description="The path of the file to be created or modified")
    purpose: str = Field(description="The purpose of the file, e.g. 'To store the main function of the app'")

class Plan(BaseModel):
    is_mini_app_request: bool = Field(
        default=True,
        description="True only if the user is asking to build or code a mini web app, game, or UI tool; False otherwise.",
    )
    name: str = Field(description="The name of the app to be built")
    description: str = Field(description="A one line description of the app to be built, e.g. 'A webapp for managing your tasks'")
    tech_stack: str = Field(description="Technologies used, e.g. 'HTML, CSS, Vanilla JavaScript'")
    features: list[str] = Field(description="A list of features of the app, e.g. ['Add a task', 'View tasks', 'Delete tasks']")
    files: list[File] = Field(description="A list of files to be created, max 4 files, e.g. ['index.html', 'style.css', 'script.js']")

class ImplementationPlan(BaseModel):
    file_path: str = Field(description="The path of the file to be modified")
    task_description: str = Field(description="The description of the task to be implemented")

class TaskPlan(BaseModel):
    implementation_steps:list[ImplementationPlan]=Field(description="A list of implementation steps for the task")
    model_config=ConfigDict(extra="allow") # allows extra fields to be added to the model

class FileFix(BaseModel):
    file_path: str = Field(description="Relative path of the file to fix, e.g. 'index.html'")
    corrected_content: str = Field(description="Complete corrected content for the file")


class SupervisorReview(BaseModel):
    approved: bool = Field(description="True if all files are visually, structurally, and functionally sound.")
    summary: str = Field(description="Brief 1-sentence summary of the review or fixes applied.")
    fixes: list[FileFix] = Field(default_factory=list, description="List of file fixes needed, empty if approved.")


class CoderState(BaseModel):
    task_plan:TaskPlan=Field(description="The task plan to be implemented")
    current_step_idx:int=Field(0,description="The index of the current step to be implemented")
    current_file_content:Optional[str]=Field(None,description="The content of the current file to be implemented or modified")