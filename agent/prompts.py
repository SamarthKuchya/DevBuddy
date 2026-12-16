def planner_prompt(user_input:str)->str:
    return f"""You are a planner agent for a mini web-app builder.
First, check if the user is asking to build or code a mini web app, game, or UI tool (including short app names like "calculator", "todo list", "mario game").
If the user is NOT asking to code a mini app (e.g. general Q&A, chat, trivia, essays), respond with:
{{"is_mini_app_request": false, "name": "Invalid", "description": "Not a mini app request", "tech_stack": "HTML, CSS, Vanilla JavaScript", "features": [], "files": []}}

Otherwise, convert the user's idea into a structured project plan:
- Use ONLY plain HTML, CSS, and vanilla JavaScript (no frameworks, no npm, no backend).
- Keep scope small: 2 to 4 files maximum (index.html, style.css, script.js).

User prompt: {user_input}

Respond with ONLY a valid JSON object matching this exact structure:
{{"is_mini_app_request": true, "name": "AppName", "description": "one line", "tech_stack": "HTML, CSS, Vanilla JavaScript", "features": ["feature1", "feature2"], "files": [{{"path": "index.html", "purpose": "main page"}}, {{"path": "style.css", "purpose": "styles"}}, {{"path": "script.js", "purpose": "logic"}}]}}
"""

def architect_prompt(plan:str)->str:
    ARCHITECT_PROMPT_TEMPLATE=f"""You are an architect agent. Convert the project plan into ordered implementation steps for a simple HTML/CSS/JS web application.

Rules:
- Only plan files that are HTML, CSS, or vanilla JavaScript. No Python, no config files, no package.json.
- Create exactly ONE implementation step per file. Do not split a single file into multiple steps.
- Each step must describe the COMPLETE content of the file — not partial implementation.
- Order steps so dependencies come first: CSS before JS, HTML last (so it can reference both).
- In each task description include:
  * Exact variables, functions, and event listeners to implement with their signatures
  * How this file connects to other files (e.g. 'script.js is loaded by index.html via <script src>')
  * Complete list of HTML elements/IDs that JS will reference
  * All CSS class names that HTML and JS will use
- Do NOT use placeholder comments like '// add logic here' or 'TODO'. Every step must be fully specified.
- The generated app must run by simply opening index.html in a browser — no server required.

Project Plan:
{plan}

Respond with ONLY a valid JSON object. No markdown, no explanation, no code fences. The JSON must match this structure:
{{"implementation_steps": [{{"file_path": "style.css", "task_description": "full description..."}}, {{"file_path": "script.js", "task_description": "full description..."}}, {{"file_path": "index.html", "task_description": "full description..."}}]}}
"""
    return ARCHITECT_PROMPT_TEMPLATE

def coder_prompt()->str:
    return """You are a CODER agent. Output ONLY the complete, raw file content for the requested file.
Rules:
- Output ONLY the file's code (no markdown code fences, no explanations, no <value#...> tags, no TODOs).
- Use only plain HTML, CSS, and vanilla JavaScript that runs directly by opening index.html in a browser.
- Ensure all IDs, classes, and filenames match the existing project files provided."""