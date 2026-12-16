// ─── DOM refs ────────────────────────────────────────────────────────────────
const requirementsInput = document.getElementById('requirements');
const submitBtn = document.getElementById('submitBtn');
const consoleOutput = document.getElementById('consoleOutput');
const preview = document.getElementById('preview');
const charCount = document.getElementById('charCount');
const providerSelect = document.getElementById('providerSelect');
const modelSelect = document.getElementById('modelSelect');
const modelStatus = document.getElementById('modelStatus');
const statusBadge = document.getElementById('statusBadge');
const refreshBtn = document.getElementById('refreshBtn');
const tracesBtn = document.getElementById('tracesBtn');
const downloadBtn = document.getElementById('downloadBtn');
const tracesViewer = document.getElementById('tracesViewer');
let showingTraces = false;

// Refresh button — reloads the current iframe URL
refreshBtn.addEventListener('click', () => {
    if (preview.src && preview.src !== 'about:blank') {
        const base = preview.src.split('?')[0];
        preview.src = `${base}?t=${Date.now()}`;
    }
});

// Download button — triggers ZIP download from the server
downloadBtn.addEventListener('click', () => {
    if (!projectDir) return;
    const folderName = projectDir.split(/[\\/]/).pop();
    // Navigate to the download URL — browser will prompt a Save As dialog
    window.location.href = `/download/${folderName}`;
});

// Check Traces button — toggles between Preview iframe and LLM/Tool Traces viewer
tracesBtn.addEventListener('click', async () => {
    if (!projectDir) return;
    if (showingTraces) {
        showingTraces = false;
        tracesViewer.hidden = true;
        preview.hidden = false;
        tracesBtn.textContent = '🔍 Check Traces';
        return;
    }

    const folderName = projectDir.split(/[\\/]/).pop();
    tracesBtn.disabled = true;
    tracesBtn.textContent = 'Loading…';

    try {
        const res = await fetch(`/traces/${folderName}`);
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || 'Failed to load traces');

        renderTracesViewer(data);
        showingTraces = true;
        preview.hidden = true;
        tracesViewer.hidden = false;
        tracesBtn.textContent = '← Back to Preview';
    } catch (err) {
        logToConsole(`Unable to load traces: ${err.message}`, 'error');
        tracesBtn.textContent = '🔍 Check Traces';
    } finally {
        tracesBtn.disabled = false;
    }
});

function renderTracesViewer(data) {
    const traces = data.traces || [];
    const tasks = (data.tasks && data.tasks.tasks) || [];
    const verified = data.tasks && data.tasks.supervisor_verified;

    const totalTokens = traces.reduce((acc, t) => acc + ((t.tokens && t.tokens.total_tokens) || 0), 0);

    let html = `<div class="traces-summary">
        <span class="traces-pill">Events: ${traces.length}</span>
        <span class="traces-pill">Tasks: ${tasks.length}</span>
        <span class="traces-pill">Supervisor: ${verified ? '✅ Verified' : '⚠ Unverified'}</span>
        ${totalTokens ? `<span class="traces-pill">Total Tokens: ${totalTokens}</span>` : ''}
    </div>`;

    if (traces.length === 0) {
        html += `<p style="color:#94a3b8;">No traces recorded for this project yet.</p>`;
        tracesViewer.innerHTML = html;
        return;
    }

    html += traces.map(t => {
        const label = t.tool || t.model || '';
        const tok = t.tokens && t.tokens.total_tokens ? `${t.tokens.total_tokens} tok` : '';
        const meta = [label, tok, t.timestamp].filter(Boolean).join(' · ');
        const bodyObj = { ...t };
        delete bodyObj.seq;
        delete bodyObj.timestamp;
        delete bodyObj.event;
        if (Array.isArray(bodyObj.messages)) {
            bodyObj.messages = bodyObj.messages
                .map(m => Array.isArray(m) ? m.filter(x => x && x.role !== 'system') : m)
                .filter(m => m && (!Array.isArray(m) || m.length > 0) && m.role !== 'system');
        }
        return `<details class="trace-card">
            <summary>
                <span class="trace-seq">#${t.seq}</span>
                <span class="trace-badge trace-${escapeHtml(t.event)}">${escapeHtml(t.event)}</span>
                <span class="trace-meta">${escapeHtml(meta)}</span>
            </summary>
            <pre class="trace-body">${escapeHtml(JSON.stringify(bodyObj, null, 2))}</pre>
        </details>`;
    }).join('');

    tracesViewer.innerHTML = html;
}

// ─── Character counter ───────────────────────────────────────────────────────
requirementsInput.addEventListener('input', () => {
    const len = requirementsInput.value.length;
    charCount.textContent = `${len} / 2000`;
    charCount.style.color = len > 1800 ? '#f87171' : '#6b7280';
});

// ─── Provider → Model loading ────────────────────────────────────────────────
async function loadModels(provider) {
    modelSelect.disabled = true;
    modelSelect.innerHTML = '<option value="">Loading…</option>';
    modelStatus.textContent = '';
    modelStatus.className = 'model-status';

    try {
        const res = await fetch(`/api/providers/${provider}/models`);
        const data = await res.json();

        if (!res.ok) throw new Error(data.error || 'Failed to fetch models');

        const models = data.models || [];
        if (models.length === 0) throw new Error('No models returned by provider');

        modelSelect.innerHTML = models
            .map(m => `<option value="${m}">${m}</option>`)
            .join('');
        if (provider === 'xkiro' && models.includes('qwen/qwen3.8-omni-flash:free')) {
            modelSelect.value = 'qwen/qwen3.8-omni-flash:free';
        }
        modelSelect.disabled = false;

        modelStatus.textContent = `✓  ${models.length} model${models.length > 1 ? 's' : ''} available`;
        modelStatus.className = 'model-status success';

    } catch (err) {
        modelSelect.innerHTML = '<option value="">Unavailable</option>';
        modelSelect.disabled = true;
        modelStatus.textContent = `⚠  ${err.message}`;
        modelStatus.className = 'model-status error';
    }
}

// Load models on page load and on provider change
loadModels(providerSelect.value);
providerSelect.addEventListener('change', () => loadModels(providerSelect.value));

// ─── SSE streaming helpers ───────────────────────────────────────────────────
let eventSource = null;
let streamTimeout = null;
let projectDir = null;   // set once the planner responds
let appBannerShown = false;
const MAX_STREAM_MS = 10 * 60 * 1000;

function stopStream() {
    if (eventSource) { eventSource.close(); eventSource = null; }
    if (streamTimeout) { clearTimeout(streamTimeout); streamTimeout = null; }
}

function setBadge(text, cls) {
    statusBadge.textContent = text;
    statusBadge.className = `status-badge ${cls}`;
}

function connectSSE(taskId) {
    stopStream();
    eventSource = new EventSource(`/events/${taskId}`);

    eventSource.addEventListener('log', (e) => {
        const payload = JSON.parse(e.data);
        if (payload.message) logToConsole(payload.message);
    });

    eventSource.addEventListener('meta', (e) => {
        const meta = JSON.parse(e.data);
        if (meta.app_name && !appBannerShown) {
            appBannerShown = true;
            logAppNameBanner(meta.app_name);
        }
        if (meta.project_dir) {
            projectDir = meta.project_dir;
        }
    });

    eventSource.addEventListener('status', (e) => {
        const data = JSON.parse(e.data);
        if (data.project_dir) projectDir = data.project_dir;
        stopStream();
        resetBtn();

        if (data.status === 'done') {
            const folderName = projectDir
                ? projectDir.split(/[\\/]/).pop()
                : '';
            const previewUrl = folderName
                ? `/generated_project/${folderName}/index.html?t=${Date.now()}`
                : `/generated_project/index.html?t=${Date.now()}`;

            preview.src = previewUrl;
            preview.hidden = false;
            tracesViewer.hidden = true;
            showingTraces = false;
            tracesBtn.textContent = '🔍 Check Traces';
            refreshBtn.disabled = false;
            tracesBtn.disabled = false;
            downloadBtn.disabled = false;
            logToConsole(`🚀  Preview loaded from: ${previewUrl.split('?')[0]}`, 'success');
            setBadge('done', 'badge-done');
        } else {
            if (projectDir) tracesBtn.disabled = false;
            logToConsole(`Error: ${data.error || 'Unknown error occurred'}`, 'error');
            setBadge('error', 'badge-error');
        }
    });

    eventSource.onerror = () => {
        if (eventSource && eventSource.readyState === EventSource.CLOSED) {
            stopStream();
            resetBtn();
        }
    };

    streamTimeout = setTimeout(() => {
        stopStream();
        logToConsole('Timed out after 10 minutes. Please try again.', 'error');
        setBadge('timeout', 'badge-error');
        resetBtn();
    }, MAX_STREAM_MS);
}

// ─── Generate button ─────────────────────────────────────────────────────────
submitBtn.addEventListener('click', async () => {
    const requirements = requirementsInput.value.trim();
    if (!requirements) {
        logToConsole('Please enter your app requirements.', 'error');
        return;
    }

    const provider = providerSelect.value;
    const model = modelSelect.value;

    if (!model || model === 'Unavailable') {
        logToConsole('Please select a valid model before generating.', 'error');
        return;
    }

    // Reset state
    submitBtn.disabled = true;
    submitBtn.textContent = 'Generating…';
    consoleOutput.innerHTML = '';
    projectDir = null;
    appBannerShown = false;
    showingTraces = false;
    tracesViewer.hidden = true;
    preview.hidden = false;
    tracesBtn.disabled = true;
    tracesBtn.textContent = '🔍 Check Traces';
    setBadge('running', 'badge-running');
    logToConsole(`⚙  Starting with ${provider.toUpperCase()} / ${model} …`);

    try {
        const res = await fetch('/generate', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ prompt: requirements, provider, model }),
        });

        if (!res.ok) throw new Error(`Server responded with status: ${res.status}`);

        const data = await res.json();

        if (data.task_id) {
            connectSSE(data.task_id);
        } else {
            logToConsole('Failed to start task.', 'error');
            resetBtn();
        }
    } catch (err) {
        logToConsole(`An error occurred: ${err.message}`, 'error');
        resetBtn();
    }
});

// ─── Helpers ─────────────────────────────────────────────────────────────────
function resetBtn() {
    submitBtn.textContent = 'Generate App';
    submitBtn.disabled = false;
}

/**
 * Render a highlighted app-name banner inside the console.
 */
function logAppNameBanner(appName) {
    const banner = document.createElement('div');
    banner.className = 'app-name-banner';
    banner.innerHTML = `
        <span class="banner-label">APP NAME</span>
        <span class="banner-name">${escapeHtml(appName)}</span>
    `;
    consoleOutput.appendChild(banner);
    consoleOutput.scrollTop = consoleOutput.scrollHeight;
}

function logToConsole(message, type = 'message') {
    const el = document.createElement('p');
    el.textContent = `> ${message}`;
    el.style.margin = '0';
    if (type === 'error') el.style.color = '#f87171';
    if (type === 'success') el.style.color = '#4ade80';
    consoleOutput.appendChild(el);
    consoleOutput.scrollTop = consoleOutput.scrollHeight;
}

function escapeHtml(str) {
    return str.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
}
