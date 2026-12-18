(() => {
"use strict";
const $ = id => document.getElementById(id);
let attachments = [];
let activeTask = null;
let pollTimer = null;
let annotateMode = false;
let annotationDirty = false;
let settings = null;
let skills = [];
let builtins = [];
let mentionItems = [];

let currentPrompt = "";
let currentAttachments = [];
let submittingTask = false;
let currentConversationId = "";
const disclosureStates = new Map();
const ACTIVE_TASK_STATES = new Set(["queued_plan","checking_attachments","thinking","planning","revision","chat_responding","chat_thoughts","queued","running"]);
function setSendButtonState(task = activeTask) {
  const button = $("motionit-send");
  if (!button) return;
  const active = submittingTask || (task && ACTIVE_TASK_STATES.has(task.status));
  button.classList.toggle("is-stop", !!active);
  button.setAttribute("aria-label", active ? "Stop current task" : "Send request");
  button.title = active ? "Stop current task" : "Send request";
  if (submittingTask && !(task && ACTIVE_TASK_STATES.has(task.status))) {
    button.disabled = true;
    button.innerHTML = '<i class="ph ph-square"></i>';
  } else if (active) {
    button.disabled = false;
    button.innerHTML = '<i class="ph ph-square"></i>';
  } else {
    button.disabled = false;
    button.innerHTML = '<i class="ph ph-arrow-up"></i><span>Send</span>';
  }
}
function taskIsActive(task = activeTask) {
  return !!task && ACTIVE_TASK_STATES.has(task.status);
}
function activateChat(prompt) {
  const home = document.querySelector(".mi-home");
  if (home) home.classList.add("mi-chat-mode");
  const chat = $("motionit-chat");
  if (chat) chat.hidden = false;
  if (prompt) currentPrompt = prompt;
}
function disclosureKey(taskId, name) { return String(taskId || "") + ":" + name; }
function rememberDisclosureState(root) {
  if (!root) return;
  root.querySelectorAll("details[data-disclosure][data-task-id]").forEach(node => {
    disclosureStates.set(disclosureKey(node.dataset.taskId, node.dataset.disclosure), !!node.open);
  });
  while (disclosureStates.size > 240) disclosureStates.delete(disclosureStates.keys().next().value);
}
function disclosureIsOpen(taskId, name, defaultValue) {
  const key = disclosureKey(taskId, name);
  return disclosureStates.has(key) ? disclosureStates.get(key) : defaultValue;
}
function renderChatActivity(task) {
  const events = task.events || [];
  const streamEvent = [...events].reverse().find(event => event.kind === "stream");
  const active = !["completed","failed","cancelled","awaiting_approval"].includes(task.status);
  let html = '<article class="mi-chat-process">';
  if (active || task.intent === "chat") {
    const complete = !active;
    const isOpen = disclosureIsOpen(task.id, "thinking", active);
    html += '<details class="mi-chat-thinking" data-disclosure="thinking" data-task-id="' + esc(task.id) + '" ' + (isOpen ? "open" : "") + '><summary><span class="mi-thinking-spinner ' +
      (complete ? "is-complete" : "") + '"></span><strong>Thinking</strong><span class="mi-thinking-caption">' +
      (complete ? "Complete" : esc(task.stage_title || "Considering your message")) + '</span><i class="ph ph-caret-down"></i></summary><div class="mi-chat-thinking-body">' +
      (streamEvent ? esc(streamEvent.message || "") : (complete ? "Reviewed your message and the relevant conversation context." : "Reviewing your message and relevant conversation context.")) +
      '</div></details>';
  }
  if (task.thoughts_text) {
    const isOpen = disclosureIsOpen(task.id, "thoughts", false);
    html += '<details class="mi-chat-thoughts" data-disclosure="thoughts" data-task-id="' + esc(task.id) + '" ' + (isOpen ? "open" : "") + '><summary><span class="mi-thoughts-symbol"><i class="ph ph-sparkle"></i></span><strong>Thoughts</strong><i class="ph ph-caret-down"></i></summary><div class="mi-chat-thoughts-body">' +
      esc(task.thoughts_text) + '</div></details>';
  }
  if (task.status === "chat_responding") {
    html += '<div class="mi-chat-live-answer"><span class="mi-thinking-spinner"></span><span>Writing response…</span></div>';
  }
  if (task.status === "failed") html += '<div class="mi-chat-failure">' + esc(task.error || "Motionit could not complete the response.") + '</div>';
  else if (task.status === "cancelled") html += '<div class="mi-chat-failure">Response cancelled.</div>';
  html += '</article>';
  return html;
}
function renderMessageActions(message) {
  if (!["completed","failed","cancelled"].includes(message.task_status || "completed")) return "";
  return '<div class="mi-message-actions"><button type="button" data-action="like" data-id="' + esc(message.task_id) +
    '" class="' + (message.liked ? 'is-active' : '') + '" aria-label="Like response" title="Like"><i class="ph ph-thumbs-up"></i></button>' +
    '<button type="button" class="mi-share-action" data-action="share" data-id="' + esc(message.task_id) +
    '" aria-label="Share response" title="Share"><i class="ph ph-share-network"></i></button></div>';
}
function formatChatMessage(value) {
  let source = esc(value || "").replace(/\r\n?/g,"\n");
  const codeBlocks = [];
  source = source.replace(/```([\s\S]*?)```/g,(_,code) => {
    const index=codeBlocks.length;
    codeBlocks.push('<pre><code>'+code.replace(/^\n|\n$/g,"")+'</code></pre>');
    return "\u0000CODE"+index+"\u0000";
  });
  source = source.replace(/`([^`\n]+)`/g,"<code>$1</code>")
    .replace(/\*\*([^*\n]+)\*\*/g,"<strong>$1</strong>")
    .replace(/(^|[^*])\*([^*\n]+)\*(?!\*)/g,"$1<em>$2</em>");
  const blocks=source.split(/\n{2,}/).map(block => {
    const lines=block.split("\n");
    if(lines.every(line=>/^\s*[-*]\s+/.test(line))) {
      return "<ul>"+lines.map(line=>"<li>"+line.replace(/^\s*[-*]\s+/,"")+"</li>").join("")+"</ul>";
    }
    if(lines.every(line=>/^\s*\d+[.)]\s+/.test(line))) {
      return "<ol>"+lines.map(line=>"<li>"+line.replace(/^\s*\d+[.)]\s+/,"")+"</li>").join("")+"</ol>";
    }
    if(/^#{1,3}\s/.test(block)) {
      const level=(block.match(/^#+/)[0].length);
      return "<h"+level+">"+block.replace(/^#{1,3}\s/,"").replace(/\n/g,"<br>")+"</h"+level+">";
    }
    return "<p>"+block.replace(/\n/g,"<br>")+"</p>";
  }).join("");
  return blocks.replace(/\u0000CODE(\d+)\u0000/g,(_,i)=>codeBlocks[Number(i)] || "");
}
function renderChat(task) {
  activateChat(task.prompt || currentPrompt);
  currentConversationId = task.conversation_id || currentConversationId;
  const title = task.project_title || (task.plan && task.plan.title) || "New chat";
  setText("motionit-project-title", title);
  setText("motionit-chat-status", statusText[task.status] || task.status || "Ready");
  const kicker = document.querySelector(".mi-chat-project-kicker");
  if (kicker) kicker.textContent = task.intent === "production" ? "VIDEO PROJECT" : "CONVERSATION";
  const newButton = $("motionit-new-task");
  if (newButton) newButton.innerHTML = '<i class="ph ph-plus"></i> New chat';
  setSendButtonState(task);
  const root = $("motionit-messages");
  if (!root) return;
  const messages = task.conversation_messages || [];
  let html = "";
  let activityInserted=false;
  if (messages.length) {
    messages.forEach(message => {
      const isUser = message.role === "user";
      if (!isUser && task.intent === "chat" && message.task_id === task.id && !activityInserted) {
        html += renderChatActivity(task);
        activityInserted=true;
      }
      let attached = [];
      try { attached = JSON.parse(message.attachments_json || "[]"); } catch (_) {}
      html += '<article class="mi-chat-message ' + (isUser ? "mi-chat-user" : "mi-chat-assistant") + '">' +
        '<div class="mi-chat-avatar">' + (isUser ? "YOU" : '<i class="ph ph-sparkle"></i>') + '</div>' +
        '<div class="mi-chat-message-body"><div class="mi-chat-author">' + (isUser ? "You" : "Motionit") + '</div>' +
        formatChatMessage(message.content || "") +
        (attached.length ? '<small class="mi-chat-attachments"><i class="ph ph-paperclip"></i> ' +
          esc(attached.map(x => x.filename).join(" · ")) + '</small>' : '') +
        (!isUser && message.task_intent === "chat" ? renderMessageActions(message) : '') + '</div></article>';
    });
  } else {
    const attachmentsText = (task.attachments || []).map(x => x.filename).join(" · ");
    html = '<article class="mi-chat-message mi-chat-user"><div class="mi-chat-avatar">YOU</div><div class="mi-chat-message-body"><div class="mi-chat-author">You</div><p>' +
      esc(task.prompt || currentPrompt) + '</p>' + (attachmentsText ? '<small class="mi-chat-attachments"><i class="ph ph-paperclip"></i> ' + esc(attachmentsText) + '</small>' : '') +
      '</div></article>';
    (task.events || []).forEach(event => {
      if (["status","stage","stream","request","thoughts","answer"].includes(event.kind) || event.kind === "revision") return;
      html += '<article class="mi-chat-message mi-chat-assistant"><div class="mi-chat-avatar"><i class="ph ph-sparkle"></i></div><div class="mi-chat-message-body"><div class="mi-chat-author">Motionit</div><p>' +
        esc(event.message || event.title || "") + '</p></div></article>';
    });
  }
  if ((task.intent === "chat" || task.intent === "auto") && !activityInserted) html += renderChatActivity(task);
  else if (task.intent !== "chat" && task.intent !== "auto" && !["completed","failed","cancelled","awaiting_approval"].includes(task.status)) {
    const live = task.stage_title || statusText[task.status] || "Motionit is working";
    html += '<div class="mi-chat-live"><span class="mi-thinking-dot" aria-hidden="true"></span><span>' + esc(live) + '</span><i></i><i></i><i></i></div>';
  }
  const wasNearBottom = root.scrollHeight - root.clientHeight - root.scrollTop < 130;
  rememberDisclosureState(root);
  root.innerHTML = html;
  if (wasNearBottom) root.scrollTop = root.scrollHeight;
}

const callApi = async (path, options = {}) => {
  const headers = { ...(options.headers || {}) };
  if (typeof token !== "undefined" && token) headers.Authorization = "Bearer " + token;
  if (options.body !== undefined && !(options.body instanceof FormData)) headers["Content-Type"] = "application/json";
  const response = await fetch(path, { ...options, headers, credentials: "same-origin" });
  const data = await response.json().catch(() => ({ detail: "Invalid server response." }));
  if (!response.ok) throw new Error(data.detail || ("Request failed (" + response.status + ")."));
  return data;
};
const esc = value => String(value == null ? "" : value).replace(/[&<>"']/g, c => ({
  "&":"&amp;", "<":"&lt;", ">":"&gt;", '"':"&quot;", "'":"&#39;"
}[c]));
const setText = (id, value) => { const node = $(id); if (node) node.textContent = value; };
const selectedSkillIds = () => skills.filter(x => x.enabled).map(x => x.id)
  .concat(builtins.filter(x => x.selected).map(x => x.id));

function clearAttachments() {
  attachments.forEach(x => { try { URL.revokeObjectURL(x.url); } catch (_) {} });
  attachments = [];
  renderAttachments();
}
function renderAttachments() {
  const root = $("motionit-attachment-chips");
  if (!root) return;
  root.innerHTML = attachments.map((item, index) => {
    let preview = "";
    if (item.file.type.startsWith("image/")) preview = '<img src="' + item.url + '" alt="">';
    else if (item.file.type.startsWith("video/")) preview = '<video src="' + item.url + '" muted playsinline></video>';
    else preview = '<div class="mi-filetype">AUDIO</div>';
    return '<div class="mi-attachment-chip">' + preview +
      '<button class="mi-attachment-remove" type="button" data-action="remove-file" data-index="' + index +
      '" aria-label="Remove ' + esc(item.file.name) + '">×</button></div>';
  }).join("");
  setText("motionit-count", attachments.length + " / 20");
}
function addAttachments(files) {
  const incoming = Array.from(files || []);
  if (attachments.length + incoming.length > 20) {
    setText("motionit-error", "Motionit accepts no more than 20 image/video attachments. Remove an item or select fewer files.");
    return;
  }
  incoming.forEach(file => {
    if (!file.type.startsWith("image/") && !file.type.startsWith("video/") && !file.type.startsWith("audio/")) {
      setText("motionit-error", "Attach image, video or audio files.");
      return;
    }
    attachments.push({ file, url: URL.createObjectURL(file) });
  });
  renderAttachments();
  setText("motionit-error", "");
}

function updateSkillList() {
  mentionItems = [];
  // Keyboard @ suggestions are reserved for user-connected MCP plugins.
  skills.filter(s => s.enabled).forEach(s => mentionItems.push({ id:s.id, name:s.name, enabled:true, builtin:false }));
  const root = $("motionit-skills-list");
  const html = [];
  builtins.forEach(s => {
    html.push('<div class="mi-skill-row"><div class="mi-skill-copy"><strong>' + esc(s.name) +
      '</strong><small>' + esc(s.description || "Built-in production skill") + '</small></div>' +
      '<input class="mi-toggle" type="checkbox" data-action="toggle-builtin" data-id="' + esc(s.id) +
      '" ' + (s.selected ? "checked" : "") + ' aria-label="Enable ' + esc(s.name) + '"></div>');
  });
  skills.forEach(s => {
    html.push('<div class="mi-skill-row"><div class="mi-skill-copy"><strong>' + esc(s.name) +
      '</strong><small>' + esc(s.endpoint) + ' · ' + (s.tools || []).length + ' tool(s)</small></div>' +
      '<input class="mi-toggle" type="checkbox" data-action="toggle-skill" data-id="' + esc(s.id) +
      '" ' + (s.enabled ? "checked" : "") + ' aria-label="Enable ' + esc(s.name) + '">' +
      '<button class="mi-icon-btn" type="button" data-action="delete-skill" data-id="' + esc(s.id) +
      '" title="Remove MCP skill"><i class="ph ph-trash"></i></button></div>');
  });
  root.innerHTML = html.join("") || '<div class="mi-empty">No skills connected.</div>';
}
async function loadSkills() {
  const result = await callApi("/api/motionit/skills");
  builtins = (result.builtins || []).map(s => ({
    ...s, selected: ["kokoro-tts", "free-imagegen"].includes(s.id)
  }));
  skills = result.skills || [];
  updateSkillList();
}
async function loadSettings() {
  settings = await callApi("/api/motionit/settings");
  $("motionit-config-banner").hidden = !!settings.configured;
  setText("motionit-model-name", settings.model || "agnes-2.5-flash");
  if (!settings.configured) {
    $("motionit-settings").hidden = false;
    setText("motionit-settings-message", "Agnes AI is not configured. Add AGNES_API_KEY to the Modal secret video-hear-secrets.");
  }
}
async function initWorkspace() {
  // Establish the guest cookie first; parallel requests before this call can create different guests.
  await callApi("/api/motionit/session");
  await Promise.all([loadSkills(), loadSettings()]);
  buildChatSidebar();
  await Promise.all([loadHistory(),loadConversations()]);
}

function showTray(force) {
  const tray = $("motionit-tray");
  const open = typeof force === "boolean" ? force : tray.hidden;
  tray.hidden = !open;
  $("motionit-tray-toggle").classList.toggle("active", open);
  if (open) loadSkills().catch(error => setText("motionit-skill-message", error.message));
}
function updateMentions() {
  const input = $("motionit-input");
  const menu = $("motionit-mention-menu");
  const before = input.value.slice(0, input.selectionStart || 0);
  const match = before.match(/(?:^|\s)@([^\s@]*)$/);
  if (!match) { menu.hidden = true; return; }
  const term = match[1].toLowerCase();
  const matches = mentionItems.filter(x =>
    x.name.toLowerCase().includes(term) || x.id.toLowerCase().includes(term)
  ).slice(0, 7);
  if (!matches.length) { menu.hidden = true; return; }
  menu.innerHTML = matches.map(x => '<button type="button" data-action="mention" data-id="' + esc(x.id) +
    '">@' + esc(x.name) + (x.enabled ? " · enabled" : " · off") + '</button>').join("");
  menu.hidden = false;
}
function insertMention(id) {
  const input = $("motionit-input");
  const before = input.value.slice(0, input.selectionStart || 0);
  const after = input.value.slice(input.selectionStart || 0);
  const clean = before.replace(/(?:^|\s)@[^\s@]*$/, "");
  const item = mentionItems.find(x => x.id === id);
  const text = "@" + (item ? item.name.replace(/\s+/g, "-") : id) + " ";
  input.value = clean + text + after;
  input.focus();
  input.selectionStart = input.selectionEnd = (clean + text).length;
  $("motionit-mention-menu").hidden = true;
}
function toggleBuiltin(id, value) {
  const item = builtins.find(x => x.id === id);
  if (item) item.selected = value;
  updateSkillList();
}
async function toggleSkill(id, value) {
  try {
    await callApi("/api/motionit/skills/" + encodeURIComponent(id) + "/toggle", {
      method: "POST", body: JSON.stringify({ enabled: value })
    });
    const item = skills.find(x => x.id === id);
    if (item) item.enabled = value;
    updateSkillList();
  } catch (error) { setText("motionit-error", error.message); }
}
async function deleteSkill(id) {
  if (!confirm("Remove this custom MCP skill?")) return;
  try {
    await callApi("/api/motionit/skills/" + encodeURIComponent(id), { method: "DELETE" });
    skills = skills.filter(x => x.id !== id);
    updateSkillList();
  } catch (error) { setText("motionit-error", error.message); }
}
async function addSkill() {
  const name = $("motionit-skill-name").value.trim();
  const endpoint = $("motionit-skill-endpoint").value.trim();
  const tokenValue = $("motionit-skill-token").value.trim();
  if (!name || !endpoint) { setText("motionit-skill-message", "Enter a skill name and HTTPS MCP endpoint."); return; }
  const button = $("motionit-add-skill");
  button.disabled = true; button.textContent = "Connecting…";
  try {
    const result = await callApi("/api/motionit/skills", {
      method: "POST", body: JSON.stringify({ name, endpoint, token: tokenValue })
    });
    skills.push(result.skill);
    $("motionit-skill-name").value = "";
    $("motionit-skill-endpoint").value = "";
    $("motionit-skill-token").value = "";
    setText("motionit-skill-message", "MCP connected. Switch it on to make its tools available to Motionit.");
    updateSkillList();
  } catch (error) { setText("motionit-skill-message", error.message); }
  finally { button.disabled = false; button.textContent = "Connect MCP"; }
}
window.motionitAddSkill = addSkill;

function setPane(name) {
  if (typeof switchTab === "function") switchTab(name);
  document.querySelectorAll(".mi-nav button[data-mi-tab]").forEach(button =>
    button.classList.toggle("active", button.dataset.miTab === name)
  );
  document.body.classList.toggle("motionit-claude-mode",name==="motionit");
  if (name === "jobs") loadHistory();
}
window.motionitNavigate = setPane;
window.motionitOpenSettings = () => { $("motionit-settings").hidden = !$("motionit-settings").hidden; };

async function saveModelKey() {
  try {
    const status = await callApi("/api/motionit/settings");
    settings.configured = true;
    setText("motionit-settings-message", status.configured
      ? "Agnes AI is connected · " + status.model + "."
      : "Agnes AI is not configured. Add AGNES_API_KEY to the Modal secret video-hear-secrets.");
  } catch (error) { setText("motionit-settings-message", error.message); }
}
window.motionitSaveModelKey = saveModelKey;

function renderEventRows(events, limit = 20) {
  const rows = (events || []).filter(event => event.kind !== "stream").slice(-limit);
  if (!rows.length) return '<p class="mi-stage-empty">Activity will appear here as Motionit progresses.</p>';
  return '<ol class="mi-stage-events">' + rows.map((event, index) => {
    const stamp = event.created_at ? new Date(Number(event.created_at) * 1000).toLocaleTimeString([], {hour:"2-digit",minute:"2-digit"}) : "";
    return '<li><span class="mi-stage-event-mark">' + (index + 1).toString().padStart(2,"0") +
      '</span><div><strong>' + esc(event.title || "Update") + '</strong><p>' + esc(event.message || "") +
      '</p></div><time>' + esc(stamp) + '</time></li>';
  }).join("") + '</ol>';
}
function renderAssessment(raw) {
  if (!raw) return '<p>Motionit completed its initial assessment.</p>';
  let data = null;
  try { data = JSON.parse(raw); } catch (_) {}
  if (!data || typeof data !== "object") return '<p>' + esc(raw) + '</p>';
  const parts = [];
  if (data.assessment) parts.push('<p class="mi-assessment-lead">' + esc(data.assessment) + '</p>');
  if (data.creative_intent) parts.push('<div class="mi-assessment-block"><strong>Creative intent</strong><p>' + esc(data.creative_intent) + '</p></div>');
  if (Array.isArray(data.constraints) && data.constraints.length) {
    parts.push('<div class="mi-assessment-block"><strong>Brief constraints</strong><ul>' + data.constraints.slice(0,10).map(x => '<li>' + esc(x) + '</li>').join("") + '</ul></div>');
  }
  if (Array.isArray(data.reference_observations) && data.reference_observations.length) {
    parts.push('<div class="mi-assessment-block"><strong>Reference observations</strong><ul>' + data.reference_observations.slice(0,12).map(x => '<li>' + esc(x) + '</li>').join("") + '</ul></div>');
  }
  return parts.join("") || '<p>' + esc(raw) + '</p>';
}
function renderWaiting(task) {
  const events = task.events || [];
  const isThinking = task.status === "thinking";
  const isPlanning = ["planning","revision"].includes(task.status);
  const stageTitle = isThinking ? "Thinking" : (isPlanning ? "Planning" : "Preparing your request");
  const stageCopy = isThinking
    ? "Motionit is examining your brief and references, checking the creative constraints, and identifying the information needed for a coherent video plan."
    : (isPlanning
      ? "The initial assessment is complete. Motionit is translating the brief into a structured creative direction, scene sequence, motion language and production checklist."
      : "Your request and attachments are being validated before model work begins.");
  const streamEvent = [...events].reverse().find(event => event.kind === "stream");
  const thoughts = task.reference_summary || "";
  let html = '<section class="mi-ai-flow">';
  if (isPlanning) {
    html += '<article class="mi-ai-stage mi-ai-stage-complete"><div class="mi-ai-stage-head"><span class="mi-ai-stage-index">01</span><div><span class="mi-ai-kicker">Completed assessment</span><h2>Thoughts</h2><p>Reference review and brief assessment are complete.</p></div><span class="mi-ai-stage-state">Complete <i class="ph ph-check-circle"></i></span></div>' +
      '<details class="mi-ai-disclosure"><summary>View the assessment summary <i class="ph ph-caret-down"></i></summary><div class="mi-ai-disclosure-body">' +
      (thoughts ? renderAssessment(thoughts) : '<p>Motionit completed its initial assessment.</p>') +
      '</div></details></article>';
  }
  html += '<article class="mi-ai-stage mi-ai-stage-active"><div class="mi-ai-stage-head"><span class="mi-ai-stage-index">' +
    (isPlanning ? "02" : "01") + '</span><div><span class="mi-ai-kicker">' +
    (isThinking ? "Model activity" : (isPlanning ? "Creative development" : "Request intake")) +
    '</span><h2>' + stageTitle + '</h2><p>' + esc(stageCopy) + '</p></div><span class="mi-ai-pulse"><i></i> In progress</span></div>' +
    '<details class="mi-ai-disclosure" open><summary>' +
    (isThinking ? "Show thinking activity" : "Show planning activity") +
    ' <i class="ph ph-caret-down"></i></summary><div class="mi-ai-disclosure-body">';
  if (streamEvent) {
    const streamLabel = isThinking ? "Live model-generated assessment summary" : "Latest model-generated planning summary";
    html += '<div class="mi-ai-live-summary"><span class="mi-ai-live-label">' + streamLabel + '</span><p>' +
      esc(streamEvent.message || "") + '</p></div>';
  } else {
    html += '<div class="mi-ai-live-summary"><span class="mi-ai-live-label">Current activity</span><p>' +
      esc(task.stage_title || stageTitle) + '. Motionit is processing the current step and will update this panel as new progress is available.</p></div>';
  }
  html += renderEventRows(events, 20) + '</div></details></article></section>';
  return html;
}
function renderPlan(task) {
  const p = task.plan || {};
  const scenes = p.scenes || [];
  const stages = p.stages || [];
  const html = [];
  html.push('<article class="mi-plan-card"><div class="mi-plan-top"><div class="mi-plan-eyebrow"><i class="ph ph-sparkle"></i> YOUR PRODUCTION PLAN · READY FOR REVIEW</div><h2>' +
    esc(p.title || "Production plan") + '</h2><p>' + esc(p.planning_summary || "The plan is ready for your review.") +
    '</p><div class="mi-plan-meta"><span>' + esc(p.aspect_ratio || "16:9") + '</span><span>' +
    Number(p.duration_seconds || 20) + 's</span><span>' + scenes.length + ' scenes</span><span>' +
    Number(p.fps || 30) + ' FPS</span></div></div><div class="mi-plan-body"><h3>Creative direction</h3><div class="mi-plan-direction">' +
    esc(p.creative_direction || p.concept || "") + '</div><h3>Storyboard</h3><div class="mi-scene-list">');
  scenes.forEach((scene, index) => {
    html.push('<div class="mi-scene"><span class="mi-scene-number">' + String(index + 1).padStart(2, "0") +
      '</span><div><strong>' + esc(scene.title || ("Scene " + (index + 1))) + '</strong><p>' +
      esc(scene.visual || scene.motion || scene.text || "") + '</p></div><time>' +
      Number(scene.duration_seconds || 0) + 's</time></div>');
  });
  html.push('</div><h3>Production checklist</h3><div class="mi-checklist">');
  stages.forEach(stage => {
    html.push('<div class="mi-check-stage"><strong>' + esc(stage.title || "Production stage") + '</strong><ul>');
    (stage.tasks || []).forEach(item => html.push('<li>' + esc(item) + '</li>'));
    html.push('</ul></div>');
  });
  html.push('</div><div class="mi-plan-direction" style="margin-top:15px"><b>Sound design:</b> ' +
    esc(p.soundtrack_direction || "Original soundtrack") +
    (p.voiceover_script ? '<br><b>Voiceover:</b> included in this production plan.' : "") +
    '</div></div><div class="mi-plan-actions"><button class="mi-approve" type="button" data-action="approve" data-id="' +
    esc(task.id) + '"><i class="ph ph-play"></i> Approve &amp; produce</button><button class="mi-cancel" type="button" data-action="cancel" data-id="' +
    esc(task.id) + '"><i class="ph ph-x"></i> Cancel</button></div><div class="mi-revise"><label for="motionit-revision">Tell Motionit what to change</label><div class="row"><input id="motionit-revision" maxlength="4000" placeholder="Describe a different direction or adjust this plan…"><button type="button" data-action="revise" data-id="' +
    esc(task.id) + '"><i class="ph ph-arrow-right"></i> Update plan</button></div></div></article>');
  return html.join("");
}
function renderProduction(task) {
  const stages = task.plan && task.plan.stages ? task.plan.stages : [];
  const currentStage = task.stage || "";
  const stageCodes = ["asset_preparation","parallel_production","html_gsap","rendering","quality_check","completed"];
  const stageIndex = Math.max(0, stageCodes.indexOf(currentStage));
  const progress = Number(task.progress || 0);
  const html = [];
  html.push('<article class="mi-run-card"><div class="mi-run-head"><div class="mi-stage-kicker">' +
    (task.status === "completed" ? "Finished production" : "Current production stage") +
    '</div><h2>' + esc(task.stage_title || statusText[task.status] || "Working") +
    '</h2><div class="mi-run-progress"><i style="width:' + Math.max(0, Math.min(100, progress)) +
    '%"></i></div></div><div class="mi-run-body"><div class="mi-run-stages">');
  stages.forEach((stage, index) => {
    const done = task.status === "completed" || (progress >= ((index + 1) / Math.max(stages.length, 1)) * 100);
    const active = !done && index === Math.min(stageIndex, stages.length - 1);
    html.push('<div class="mi-run-stage ' + (done ? "done" : "") + ' ' + (active ? "current" : "") +
      '"><span class="mi-stage-mark">' + (done ? "✓" : (active ? "•" : String(index + 1))) +
      '</span><div><strong>' + esc(stage.title || ("Stage " + (index + 1))) + '</strong><p>' +
      (stage.tasks || []).map(esc).join(" · ") + '</p></div></div>');
  });
  html.push('</div><div class="mi-submessages"><h3>Production activity</h3>');
  const events = task.events || [];
  if (!events.length) html.push('<div class="mi-activity-empty">Preparing the first production steps…</div>');
  events.forEach((event, index) => {
    const kind = String(event.kind || "activity").toLowerCase();
    const progressValue = Math.max(0, Math.min(100, Number(event.progress || 0)));
    const stamp = event.created_at ? new Date(Number(event.created_at) * 1000).toLocaleTimeString([], {hour:"2-digit",minute:"2-digit",second:"2-digit"}) : "";
    html.push('<article class="mi-activity-item mi-activity-' + esc(kind) + '"><span class="mi-activity-marker">' +
      (kind === "error" ? "!" : (kind === "complete" ? "✓" : String(index + 1).padStart(2,"0"))) +
      '</span><div class="mi-activity-copy"><div class="mi-activity-meta"><span>' + esc(kind.replace(/_/g," ")) +
      '</span><time>' + esc(stamp) + '</time></div><strong>' + esc(event.title || "Production update") +
      '</strong><p>' + esc(event.message || "") + '</p><div class="mi-activity-progress"><i style="width:' +
      progressValue + '%"></i></div></div><span class="mi-activity-percent">' + Math.round(progressValue) + '%</span></article>');
  });
  html.push('</div></div>');
  if (task.status === "running" || task.status === "queued") {
    html.push('<div class="mi-plan-actions"><button class="mi-cancel" type="button" data-action="cancel" data-id="' +
      esc(task.id) + '">Cancel production</button></div>');
  }
  html.push('</article>');
  return html.join("");
}
const statusText = {
  queued_plan:"Preparing request",checking_attachments:"Checking references",thinking:"Thinking",planning:"Planning",
  revision:"Updating the plan",chat_responding:"Writing response",chat_thoughts:"Thoughts",
  awaiting_approval:"Plan ready",queued:"Approved · queued",running:"Producing",
  completed:"Completed",cancelled:"Cancelled",failed:"Failed"
};
function renderTask(task) {
  activeTask = task;
  renderChat(task);
  const root = $("motionit-status-zone");
  if (!root) return;
  let markup = "";
  if (task.intent === "chat" || task.intent === "auto") markup = "";
  else if (["queued_plan","checking_attachments","thinking","planning","revision"].includes(task.status)) markup = renderWaiting(task);
  else if (task.status === "awaiting_approval") markup = renderPlan(task);
  else if (["queued","running","completed"].includes(task.status)) markup = renderProduction(task);
  else if (task.status === "cancelled") markup = '<div class="mi-empty">Task cancelled. Your next request can start below.</div>';
  else if (task.status === "failed") markup = '<div class="mi-error">' + esc(task.error || "Motionit could not complete this task.") + '</div>';
  if (task.intent === "production" && !task.download_available && ["failed","cancelled"].includes(task.status)) {
    markup += '<div class="mi-task-feedback"><span>Was this useful?</span>' + renderMessageActions({task_id:task.id,task_status:task.status,liked:task.liked}) + '</div>';
  }
  root.innerHTML = markup;
  const result = $("motionit-result");
  if (task.download_available) {
    result.hidden = false;
    let cursor = 0;
    const sceneTimeline = ((task.plan && task.plan.scenes) || []).map((scene, index) => {
      const start = cursor;
      const duration = Math.max(0.5, Number(scene.duration_seconds || 3));
      cursor += duration;
      return '<button class="mi-timeline-scene" type="button" data-action="seek" data-seek="' + start +
        '" title="' + esc(scene.title || ("Scene " + (index + 1))) + '"><span>' + String(index + 1).padStart(2,"0") +
        '</span><b>' + esc(scene.title || ("Scene " + (index + 1))) + '</b></button>';
    }).join("");
    result.innerHTML = '<div class="mi-editor-top"><span>EDITABLE CUT</span><span>' +
      esc((task.plan && task.plan.aspect_ratio) || "16:9") + ' · ' +
      Number((task.plan && task.plan.duration_seconds) || 0) + 's</span></div>' +
      '<div class="mi-preview-wrap"><video id="motionit-preview" controls playsinline preload="metadata" src="' + esc(task.download_url) + '"></video><canvas id="motionit-annotation" aria-label="Draw on the current video frame"></canvas></div>' +
      '<div class="mi-annotate-row"><button id="motionit-annotate" type="button" data-action="annotate">Draw on frame</button><span class="small">Mark a frame, then describe the change below.</span></div>' +
      '<div class="mi-editor-controls"><span class="small">Timeline</span><input id="motionit-scrub" type="range" min="0" max="1000" value="0" aria-label="Scrub video timeline">' +
      '<span id="motionit-timecode" class="small">00:00</span></div>' +
      '<div class="mi-timeline-lanes"><div class="mi-lane-label">SCENES</div><div class="mi-timeline-track">' +
      (sceneTimeline || '<span class="small">Scene timing unavailable</span>') + '</div></div>' +
      '<div class="mi-result-actions"><span class="small">MP4 · ' + esc(task.output_name || "motionit.mp4") +
      '</span><div class="mi-export-actions"><a class="mi-approve" href="' + esc(task.download_url) +
      '" download="motionit.mp4">Export MP4</a><a class="mi-export-project" href="/api/motionit/tasks/' +
      esc(task.id) + '/project">Editable project</a></div></div>' +
      (task.status === "completed" || task.status === "failed" ?
      '<div class="mi-edit-dock"><div><strong>Keep editing with Motionit</strong><span>Continue this project. Motionit keeps the same project and saves each finished version.</span></div>' +
      '<textarea id="motionit-edit-input" maxlength="4000" placeholder="Make the opening faster, change the typography, replace the music…"></textarea>' +
      '<button type="button" class="mi-approve" data-action="edit" data-id="' + esc(task.id) + '">Apply edit</button></div>' :
      '<div class="mi-edit-dock"><strong>Motionit is updating this project</strong><span>Your previous finished cut remains available while the next version is being produced.</span></div>');
    if (task.status === "completed") {
      result.innerHTML += '<div class="mi-task-feedback"><span>Was this useful?</span>' +
        renderMessageActions({task_id:task.id,task_status:task.status,liked:task.liked}) + '</div>';
    }
    const video = $("motionit-preview"), scrub = $("motionit-scrub"), timecode = $("motionit-timecode");
    annotateMode = false; annotationDirty = false;
    setupFrameAnnotation();
    if (video && scrub) {
      const updateScrub = () => {
        if (video.duration) scrub.value = String(Math.round(video.currentTime / video.duration * 1000));
        if (timecode) timecode.textContent = new Date((video.currentTime || 0) * 1000).toISOString().slice(14,19);
      };
      scrub.addEventListener("input", () => { if (video.duration) video.currentTime = Number(scrub.value) / 1000 * video.duration; });
      video.addEventListener("timeupdate", updateScrub);
      video.addEventListener("loadedmetadata", updateScrub);
    }
  } else { result.hidden = true; result.innerHTML = ""; }
  if (task.status !== "failed" && task.status !== "cancelled") setText("motionit-error", "");
  setSendButtonState(task);
  if (["completed","cancelled","failed"].includes(task.status)) stopPolling();
  else startPolling(task.id);
}
async function pollOnce(id) {
  const previousStatus=activeTask && activeTask.status;
  const task = await callApi("/api/motionit/tasks/" + encodeURIComponent(id));
  renderTask(task);
  if (previousStatus!==task.status && ["completed","failed","cancelled"].includes(task.status)) {
    await loadConversations();
  }
}
function startPolling(id) {
  if (pollTimer) clearTimeout(pollTimer);
  const schedule = () => {
    if (!activeTask || activeTask.id !== id || ["completed","cancelled","failed"].includes(activeTask.status)) return;
    pollTimer = setTimeout(async () => {
      try { await pollOnce(id); }
      catch (error) { setText("motionit-error", error.message); schedule(); }
    }, 650);
  };
  schedule();
}
function stopPolling() { if (pollTimer) clearTimeout(pollTimer); pollTimer = null; }

async function submitTask() {
  const prompt = $("motionit-input").value.trim();
  if (!prompt) { setText("motionit-error", "Write a message for Motionit."); return; }
  if (!settings || !settings.configured) {
    $("motionit-settings").hidden = false;
    setText("motionit-settings-message", "Agnes AI is not configured on the server. Add AGNES_API_KEY to the Modal secret video-hear-secrets.");
    return;
  }
  if (taskIsActive()) {
    setText("motionit-error", "Motionit is already processing this request. Stop it before starting another.");
    return;
  }
  submittingTask = true;
  setSendButtonState(null);
  setText("motionit-error", "");
  currentPrompt = prompt;
  currentAttachments = attachments.map(x => x.file.name);
  activateChat(prompt);
  $("motionit-messages").innerHTML = '<article class="mi-chat-message mi-chat-user"><div class="mi-chat-avatar">YOU</div><div class="mi-chat-message-body"><div class="mi-chat-author">You</div><p>' + esc(prompt) + '</p></div></article><details class="mi-chat-thinking" open><summary><span class="mi-thinking-spinner"></span><strong>Thinking</strong><span class="mi-thinking-caption">Understanding your request</span></summary><div class="mi-chat-thinking-body">Motionit is checking whether you need a conversational answer or a video production task.</div></details>';
  const body = new FormData();
  body.append("prompt", prompt);
  body.append("enabled_skills", JSON.stringify(selectedSkillIds()));
  if (currentConversationId) body.append("conversation_id", currentConversationId);
  attachments.forEach(item => body.append("files", item.file, item.file.name));
  try {
    const result = await callApi("/api/motionit/tasks", { method:"POST", body });
    currentConversationId = result.conversation_id || currentConversationId;
    $("motionit-input").value = "";
    clearAttachments();
    const task = await callApi("/api/motionit/tasks/" + encodeURIComponent(result.task_id));
    renderTask(task);
    await loadHistory(); await loadConversations();
  } catch (error) {
    setText("motionit-error", error.message);
    const root = $("motionit-messages");
    if (root) root.innerHTML += '<article class="mi-chat-message mi-chat-assistant is-error"><div class="mi-chat-avatar">AI</div><div class="mi-chat-message-body"><strong>Request could not start</strong><p>' + esc(error.message) + '</p></div></article>';
  }
  finally {
    submittingTask = false;
    setSendButtonState(activeTask);
  }
}
async function approveTask(id) {
  try {
    await callApi("/api/motionit/tasks/" + encodeURIComponent(id) + "/approve", { method:"POST", body:"{}" });
    await pollOnce(id); await loadHistory();
  } catch (error) { setText("motionit-error", error.message); }
}
async function reviseTask(id) {
  const input = $("motionit-revision");
  const message = input ? input.value.trim() : "";
  if (!message) return;
  const button = input.parentElement.querySelector("button");
  button.disabled = true; button.textContent = "Updating…";
  try {
    await callApi("/api/motionit/tasks/" + encodeURIComponent(id) + "/revise", {
      method:"POST", body:JSON.stringify({ message })
    });
    await pollOnce(id);
  } catch (error) { setText("motionit-error", error.message); }
  finally { button.disabled = false; button.textContent = "Update plan"; }
}
async function cancelTask(id, askFirst = true) {
  if (askFirst && !confirm("Cancel this Motionit task? Planning or production will stop.")) return;
  try {
    await callApi("/api/motionit/tasks/" + encodeURIComponent(id) + "/cancel", { method:"POST", body:"{}" });
    stopPolling(); await pollOnce(id);
  } catch (error) { setText("motionit-error", error.message); }
}
function setupFrameAnnotation() {
  const video = $("motionit-preview"), canvas = $("motionit-annotation");
  if (!video || !canvas) return;
  const resize = () => {
    const rect = video.getBoundingClientRect();
    const snapshot = annotationDirty ? canvas.toDataURL("image/png") : null;
    canvas.width = Math.max(1, Math.round(rect.width));
    canvas.height = Math.max(1, Math.round(rect.height));
    if (snapshot) {
      const image = new Image();
      image.onload = () => canvas.getContext("2d").drawImage(image, 0, 0, canvas.width, canvas.height);
      image.src = snapshot;
    }
  };
  video.addEventListener("loadedmetadata", resize);
  if (video.readyState >= 1) resize();
  canvas.addEventListener("pointerdown", event => {
    if (!annotateMode) return;
    canvas.setPointerCapture(event.pointerId);
    const rect = canvas.getBoundingClientRect(), ctx = canvas.getContext("2d");
    ctx.beginPath(); ctx.moveTo(event.clientX - rect.left, event.clientY - rect.top);
    ctx.strokeStyle = "#b8f3c9"; ctx.lineWidth = 4; ctx.lineCap = "round"; ctx.lineJoin = "round";
    canvas.dataset.drawing = "1"; annotationDirty = true;
  });
  canvas.addEventListener("pointermove", event => {
    if (!annotateMode || canvas.dataset.drawing !== "1") return;
    const rect = canvas.getBoundingClientRect(), ctx = canvas.getContext("2d");
    ctx.lineTo(event.clientX - rect.left, event.clientY - rect.top); ctx.stroke();
  });
  const stop = () => { canvas.dataset.drawing = "0"; };
  canvas.addEventListener("pointerup", stop);
  canvas.addEventListener("pointercancel", stop);
}
function toggleFrameAnnotation() {
  const canvas = $("motionit-annotation"), button = $("motionit-annotate"), video = $("motionit-preview");
  if (!canvas || !button) return;
  annotateMode = !annotateMode;
  if (annotateMode && video) video.pause();
  canvas.classList.toggle("active", annotateMode);
  button.classList.toggle("active", annotateMode);
  button.textContent = annotateMode ? "Finish drawing" : "Draw on frame";
}
async function editTask(id) {
  const input = $("motionit-edit-input");
  const message = input ? input.value.trim() : "";
  if (!message) { setText("motionit-error", "Describe the change you want Motionit to make."); return; }
  const button = document.querySelector('[data-action="edit"][data-id="' + id + '"]');
  if (button) { button.disabled = true; button.textContent = "Working…"; }
  try {
    const canvas = $("motionit-annotation");
    const annotation_data = annotationDirty && canvas ? canvas.toDataURL("image/png").split(",")[1] : "";
    const result = await callApi("/api/motionit/tasks/" + encodeURIComponent(id) + "/edit", {
      method:"POST", body:JSON.stringify({ message, annotation_data })
    });
    stopPolling();
    const task = await callApi("/api/motionit/tasks/" + encodeURIComponent(result.task_id));
    renderTask(task);
    await loadHistory();
  } catch (error) { setText("motionit-error", error.message); if (button) { button.disabled = false; button.textContent = "Apply edit"; } }
}
async function loadHistory() {
  try {
    const data = await callApi("/api/motionit/tasks");
    const root = $("motionit-history-list");
    if (!root) return;
    root.innerHTML = (data.tasks || []).map(task =>
      '<div class="mi-history-row"><div><strong>' + esc((task.plan && task.plan.title) || task.prompt.slice(0,70)) +
      '</strong><small>' + esc(statusText[task.status] || task.status) + ' · ' +
      new Date(task.created_at * 1000).toLocaleString() + '</small></div><button type="button" data-action="open-task" data-id="' +
      esc(task.id) + '">Open</button></div>'
    ).join("") || '<div class="mi-empty">Your production history will appear here.</div>';
  } catch (error) { setText("motionit-error", error.message); }
}
async function loadConversations() {
  const root=$("motionit-conversation-list");
  if (!root) return;
  try {
    const data=await callApi("/api/motionit/conversations");
    root.innerHTML=(data.conversations || []).map(item =>
      '<button type="button" class="mi-conversation-link ' + (item.id===currentConversationId ? 'active' : '') +
      '" data-action="open-conversation" data-id="' + esc(item.id) + '" data-task-id="' + esc(item.task_id) +
      '"><span>' + esc(item.title || "New chat") + '</span><small>' +
      new Date(Number(item.updated_at)*1000).toLocaleDateString() + '</small></button>'
    ).join("") || '<div class="mi-conversation-empty">Your conversations will appear here.</div>';
  } catch (_) { root.innerHTML='<div class="mi-conversation-empty">Conversation history is unavailable.</div>'; }
}
function buildChatSidebar() {
  const sidebar=$("appSidebar");
  const nav=sidebar && sidebar.querySelector(".mi-nav");
  if (!nav) return;
  const home=nav.querySelector('button[data-mi-tab="motionit"]');
  if (home && !home.dataset.chatReady) {
    home.dataset.chatReady="1";
    home.id="motionit-sidebar-new-chat";
    home.innerHTML='<i class="ph ph-square-pen"></i><span class="mi-nav-text">New chat</span>';
    home.addEventListener("click",event=>{event.preventDefault();startNewChat();});
  }
  if (!$("motionit-conversation-history")) {
    const block=document.createElement("section");
    block.id="motionit-conversation-history";
    block.className="mi-conversation-history";
    block.innerHTML='<div class="mi-conversation-heading">Recents</div><div id="motionit-conversation-list"><div class="mi-conversation-empty">Loading conversations…</div></div>';
    nav.after(block);
  }
}
async function openConversation(conversationId,taskId) {
  try {
    const task=await callApi("/api/motionit/tasks/"+encodeURIComponent(taskId));
    currentConversationId=conversationId || task.conversation_id || "";
    setPane("motionit");
    renderTask(task);
    loadConversations();
  } catch(error) { setText("motionit-error",error.message); }
}
async function openTask(id) {
  try {
    const task = await callApi("/api/motionit/tasks/" + encodeURIComponent(id));
    currentConversationId = task.conversation_id || "";
    setPane("motionit"); renderTask(task);
  } catch (error) { setText("motionit-error", error.message); }
}
function startNewChat() {
  stopPolling(); activeTask=null; currentConversationId=""; submittingTask=false;
  currentPrompt=""; currentAttachments=[]; setSendButtonState(null);
  const home=document.querySelector(".mi-home");
  if(home) home.classList.remove("mi-chat-mode");
  $("motionit-chat").hidden=true; $("motionit-messages").innerHTML="";
  $("motionit-status-zone").innerHTML=""; $("motionit-result").hidden=true;
  $("motionit-input").value="";
  setPane("motionit"); loadConversations(); $("motionit-input").focus();
}
async function setTaskReaction(id,button) {
  if(!id) return;
  const liked=!button.classList.contains("is-active");
  button.disabled=true;
  try {
    await callApi("/api/motionit/tasks/"+encodeURIComponent(id)+"/reaction",{
      method:"POST",body:JSON.stringify({liked})
    });
    document.querySelectorAll('.mi-message-actions button[data-action="like"][data-id="'+CSS.escape(id)+'"]').forEach(node=>node.classList.toggle("is-active",liked));
    if(activeTask && activeTask.id===id) activeTask.liked=liked;
  } catch(error) { setText("motionit-error",error.message); }
  finally { button.disabled=false; }
}
async function shareTask(id,button) {
  let task=activeTask && activeTask.id===id ? activeTask : null;
  if (!task) {
    try { task=await callApi("/api/motionit/tasks/"+encodeURIComponent(id)); }
    catch (_) { task=null; }
  }
  const title=(task && task.plan && task.plan.title) || (task && task.project_title) || "Motionit";
  const text=(button && button.dataset.shareText) || (task && task.answer_text) ||
    (task && task.plan && task.plan.planning_summary) || (task && task.prompt) || "A result created with Motionit.";
  const payload={title:"Motionit · "+title,text:String(text).slice(0,1800),url:window.location.href};
  try {
    if(navigator.share) await navigator.share(payload);
    else if(navigator.clipboard && navigator.clipboard.writeText) {
      await navigator.clipboard.writeText(payload.title+"\n\n"+payload.text+"\n\n"+payload.url);
      setText("motionit-error","Share text copied.");
    } else setText("motionit-error","Sharing is not available in this browser.");
  } catch(error) {
    if(error && error.name!=="AbortError") setText("motionit-error","Unable to open the share sheet.");
  }
}
function handleClick(event) {
  const button = event.target.closest("[data-action]");
  if (!button) return;
  const action = button.dataset.action, id = button.dataset.id;
  if (action === "new-chat") {
    startNewChat();
  } else if (action === "open-conversation") {
    openConversation(id,button.dataset.taskId);
  } else if (action === "like") {
    setTaskReaction(id,button);
  } else if (action === "share") {
    shareTask(id,button);
  } else if (action === "remove-file") {
    const index = Number(button.dataset.index);
    if (attachments[index]) { URL.revokeObjectURL(attachments[index].url); attachments.splice(index,1); renderAttachments(); }
  } else if (action === "toggle-builtin") {
    toggleBuiltin(id, button.checked);
  } else if (action === "toggle-skill") {
    toggleSkill(id, button.checked);
  } else if (action === "delete-skill") {
    deleteSkill(id);
  } else if (action === "mention") {
    insertMention(id);
  } else if (action === "approve") {
    approveTask(id);
  } else if (action === "revise") {
    reviseTask(id);
  } else if (action === "cancel") {
    cancelTask(id);
  } else if (action === "open-task") {
    openTask(id);
  } else if (action === "edit") {
    editTask(id);
  } else if (action === "seek") {
    const video = $("motionit-preview");
    if (video) video.currentTime = Math.max(0, Number(button.dataset.seek || 0));
  } else if (action === "annotate") {
    toggleFrameAnnotation();
  }
}
function init() {
  $("motionit-file-picker").addEventListener("change", event => {
    addAttachments(event.target.files); event.target.value = "";
  });
  $("motionit-input").addEventListener("input", updateMentions);
  $("motionit-input").addEventListener("keydown", event => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault(); if (!taskIsActive() && !submittingTask) submitTask();
    }
    if (event.key === "Escape") $("motionit-mention-menu").hidden = true;
  });
  $("motionit-tray-toggle").addEventListener("click", () => showTray());
  $("motionit-send").addEventListener("click", () => {
    if (submittingTask) return;
    if (taskIsActive()) cancelTask(activeTask.id, false);
    else submitTask();
  });
  $("motionit-settings-close").addEventListener("click", () => { $("motionit-settings").hidden = true; });
  $("motionit-new-task").addEventListener("click", startNewChat);
  document.body.classList.add("motionit-claude-mode");
  $("motionit-input").placeholder = "Message Motionit… Ask a question or describe a video to create or edit.";
  $("motionit-input").setAttribute("aria-label","Message Motionit");
  $("motionit-add-skill").addEventListener("click", addSkill);
  document.querySelectorAll(".mi-nav button[data-mi-tab]").forEach(button => button.addEventListener("click", () => setPane(button.dataset.miTab)));
  $("motionit-save-key").addEventListener("click", saveModelKey);
  document.addEventListener("click", handleClick);
  Promise.resolve().then(initWorkspace).catch(error => setText("motionit-error", error.message));
}
if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
else init();
})();