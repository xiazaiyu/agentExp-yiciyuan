// AgentExp web UI. Everything from the model or the library is inserted as text, never HTML.
"use strict";

const $ = (selector, root = document) => root.querySelector(selector);
const state = {};

function h(tag, attrs = {}, ...children) {
  const el = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs || {})) {
    if (value === undefined || value === null || value === false) continue;
    if (key === "class") el.className = value;
    else if (key.startsWith("on")) el.addEventListener(key.slice(2), value);
    else el.setAttribute(key, value === true ? "" : value);
  }
  for (const child of children.flat(Infinity)) {
    if (child === undefined || child === null || child === false) continue;
    el.append(child instanceof Node ? child : String(child));
  }
  return el;
}

async function api(path, body, method) {
  const response = await fetch(path, {
    method: method || (body === undefined ? "GET" : "POST"),
    headers: { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  const raw = await response.text();
  let data = {};
  if (raw) {
    try { data = JSON.parse(raw); } catch { /* non-JSON error page */ }
  }
  if (!response.ok) throw responseError(response, raw, data);
  return data;
}

function responseError(response, raw, data) {
  const detail = data.detail;
  const message = typeof detail === "string" ? detail
    : detail && detail.message ? detail.message
    : detail ? JSON.stringify(detail)
    : raw.trim().slice(0, 200) || response.statusText || `HTTP ${response.status}`;
  const error = new Error(message);
  error.code = detail && detail.code;
  error.detail = detail;
  return error;
}

// POST to an endpoint that answers with newline-delimited JSON events, calling ``onEvent``
// with each as it arrives. A refused request throws like ``api``.
async function streamApi(path, body, onEvent) {
  const response = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!response.ok) {
    const raw = await response.text();
    let data = {};
    try { data = JSON.parse(raw); } catch { /* non-JSON error page */ }
    throw responseError(response, raw, data);
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  const flush = (all) => {
    let end;
    while ((end = buffer.indexOf("\n")) !== -1 || (all && buffer.trim())) {
      const line = end === -1 ? buffer : buffer.slice(0, end);
      buffer = end === -1 ? "" : buffer.slice(end + 1);
      if (line.trim()) onEvent(JSON.parse(line));
    }
  };
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    flush(false);
  }
  buffer += decoder.decode();
  flush(true);
}

let toastTimer;
function toast(message, error = false) {
  const el = $("#toast");
  el.textContent = message;
  el.className = "toast" + (error ? " error" : "");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.add("hidden"), error ? 6000 : 3000);
}

function actionNote(button) {
  const group = button.parentElement;
  let note = group.querySelector(":scope > .action-feedback");
  if (!note) {
    note = h("span", { class: "action-feedback", role: "status" });
    group.append(note);
  }
  return note;
}

async function busy(button, work, note = actionNote(button)) {
  button.disabled = true;
  button.setAttribute("aria-busy", "true");
  note.classList.remove("error");
  note.textContent = t(note.dataset.busy || "common.working");
  try {
    const result = await work();
    note.textContent = "";
    return result;
  } catch (err) {
    note.classList.add("error");
    note.textContent = `${t("error.generic")}: ${err.message}`;
    return null;
  } finally {
    button.disabled = false;
    button.removeAttribute("aria-busy");
  }
}

async function copyText(text) {
  try {
    await navigator.clipboard.writeText(String(text || ""));
    toast(t("common.copied"));
  } catch {
    const ta = h("textarea", { style: "position:fixed;opacity:0" }, String(text || ""));
    document.body.append(ta);
    ta.select();
    document.execCommand("copy");
    ta.remove();
    toast(t("common.copied"));
  }
}

function debounce(fn, ms = 300) {
  let timer;
  return (...args) => {
    clearTimeout(timer);
    timer = setTimeout(() => fn(...args), ms);
  };
}

// Minimal safe Markdown rendering (DOM nodes only, never innerHTML):
// fenced code blocks with copy button, headings, lists, inline code, and bold.
function renderInline(text) {
  const out = document.createDocumentFragment();
  const re = /`([^`\n]+)`|\*\*([^*\n]+)\*\*/g;
  let last = 0;
  let m;
  while ((m = re.exec(text)) !== null) {
    if (m.index > last) out.append(text.slice(last, m.index));
    if (m[1] !== undefined) out.append(h("code", {}, m[1]));
    else out.append(h("strong", {}, m[2]));
    last = re.lastIndex;
  }
  if (last < text.length) out.append(text.slice(last));
  return out;
}

function renderBlocks(text) {
  const out = document.createDocumentFragment();
  const lines = text.split("\n");
  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    if (!line.trim()) { i++; continue; }
    const heading = line.match(/^(#{1,4})\s+(.+)$/);
    if (heading) {
      out.append(h(`h${Math.min(heading[1].length + 2, 6)}`, { class: "md-h" }, renderInline(heading[2].trim())));
      i++;
      continue;
    }
    if (/^\s*[-*]\s+/.test(line)) {
      const items = [];
      while (i < lines.length && /^\s*[-*]\s+/.test(lines[i])) {
        items.push(h("li", {}, renderInline(lines[i].replace(/^\s*[-*]\s+/, ""))));
        i++;
      }
      out.append(h("ul", {}, items));
      continue;
    }
    if (/^\s*\d+\.\s+/.test(line)) {
      const items = [];
      while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) {
        items.push(h("li", {}, renderInline(lines[i].replace(/^\s*\d+\.\s+/, ""))));
        i++;
      }
      out.append(h("ol", {}, items));
      continue;
    }
    const para = [];
    while (
      i < lines.length && lines[i].trim() &&
      !/^#{1,4}\s+/.test(lines[i]) && !/^\s*[-*]\s+/.test(lines[i]) && !/^\s*\d+\.\s+/.test(lines[i])
    ) {
      para.push(lines[i]);
      i++;
    }
    const p = h("p", {});
    para.forEach((ln, idx) => {
      if (idx > 0) p.append(h("br"));
      p.append(renderInline(ln));
    });
    out.append(p);
  }
  return out;
}

function renderText(text) {
  // Each fence adds a capture (the rest of its line), so the parts repeat in fours:
  // prose, opening fence's language, code, closing fence's trailing text.
  const parts = String(text || "").split(/```([^\n]*)\n?/);
  const out = document.createDocumentFragment();
  for (let i = 0; i < parts.length; i += 4) {
    const prose = (i > 0 ? parts[i - 1] : "") + parts[i];
    if (prose.trim()) out.append(renderBlocks(prose));
    if (i + 2 < parts.length) {
      const code = parts[i + 2].replace(/\n$/, "");
      out.append(h("div", { class: "code-block" },
        h("button", { class: "ghost small code-copy", type: "button", onclick: () => copyText(code) }, t("common.copy")),
        h("pre", {}, code)));
    }
  }
  return out;
}

const badge = (text, cls = "") => h("span", { class: `badge ${cls || text}` }, text);
// A badge for an enumerated value: localized label, colored by the raw value.
const label = (kind, value) => {
  const key = `${kind}.${value}`;
  return (MESSAGES[LANG] && MESSAGES[LANG][key]) || MESSAGES.en[key] || value;
};
const tag = (kind, value, cls) => badge(label(kind, value), cls || value);
const fmt = (n, d = 2) => (n === null || n === undefined ? "–" : Number(n).toFixed(d));
const pct = (n) => (n === null || n === undefined ? "–" : `${Math.round(n * 100)}%`);
const tokens = (cost) => (cost ? (cost.input_tokens || 0) + (cost.output_tokens || 0) : 0);
const short = (text, n = 160) => (text.length > n ? text.slice(0, n) + "…" : text);
function shortExpandable(text, n = 240) {
  const s = String(text || "");
  if (s.length <= n) return s;
  let expanded = false;
  const content = document.createTextNode(short(s, n));
  const btn = h("button", {
    class: "text-toggle", type: "button",
    onclick: () => {
      expanded = !expanded;
      content.textContent = expanded ? s : short(s, n);
      btn.textContent = t(expanded ? "common.collapse" : "common.expand");
    },
  }, t("common.expand"));
  return h("span", {}, content, btn);
}

function unitLink(id, libraryId = null) {
  return h("a", { class: "link mono", href: "#", onclick: (e) => { e.preventDefault(); openUnit(id, libraryId); } }, id);
}

function table(headers, rows) {
  return h("div", { class: "table-scroll" }, h("table", { class: "table" },
    h("thead", {}, h("tr", {}, headers.map((x) => h("th", {}, x)))),
    h("tbody", {}, rows)));
}

// --- status (sidebar footer) -------------------------------------------------------------

async function refreshStatus() {
  try {
    const activeLib = $("#lib-library")?.value || $("#xp-library")?.value || "";
    const qs = activeLib ? `?library_id=${encodeURIComponent(activeLib)}` : "";
    const s = await api(`/api/status${qs}`);
    state.status = s;
    if (Array.isArray(s.libraries) && s.libraries.length) {
      state.libraries = s.libraries;
      state.defaultLibraryId = s.default_library || s.libraries[0].id;
      syncLibraryUI();
    }
    const units = s.stats.units || {};
    const row = (label, value, title) => [h("dt", {}, label), h("dd", { title: title || value }, value)];
    const libName = s.library ? s.library.name : "";
    $("#status").replaceChildren(h("dl", { class: "status" },
      state.libraries.length > 1 ? row(t("status.libraries"), `${libName} (${state.libraries.length})`) : "",
      row(t("status.model"), [s.llm.provider, s.llm.model].filter((x, i, a) => x && a.indexOf(x) === i).join(" · ")),
      row(t("status.embedder"), s.embedder),
      row(t("status.search"), s.search || t("status.searchMissing")),
      row(t("status.mechanism"), s.mechanism.replace("mech_", "").slice(0, 8), s.mechanism),
      h("div", { class: "count-row" },
        badge(`${t("status.admitted")} ${units.admitted || 0}`, "admitted"),
        units.candidate ? badge(`${t("status.candidate")} ${units.candidate}`, "candidate") : "",
        units.deferred ? badge(`${t("status.deferred")} ${units.deferred}`, "deferred") : "")));
    $("#empty-banner").classList.toggle("hidden", (units.admitted || 0) > 0);
    updateLibraryAdmitButton();
  } catch (err) {
    toast(err.message, true);
  }
}

// --- multi-library registry & shared UI controls -----------------------------------------

state.libraries = [];
state.defaultLibraryId = "default";
const COMPARE_LIBS_KEY = "agentexp.compareLibraries";
const RETRIEVAL_LIBS_KEY = "agentexp.retrievalLibraries";
const EVAL_LIBS_KEY = "agentexp.evalLibraries";
state.compareLibraries = JSON.parse(localStorage.getItem(COMPARE_LIBS_KEY) || "[]");
state.retrievalLibraries = JSON.parse(localStorage.getItem(RETRIEVAL_LIBS_KEY) || "[]");
state.evalLibraries = JSON.parse(localStorage.getItem(EVAL_LIBS_KEY) || "[]");

function libraryName(id) {
  const found = state.libraries.find((x) => x.id === id);
  return found ? found.name : id || "";
}

function libBadge(id, name) {
  const text = name || libraryName(id);
  if (!text || (state.libraries.length <= 1 && !name)) return "";
  return badge(text, "lib-badge");
}

function selectedLibraryIds(which) {
  const validIds = new Set(state.libraries.map((x) => x.id));
  const raw = which === "retrieval" ? state.retrievalLibraries
    : which === "eval" ? state.evalLibraries
    : state.compareLibraries;
  const filtered = (raw || []).filter((id) => validIds.has(id));
  if (filtered.length) return filtered;
  return state.defaultLibraryId && validIds.has(state.defaultLibraryId)
    ? [state.defaultLibraryId]
    : state.libraries.length ? [state.libraries[0].id] : [];
}

function setSelectedLibraryIds(which, ids) {
  const clean = [...new Set(ids)].filter(Boolean);
  if (!clean.length) return;
  if (which === "retrieval") {
    state.retrievalLibraries = clean;
    localStorage.setItem(RETRIEVAL_LIBS_KEY, JSON.stringify(clean));
  } else if (which === "eval") {
    state.evalLibraries = clean;
    localStorage.setItem(EVAL_LIBS_KEY, JSON.stringify(clean));
  } else {
    state.compareLibraries = clean;
    localStorage.setItem(COMPARE_LIBS_KEY, JSON.stringify(clean));
  }
  renderLibraryPickers();
}

async function loadLibraries() {
  try {
    const data = await api("/api/libraries");
    state.libraries = data.libraries || [];
    state.defaultLibraryId = data.default_library || (state.libraries[0] && state.libraries[0].id) || "default";
    syncLibraryUI();
  } catch (err) {
    toast(err.message, true);
  }
}

function syncLibraryUI() {
  fillLibrarySelects();
  renderLibraryPickers();
  document.querySelectorAll("[data-library-target], [data-learn-target]").forEach((el) => renderLibraryTarget(el));
  renderSettingsLibraries();
}

function fillLibrarySelects() {
  document.querySelectorAll("select[data-library-select]").forEach((select) => {
    const before = select.value;
    select.replaceChildren(...state.libraries.map((lib) => {
      const units = (lib.stats && lib.stats.units) || {};
      const labelText = `${lib.name} (${units.admitted || 0})`;
      return h("option", { value: lib.id }, labelText);
    }));
    const wanted = [...select.options].some((o) => o.value === before) ? before : state.defaultLibraryId;
    if (wanted) select.value = wanted;
  });
}

function renderLibraryPicker(which, btnSel, menuSel) {
  const btn = $(btnSel);
  const menu = $(menuSel);
  if (!btn || !menu) return;
  const picked = selectedLibraryIds(which);
  const pickedSet = new Set(picked);
  const all = state.libraries;
  let summary = "";
  if (!all.length) summary = t("lib.label");
  else if (all.length > 1 && picked.length === all.length) summary = t("lib.pickerAll", { n: all.length });
  else if (picked.length === 1) summary = libraryName(picked[0]);
  else summary = t("lib.pickerMulti", { first: libraryName(picked[0]), more: picked.length - 1 });
  btn.textContent = t("lib.pickerLabel", { text: summary });
  btn.title = t("lib.pickerHint");

  const selectAllBtn = all.length > 1 ? h("button", {
    type: "button", class: "ghost small",
    onclick: (e) => { e.stopPropagation(); setSelectedLibraryIds(which, all.map((x) => x.id)); },
  }, t("lib.selectAll")) : "";

  menu.replaceChildren(
    h("div", { class: "lib-pick-head" }, h("span", {}, t("lib.pickerHint")), selectAllBtn),
    ...all.map((lib) => {
      const checked = pickedSet.has(lib.id);
      const sole = checked && picked.length === 1;
      const units = (lib.stats && lib.stats.units) || {};
      return h("label", { class: "lib-pick-item" },
        h("input", {
          type: "checkbox",
          checked,
          disabled: sole,
          onchange: (e) => {
            const next = new Set(selectedLibraryIds(which));
            if (e.target.checked) next.add(lib.id);
            else if (next.size > 1) next.delete(lib.id);
            setSelectedLibraryIds(which, [...next]);
          },
        }),
        h("div", {},
          h("span", {}, lib.name, " ", lib.is_default ? badge(t("lib.defaultBadge"), "plain") : ""),
          h("span", { class: "lib-meta" }, t("lib.countBadge", {
            admitted: units.admitted || 0, candidate: units.candidate || 0,
          }))));
    }),
  );
}

function renderLibraryPickers() {
  renderLibraryPicker("compare", "#cmp-libs-btn", "#cmp-libs-menu");
  renderLibraryPicker("retrieval", "#rt-libs-btn", "#rt-libs-menu");
  renderLibraryPicker("eval", "#ev-libs-btn", "#ev-libs-menu");
}

function renderLibraryTarget(container, opts = {}) {
  if (!container) return;
  const mode = container.dataset.mode || "existing";
  const prevSelect = container.querySelector(".lib-target-select");
  const prevName = container.querySelector(".lib-target-name");
  const prevPath = container.querySelector(".lib-target-path");
  const chosenId = (prevSelect && prevSelect.value) || opts.defaultId || container.dataset.defaultId || state.defaultLibraryId;
  const nameVal = prevName ? prevName.value : "";
  const pathVal = prevPath ? prevPath.value : "";

  const setMode = (nextMode) => {
    container.dataset.mode = nextMode;
    renderLibraryTarget(container, opts);
  };

  const seg = h("div", { class: "seg inline-seg" },
    h("button", { type: "button", class: mode === "existing" ? "active" : "", onclick: () => setMode("existing") }, t("lib.targetExisting")),
    h("button", { type: "button", class: mode === "new" ? "active" : "", onclick: () => setMode("new") }, t("lib.targetNew")));

  let body;
  if (mode === "new") {
    body = h("div", { class: "lib-target-body" },
      h("input", { class: "lib-target-name", value: nameVal, placeholder: t("lib.newNamePlaceholder"), maxlength: 200 }),
      h("input", { class: "lib-target-path mono", value: pathVal, placeholder: t("lib.newPathPlaceholder"), maxlength: 1000 }));
  } else {
    const select = h("select", { class: "lib-target-select" },
      ...state.libraries.map((lib) => {
        const units = (lib.stats && lib.stats.units) || {};
        return h("option", { value: lib.id }, `${lib.name} (${units.admitted || 0})`);
      }));
    if ([...select.options].some((o) => o.value === chosenId)) select.value = chosenId;
    else if (state.defaultLibraryId) select.value = state.defaultLibraryId;
    body = h("div", { class: "lib-target-body" }, select);
  }

  container.replaceChildren(
    h("div", { class: "lib-target-head" }, h("span", { class: "lib-target-label" }, t("lib.targetLabel")), seg),
    body,
  );
}

function readLibraryTarget(container) {
  if (!container) return { library_id: state.defaultLibraryId };
  const mode = container.dataset.mode || "existing";
  if (mode === "new") {
    const nameEl = container.querySelector(".lib-target-name");
    const pathEl = container.querySelector(".lib-target-path");
    const name = (nameEl ? nameEl.value : "").trim();
    if (!name) {
      toast(t("lib.newNameRequired"), true);
      if (nameEl) nameEl.focus();
      return null;
    }
    const path = (pathEl ? pathEl.value : "").trim() || null;
    return { new_library: { name, path } };
  }
  const select = container.querySelector(".lib-target-select");
  return { library_id: (select && select.value) || state.defaultLibraryId };
}

function renderSettingsLibraries() {
  const list = $("#st-libraries-list");
  if (!list) return;
  const editable = !state.settings || state.settings.editable !== false;
  list.replaceChildren(...state.libraries.map((lib) => {
    const units = (lib.stats && lib.stats.units) || {};
    const actions = [];
    if (!lib.is_default && editable) {
      actions.push(h("button", {
        type: "button", class: "ghost small",
        onclick: () => setDefaultLibrary(lib),
      }, t("lib.setDefault")));
    }
    if (!lib.is_default && state.libraries.length > 1 && editable) {
      actions.push(h("button", {
        type: "button", class: "ghost danger small",
        onclick: () => removeRegisteredLibrary(lib),
      }, t("lib.remove")));
    }
    return h("div", { class: "lib-manage-item" },
      h("div", { class: "lib-manage-info" },
        h("div", {}, h("strong", {}, lib.name), " ", lib.is_default ? badge(t("lib.defaultBadge"), "accent") : ""),
        h("div", { class: "sub mono" }, lib.path),
        h("div", { class: "sub" }, lib.error
          ? h("span", { class: "error" }, lib.error)
          : `${t("lib.countBadge", { admitted: units.admitted || 0, candidate: units.candidate || 0 })}${lib.embedder ? ` · ${lib.embedder}` : ""}`)),
      h("div", { class: "lib-manage-actions" }, ...actions));
  }));
}

async function addRegisteredLibrary() {
  const nameEl = $("#st-lib-name");
  const pathEl = $("#st-lib-path");
  const note = $("#st-lib-note");
  const name = nameEl.value.trim();
  const path = pathEl.value.trim() || null;
  if (!name) {
    toast(t("lib.newNameRequired"), true);
    nameEl.focus();
    return;
  }
  const res = await busy($("#st-lib-add"), () => api("/api/libraries", { name, path }), note);
  if (!res) return;
  nameEl.value = "";
  pathEl.value = "";
  toast(t("lib.added", { name: res.name }));
  await loadLibraries();
  refreshStatus();
}

async function scanLibraryDirectory() {
  const note = $("#st-lib-note");
  const res = await busy($("#st-lib-scan"), () => api("/api/libraries/scan", {}), note);
  if (!res) return;
  const count = (res.added || []).length;
  const msg = count ? t("lib.scanFound", { count }) : t("lib.scanNone");
  toast(msg);
  if (note) note.textContent = msg;
  await loadLibraries();
  await loadSettings();
  refreshStatus();
}

async function setDefaultLibrary(lib) {
  try {
    await api(`/api/libraries/${encodeURIComponent(lib.id)}`, { is_default: true }, "PATCH");
    toast(t("lib.defaultSet", { name: lib.name }));
    await loadLibraries();
    await loadSettings();
    refreshStatus();
  } catch (err) {
    toast(err.message, true);
  }
}

async function removeRegisteredLibrary(lib) {
  if (!confirm(t("lib.removeConfirm", { name: lib.name }))) return;
  try {
    await api(`/api/libraries/${encodeURIComponent(lib.id)}`, undefined, "DELETE");
    toast(t("lib.removed", { name: lib.name }));
    await loadLibraries();
    refreshStatus();
  } catch (err) {
    toast(err.message, true);
  }
}

// --- compare: a conversation thread ------------------------------------------------------
// Each turn is one task answered twice over the same web search results: web search alone
// (left) vs. experience + web search (right). Turns live in the library's session store.

state.turns = [];
state.session = { id: null, project: null };
state.projects = [];
state.sessions = [];
const PROJECT_KEY = "agentexp.project";
const OPEN_PROJECTS_KEY = "agentexp.openProjects";
state.currentProject = localStorage.getItem(PROJECT_KEY) || null;
state.openProjects = new Set(JSON.parse(localStorage.getItem(OPEN_PROJECTS_KEY) || "[]"));

const SUGGESTIONS = [
  { title: "compare.evalDesign", task: "compare.evalDesignTask" },
  { title: "compare.paradigmCompare", task: "compare.paradigmCompareTask" },
  { title: "compare.searchDiagnosis", task: "compare.searchDiagnosisTask" },
];

function renderSuggestions() {
  $("#cmp-suggestions").replaceChildren(...SUGGESTIONS.map((s) => {
    const task = t(s.task);
    return h("button", {
      class: "suggestion", title: task,
      onclick: () => { $("#cmp-task").value = task; autosize(); $("#cmp-task").focus(); },
    }, t(s.title));
  }));
}

function autosize() {
  const el = $("#cmp-task");
  el.style.height = "auto";
  el.style.height = `${Math.min(el.scrollHeight, window.innerHeight * 0.22)}px`;
}

async function runCompare() {
  const task = $("#cmp-task").value.trim();
  if (!task) return $("#cmp-task").focus();
  const turn = addTurn({ task, data: null, judgements: {}, learned: null, comparison: null });
  $("#cmp-task").value = "";
  autosize();
  scrollToTurn(turn);
  const button = $("#cmp-run");
  const busyHint = $("#cmp-busy");
  button.disabled = true;
  busyHint.textContent = t("compare.running");
  try {
    const library_ids = selectedLibraryIds("compare");
    turn.data = await api("/api/compare", {
      task, session_id: state.session.id, project: state.session.project,
      library_ids,
      staged: $("#cmp-staged").checked,
    });
    $("[data-learn-family]", turn.el).value = turn.data.suggested_family || "";
    const targetEl = $("[data-learn-target]", turn.el);
    if (targetEl) {
      targetEl.dataset.defaultId = library_ids[0] || state.defaultLibraryId;
      renderLibraryTarget(targetEl);
    }
    if (!state.session.id) {
      state.session.id = turn.data.session_id;
      renderComposerProject();
    }
    refreshStatus();
    loadSessions();
  } catch (err) {
    turn.error = err.code === "search_key" ? t("compare.needSearchKey") : err.message;
  } finally {
    button.disabled = false;
    busyHint.textContent = "";
  }
  renderTurn(turn);
  if ($("#cmp-contrast").checked && canContrast(turn)) runContrast(turn);
}

function scrollToTurn(turn) {
  turn.el.scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "instant" : "smooth", block: "start" });
}

function addTurn(turn) {
  turn.draftFeedback = turn.draftFeedback || {};
  turn.el = $("#turn-template").content.firstElementChild.cloneNode(true);
  applyI18n(turn.el);
  state.turns.push(turn);
  $("#cmp-empty").classList.add("hidden");
  $("#thread").append(turn.el);
  renderTurn(turn);
  return turn;
}

// --- projects and sessions (sidebar) --------------------------------------------------------
// Sessions are stored in the library, grouped by project; a session outside any project
// consults general experience first.

const ICON_FOLDER = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/></svg>';
const ICON_CARET = '<svg class="caret" viewBox="0 0 24 24" aria-hidden="true"><path d="M9 6l6 6-6 6"/></svg>';
const ICON_PLUS = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 5v14M5 12h14"/></svg>';
const ICON_DOTS = '<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="5" cy="12" r="1.5"/><circle cx="12" cy="12" r="1.5"/><circle cx="19" cy="12" r="1.5"/></svg>';
const ICON_X = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M18 6L6 18M6 6l12 12"/></svg>';

function svgButton(svg, attrs, ...children) {
  const button = h("button", { type: "button", ...attrs }, ...children);
  button.insertAdjacentHTML("afterbegin", svg); // static markup defined above, never data
  return button;
}

const projectName = (id) => {
  const p = state.projects.find((x) => x.id === id);
  return p ? p.name : id;
};

async function loadProjects() {
  try {
    state.projects = await api("/api/projects");
  } catch (err) {
    return toast(err.message, true);
  }
  if (state.currentProject && !state.projects.some((p) => p.id === state.currentProject)) setCurrentProject(null);
  if (state.session.project && !state.projects.some((p) => p.id === state.session.project)) state.session.project = null;
  fillProjectSelects();
  renderHistory();
}

async function loadSessions() {
  try {
    state.sessions = await api("/api/sessions");
  } catch (err) {
    return toast(err.message, true);
  }
  renderHistory();
}

function setCurrentProject(id) {
  state.currentProject = id || null;
  if (id) localStorage.setItem(PROJECT_KEY, id);
  else localStorage.removeItem(PROJECT_KEY);
}

function toggleProject(id, open) {
  const isOpen = open === undefined ? !state.openProjects.has(id) : open;
  if (isOpen) state.openProjects.add(id); else state.openProjects.delete(id);
  localStorage.setItem(OPEN_PROJECTS_KEY, JSON.stringify([...state.openProjects]));
  renderHistory();
}

function sessionRow(sess) {
  const active = sess.id === state.session.id;
  return h("div", { class: `session-row${active ? " active" : ""}` },
    h("button", {
      class: "history-item", title: sess.title || t("nav.untitled"),
      "aria-current": active ? "true" : null,
      onclick: () => openSession(sess.id),
    }, sess.title || t("nav.untitled")),
    svgButton(ICON_X, {
      class: "icon-btn", title: t("nav.deleteSession"), "aria-label": t("nav.deleteSession"),
      onclick: () => deleteSession(sess),
    }));
}

function projectNode(p, sessions) {
  const open = state.openProjects.has(p.id);
  const current = state.currentProject === p.id;
  const caret = svgButton(ICON_CARET, {
    class: "project-toggle", "aria-expanded": String(open), "aria-label": p.name,
    onclick: () => toggleProject(p.id),
  });
  const name = h("button", {
    class: "project-name", type: "button", title: p.description || p.name,
    onclick: () => {
      setCurrentProject(p.id);
      if (!state.session.id) state.session.project = p.id;
      if (!open) toggleProject(p.id, true);
      else renderHistory();
      renderComposerProject();
    },
  }, h("span", {}, p.name));
  name.insertAdjacentHTML("afterbegin", ICON_FOLDER); // static markup
  return h("div", { class: `project${open ? " open" : ""}` },
    h("div", { class: `project-head${current ? " current" : ""}` },
      caret,
      name,
      svgButton(ICON_PLUS, { class: "icon-btn", title: t("nav.newInProject"), "aria-label": t("nav.newInProject"),
        onclick: () => { toggleProject(p.id, true); newSession(p.id); } }),
      svgButton(ICON_DOTS, { class: "icon-btn", title: t("project.edit"), "aria-label": t("project.edit"),
        onclick: () => openProjectDialog(p) })),
    h("div", { class: "project-sessions" },
      sessions.map(sessionRow)));
}

function renderHistory() {
  const box = $("#history");
  if (!box) return;
  const byProject = new Map();
  for (const sess of state.sessions) {
    const key = sess.project || "";
    if (!byProject.has(key)) byProject.set(key, []);
    byProject.get(key).push(sess);
  }
  const loose = byProject.get("") || [];
  box.replaceChildren(
    ...state.projects.map((p) => projectNode(p, byProject.get(p.id) || [])),
    ...loose.map(sessionRow),
  );
}

async function openSession(id) {
  let sess;
  try {
    sess = await api(`/api/sessions/${encodeURIComponent(id)}`);
  } catch (err) {
    toast(err.message, true);
    return loadSessions();
  }
  clearThread();
  state.session = { id: sess.id, project: sess.project };
  setCurrentProject(sess.project);
  if (Array.isArray(sess.libraries) && sess.libraries.length) {
    setSelectedLibraryIds("compare", sess.libraries);
  }
  for (const stored of sess.turns) {
    const turn = addTurn({
      task: stored.task,
      data: stored.data, judgements: stored.judgements || {}, learned: stored.learned || null,
      comparison: stored.comparison || null,
    });
    if (turn.data) {
      $("[data-learn-family]", turn.el).value = turn.data.suggested_family || "";
      const targetEl = $("[data-learn-target]", turn.el);
      if (targetEl) {
        const firstLib = (turn.data.libraries && turn.data.libraries[0] && turn.data.libraries[0].id) || state.defaultLibraryId;
        targetEl.dataset.defaultId = firstLib;
        renderLibraryTarget(targetEl);
      }
    }
  }
  if (!sess.turns.length) $("#cmp-empty").classList.remove("hidden");
  renderComposerProject();
  renderHistory();
  showTab("compare");
  const last = state.turns[state.turns.length - 1];
  if (last) scrollToTurn(last);
}

async function deleteSession(sess) {
  if (!confirm(t("nav.deleteSessionConfirm", { title: sess.title || t("nav.untitled") }))) return;
  try {
    await api(`/api/sessions/${encodeURIComponent(sess.id)}`, undefined, "DELETE");
  } catch (err) {
    return toast(err.message, true);
  }
  if (state.session.id === sess.id) newSession(sess.project);
  loadSessions();
}

function clearThread() {
  state.turns.forEach((turn) => turn.el.remove());
  state.turns = [];
  $("#cmp-empty").classList.remove("hidden");
}

// The composer's project: chosen for a new session; fixed once the session has a turn.
function renderComposerProject() {
  const select = $("#cmp-project");
  if (!select) return;
  select.value = state.session.project || "";
  select.disabled = Boolean(state.session.id);
  select.closest("label").title = state.session.id ? t("project.fixedHint") : t("project.pickHint");
}

function fillProjectSelects() {
  document.querySelectorAll("select[data-project-select]").forEach((select) => {
    const mode = select.dataset.projectSelect;
    const before = select.value;
    const options = [];
    if (mode === "filter") options.push(h("option", { value: "" }, t("project.all")), h("option", { value: "general" }, t("project.general")));
    else options.push(h("option", { value: "" }, mode === "none" ? t("project.none") : t("project.general")));
    options.push(...state.projects.map((p) => h("option", { value: p.id }, p.name)));
    select.replaceChildren(...options);
    const wanted = select.id === "cmp-project" ? state.session.project || ""
      : mode === "general" && !select.dataset.touched ? state.currentProject || ""
      : before;
    select.value = [...select.options].some((o) => o.value === wanted) ? wanted : "";
  });
  renderComposerProject();
}

function openProjectDialog(project) {
  const dialog = $("#project-dialog");
  state.editingProject = project || null;
  $("#project-dialog-title").textContent = project ? t("project.edit") : t("nav.newProject");
  $("#pj-name").value = project ? project.name : "";
  $("#pj-description").value = project ? project.description : "";
  $("#pj-path").value = project ? project.path || "" : "";
  $("#pj-delete").classList.toggle("hidden", !project);
  dialog.showModal();
  $("#pj-name").focus();
}

async function saveProject(e) {
  e.preventDefault();
  const body = {
    name: $("#pj-name").value.trim(),
    description: $("#pj-description").value.trim(),
    path: $("#pj-path").value.trim() || null,
  };
  if (!body.name) return $("#pj-name").focus();
  const editing = state.editingProject;
  const saved = await busy($("#pj-save"), () => editing
    ? api(`/api/projects/${encodeURIComponent(editing.id)}`, { ...body, path: body.path || "" }, "PATCH")
    : api("/api/projects", body));
  if (!saved) return;
  $("#project-dialog").close();
  if (!editing) {
    setCurrentProject(saved.id);
    state.openProjects.add(saved.id);
    localStorage.setItem(OPEN_PROJECTS_KEY, JSON.stringify([...state.openProjects]));
    if (!state.session.id) state.session.project = saved.id;
  }
  await loadProjects();
}

async function deleteProject() {
  const p = state.editingProject;
  if (!p || !confirm(t("project.deleteConfirm", { name: p.name }))) return;
  const done = await busy($("#pj-delete"), () => api(`/api/projects/${encodeURIComponent(p.id)}`, undefined, "DELETE"));
  if (!done) return;
  $("#project-dialog").close();
  if (state.session.project === p.id) state.session.project = null;
  if (state.currentProject === p.id) setCurrentProject(null);
  toast(t("project.deleted", { name: p.name }));
  await loadProjects();
  loadSessions();
  if (state.tab === "experience") loadExperience();
  if (state.tab === "library") loadLibrary();
}

// Put a sent message back into the composer so it can be edited and sent again.
function editTurnTask(turn) {
  const box = $("#cmp-task");
  box.value = turn.task;
  autosize();
  box.focus();
  box.setSelectionRange(box.value.length, box.value.length);
  box.scrollIntoView({ block: "nearest" });
}

function renderTurn(turn) {
  const el = turn.el;
  $("[data-task]", el).textContent = turn.task;
  $("[data-copy-task]", el).onclick = () => copyText(turn.task);
  $("[data-edit-task]", el).onclick = () => editTurnTask(turn);
  const d = turn.data;
  $("[data-pending]", el).classList.toggle("hidden", Boolean(d || turn.error));
  if (turn.error) {
    $("[data-answers]", el).classList.add("hidden");
    const pending = $("[data-pending]", el);
    pending.classList.remove("hidden");
    pending.replaceChildren(h("span", { class: "error" }, `${t("error.generic")}: ${turn.error}`));
    return;
  }
  if (!d) return;
  for (const side of ["left", "right"]) {
    const root = $(`[data-side="${side}"]`, el);
    const r = d[side];
    $("[data-meta]", root).textContent = `${fmt(r.seconds, 1)} s · ${tokens(r.cost)} ${t("meta.tokens")}`;
    const copyBtn = $("[data-copy]", root);
    if (copyBtn) {
      copyBtn.classList.toggle("hidden", Boolean(r.error || !r.output));
      copyBtn.onclick = () => copyText(r.output);
    }
    $("[data-output]", root).replaceChildren(r.error ? h("p", { class: "error" }, r.error) : renderText(r.output));
    renderJudge(turn, side, $("[data-judge]", root));
  }
  renderSources(d.search || (d.web && d.web.search) || null, $("[data-search]", el));
  $("[data-answers]", el).classList.remove("hidden");
  renderGuidance(turn);
  renderContrast(turn);
  $("[data-learn]", el).classList.remove("hidden");
  renderConflict(turn);
  renderLearned(turn);
}

function renderGuidance(turn) {
  const right = turn.data.right;
  const g = right.guidance;
  const f = right.funnel;
  const box = $("[data-guidance]", turn.el);
  box.classList.remove("hidden");
  $("[data-tool-title]", box).textContent = g.items.length
    ? t("compare.consulted", { n: g.items.length })
    : t("compare.consultedNone");
  $("[data-tool-meta]", box).textContent = [
    `${t("compare.retrieved")} ${f.retrieved} → ${t("compare.selected")} ${f.selected} → ${t("compare.supplied")} ${f.supplied}`,
    right.consult_cost ? `${fmt(right.consult_cost.seconds * 1000, 0)} ms` : "",
    right.applied ? t("compare.applied", { n: right.applied.length }) : "",
    right.revised === true ? t("compare.revised") : right.revised === false ? t("compare.unrevised") : "",
  ].filter(Boolean).join(" · ");
  $("[data-funnel]", box).replaceChildren(
    h("span", { class: "step" }, `${t("compare.retrieved")} ${f.retrieved}`), "→",
    h("span", { class: "step" }, `${t("compare.selected")} ${f.selected}`), "→",
    h("span", { class: "step" }, `${t("compare.supplied")} ${f.supplied}`));
  const traceBox = $("[data-trace]", box);
  traceBox.classList.toggle("hidden", !right.trace);
  $("[data-legacy]", box).classList.toggle("hidden", Boolean(right.trace));
  if (right.trace) {
    traceBox.replaceChildren(...renderTrace(right.trace, g));
    return;
  }
  $("[data-items]", box).replaceChildren(...g.items.map((item) => h("div", { class: "item" },
    h("div", {}, badge(t(`form.${item.form}`), "accent"),
      libBadge(item.library_id, item.library_name),
      state.projects.length && item.scope ? badge(t(`scope.${item.scope}`), `scope-${item.scope}`) : "",
      item.condensed ? h("span", { class: "badge condensed", title: t("compare.condensedHint") }, t("compare.condensed")) : "",
      unitLink(item.unit_id, item.library_id)),
    h("div", { class: "text" }, item.text),
    h("div", { class: "sub" }, `${t("col.when")}: ${item.when} · ${t("col.reliability")} ${fmt(item.reliability)}`),
    item.open_checks.length ? h("div", { class: "sub" }, `⚑ ${item.open_checks.join("; ")}`) : "")));
  $("[data-rendered]", box).textContent = right.points && right.points.length
    ? `${t("compare.points")}:\n${right.points.map((p) => `- ${p}`).join("\n")}\n\n${g.rendered || "—"}`
    : g.rendered || "—";
  const excluded = f.excluded || [];
  $("[data-excluded]", box).replaceChildren(excluded.length ? h("details", { class: "raw" },
    h("summary", {}, `${t("compare.excluded")} (${excluded.length})`),
    excluded.map((x) => h("div", { class: "item" },
      h("div", {}, badge(t("retrieval.excluded"), "excluded"), unitLink(x.unit_id)),
      h("div", { class: "sub" }, x.reason),
      h("div", { class: "text" }, short(x.text, 220))))) : "");
}

// The consultation of one turn, step by step: trigger, (staged) decision points, query,
// retrieval, selection, adaptation, the prompt text, and what the answer made of it.
function renderTrace(tr, g) {
  const ms = (cost) => (cost ? `${fmt(cost.seconds * 1000, 0)} ms` : "");
  const step = (n, title, summary, body, open = false) => h("li", { class: "trace-step" },
    h("details", { open },
      h("summary", {}, h("span", { class: "trace-n" }, n), h("span", { class: "trace-title" }, title),
        h("span", { class: "trace-sum" }, summary)),
      h("div", { class: "trace-body" }, body)));
  const unitCell = (u) => h("div", {},
    h("div", { class: "unit-title" }, u.title || u.unit_id),
    h("div", { class: "sub" }, badge(t(`form.${u.form}`), "plain"),
      libBadge(u.library_id, u.library_name),
      u.scope ? badge(t(`scope.${u.scope}`), `scope-${u.scope}`) : "", unitLink(u.unit_id, u.library_id)));
  const outcomeBadge = (o) => badge(t(`retrieval.${o}`), o === "selected" ? "selected" : o === "excluded" ? "excluded" : "plain");
  const statusBadge = (s) => badge(t(`trace.check.${s}`), s === "supported" ? "good" : s === "contradicted" ? "bad" : "flag");
  const steps = [];
  let n = 0;

  steps.push(step(++n, t("trace.trigger"), t(`trace.trigger.${tr.trigger}`),
    h("p", { class: "muted" }, t("trace.triggerHint"))));

  const a = tr.analysis || {};
  if (a.staged) {
    steps.push(step(++n, t("trace.analysis"),
      a.points.length ? t("trace.pointsN", { n: a.points.length }) : t("trace.pointsNone"),
      [a.points.length ? h("ol", { class: "plain-list" }, a.points.map((p) => h("li", {}, p)))
        : h("p", { class: "muted" }, t("trace.pointsNoneHint")),
       a.cost ? h("div", { class: "sub" }, `${tokens(a.cost)} ${t("meta.tokens")} · ${ms(a.cost)}`) : ""]));
  }

  const q = tr.query;
  const qLibs = Array.isArray(q.libraries) ? q.libraries : [];
  steps.push(step(++n, t("trace.query"),
    [qLibs.length ? qLibs.map((x) => x.name).join(" + ") : "", q.project ? t("trace.inProject") : t("trace.noProject")].filter(Boolean).join(" · "),
    h("dl", { class: "kv" },
      h("dt", {}, t("compare.task")), h("dd", {}, q.task),
      qLibs.length ? [h("dt", {}, t("trace.libraries")), h("dd", {}, qLibs.map((x) => [badge(x.name, "lib-badge"), " "]))] : "",
      q.points.length ? [h("dt", {}, t("compare.points")), h("dd", {}, q.points.join(" · "))] : "",
      h("dt", {}, t("trace.scope")), h("dd", {}, q.project ? t("trace.scopeProject") : t("trace.scopeGeneral")))));

  const r = tr.retrieval;
  steps.push(step(++n, t("trace.retrieval"),
    [t("trace.candidatesN", { n: r.count }), r.searches > 1 ? t("trace.searchedAgain") : ""].filter(Boolean).join(" · "),
    r.candidates.length
      ? table(["#", t("col.guidance"), t("col.source"), t("col.score"), t("trace.relevance"), t("col.outcome")],
        r.candidates.map((c, i) => h("tr", {},
          h("td", { class: "num" }, i + 1), h("td", {}, unitCell(c)),
          h("td", { class: "muted" }, c.source),
          h("td", { class: "num" }, fmt(c.score, 4)), h("td", { class: "num" }, fmt(c.relevance, 2)),
          h("td", {}, outcomeBadge(c.outcome), c.reason ? h("div", { class: "sub" }, c.reason) : ""))))
      : h("p", { class: "muted" }, t("retrieval.none"))));

  const s = tr.selection;
  const [wRel, wRelia, wGain] = s.weights || [];
  steps.push(step(++n, t("trace.selection"),
    [t("trace.selectedN", { n: s.selected.length }), t("trace.excludedN", { n: s.excluded.length }),
     s.judge ? t("trace.judge") : "", s.explored ? t("retrieval.explored") : ""].filter(Boolean).join(" · "),
    [h("p", { class: "sub" }, t("trace.rankHint", { rel: wRel, relia: wRelia, gain: wGain, units: s.max_units, chars: s.max_chars })),
     s.reason ? h("p", {}, badge(label("retrieval", s.decision), s.decision === "use" ? "good" : "flag"), " ", s.reason) : "",
     s.selected.map((x, i) => h("div", { class: "item" },
       h("div", {}, badge(`#${i + 1}`, "accent"), " ", unitCell(x)),
       h("div", { class: "sub" }, [
         `${t("col.score")} ${fmt(x.score, 3)}`,
         `${t("col.reliability")} ${fmt(x.reliability)}`,
         `${t("trace.gain")} ${fmt(x.utility)}`,
         `${x.chars} ${t("trace.chars")}`,
         x.source !== "match" ? x.source : "",
       ].filter(Boolean).join(" · "),
       x.condensed ? h("span", { class: "badge condensed", title: t("compare.condensedHint") }, t("compare.condensed")) : "",
       x.judged ? badge(t("trace.judged"), "accent") : ""),
       x.checks.length ? h("ul", { class: "checks" }, x.checks.map((ch) => h("li", {},
         statusBadge(ch.status), " ", ch.condition, ch.essential ? "" : h("span", { class: "muted" }, ` (${t("trace.optional")})`)))) : "")),
     s.excluded.length ? h("details", { class: "raw", open: !s.selected.length },
       h("summary", {}, `${t("compare.excluded")} (${s.excluded.length})`),
       s.excluded.map((x) => h("div", { class: "item" },
         h("div", {}, badge(t("retrieval.excluded"), "excluded"), " ", libBadge(x.library_id, x.library_name), " ", x.title, " ", unitLink(x.unit_id, x.library_id)),
         h("div", { class: "sub" }, x.reason)))) : "",
     s.conflicts.length ? h("div", { class: "warn" }, t("trace.conflicts"), s.conflicts.map(([x, y]) => h("div", { class: "mono" }, `${x} ⟷ ${y}`))) : ""]));

  const ad = tr.adaptation;
  const strategyBlock = ad.strategy ? h("div", { class: "item" },
    h("div", {}, badge(t("trace.strategy"), "accent")),
    ad.strategy.assessment ? h("div", { class: "text" }, ad.strategy.assessment) : "",
    ad.strategy.steps && ad.strategy.steps.length ? [
      h("div", { class: "sub" }, t("trace.strategyPlan")),
      h("ol", { class: "plain-list" }, ad.strategy.steps.map((st) => h("li", {},
        st.action,
        st.basis && st.basis.length ? [" ", ...st.basis.map((b) => [badge(b, b === "context" ? "plain" : "accent"), " "])] : "",
        st.check ? h("div", { class: "sub" }, `${t("trace.strategyCheck")}: ${st.check}`) : ""))),
    ] : "",
    ad.strategy.contingencies && ad.strategy.contingencies.length ? [
      h("div", { class: "sub" }, t("trace.strategyContingencies")),
      h("ul", { class: "plain-list" }, ad.strategy.contingencies.map((br) => h("li", {},
        `${br.when} → ${br.action}`,
        br.basis && br.basis.length ? [" ", ...br.basis.map((b) => [badge(b, b === "context" ? "plain" : "accent"), " "])] : ""))),
    ] : "",
    ad.strategy.constraints && ad.strategy.constraints.length ? [
      h("div", { class: "sub" }, t("trace.strategyConstraints")),
      h("ul", { class: "plain-list" }, ad.strategy.constraints.map((c) => h("li", {}, c))),
    ] : "") : "";
  steps.push(step(++n, t("trace.adaptation"),
    [ad.adapter, ad.strategy ? t("trace.strategy") : "", t("trace.suppliedN", { n: ad.items.length }), `${ad.chars} / ${s.max_chars} ${t("trace.chars")}`].filter(Boolean).join(" · "),
    [strategyBlock,
     ad.items.length ? table(["#", "id", t("trace.delivered"), t("trace.chars")],
      ad.items.map((x, i) => h("tr", {},
        h("td", { class: "num" }, i + 1), h("td", {}, libBadge(x.library_id, x.library_name), " ", unitLink(x.unit_id, x.library_id)),
        h("td", {}, x.adapted ? badge(t("trace.adapted"), "accent") : x.condensed ? badge(t("compare.condensed"), "flag") : badge(t("trace.asIs"), "plain"),
          x.repeated ? badge(t("trace.repeated"), "plain") : ""),
        h("td", { class: "num" }, x.chars))))
      : h("p", { class: "muted" }, ad.reason || t("compare.noGuidance"))], Boolean(ad.strategy)));

  const pts = q.points.length ? `${t("compare.points")}:\n${q.points.map((p) => `- ${p}`).join("\n")}\n\n` : "";
  steps.push(step(++n, t("trace.prompt"), `${tr.prompt.chars} ${t("trace.chars")}`,
    h("pre", { class: "block" }, g.rendered ? `${pts}${g.rendered}` : t("trace.promptNone"))));

  const ans = tr.answer || {};
  const applied = ans.applied;
  steps.push(step(++n, t("trace.answer"),
    [ans.error ? t("trace.answerError") : "",
     applied ? t("compare.applied", { n: applied.length }) : g.items.length ? t("trace.appliedAll") : "",
     ans.revised === true ? t("compare.revised") : ans.revised === false ? t("compare.unrevised") : ""].filter(Boolean).join(" · ") || "—",
    [applied && applied.length ? h("div", {}, applied.map((id) => [unitLink(id), " "])) : "",
     h("p", { class: "muted" }, t("trace.answerHint"))]));
  return steps;
}

// The shared web search of one turn: its query and the numbered pages handed to both sides.
function renderSources(search, box) {
  if (!box) return;
  box.classList.toggle("hidden", !search);
  if (!search) return;
  const results = search.results || [];
  $("[data-search-title]", box).textContent = results.length
    ? t("compare.searched", { n: results.length })
    : t("compare.searchedNone");
  $("[data-search-meta]", box).textContent = [
    search.provider || "",
    search.seconds ? `${fmt(search.seconds * 1000, 0)} ms` : "",
  ].filter(Boolean).join(" · ");
  $("[data-search-body]", box).replaceChildren(
    h("div", { class: "sub", style: "margin-top:6px" }, `${t("compare.searchQuery")}: ${search.query || ""}`),
    results.length ? h("ol", { class: "source-list" }, results.map((r) => h("li", {},
      h("a", { href: safeUrl(r.url), target: "_blank", rel: "noopener noreferrer" }, r.title || r.url),
      h("div", { class: "sub mono" }, r.url),
      r.content ? h("div", { class: "text" }, short(r.content, 280)) : ""))) : "");
}

function safeUrl(url) {
  try {
    const u = new URL(url);
    return u.protocol === "http:" || u.protocol === "https:" ? u.href : "#";
  } catch {
    return "#";
  }
}

const ICON_UP = '<svg viewBox="0 0 24 24"><path d="M7 11v9H4v-9zM7 11l4-8a2 2 0 0 1 3 2l-1 5h6a2 2 0 0 1 2 2.3l-1.3 6A2 2 0 0 1 17.7 20H7"/></svg>';
const ICON_DOWN = '<svg viewBox="0 0 24 24"><path d="M17 13V4h3v9zM17 13l-4 8a2 2 0 0 1-3-2l1-5H5a2 2 0 0 1-2-2.3l1.3-6A2 2 0 0 1 6.3 4H17"/></svg>';
const ICON_SPARK = '<svg viewBox="0 0 24 24"><path d="M12 3l1.8 5.2L19 10l-5.2 1.8L12 17l-1.8-5.2L5 10l5.2-1.8zM19 16l.8 2.2L22 19l-2.2.8L19 22l-.8-2.2L16 19l2.2-.8z"/></svg>';

function iconButton(svg, label, attrs) {
  const button = h("button", attrs, label);
  button.insertAdjacentHTML("afterbegin", svg); // static markup defined above, never data
  return button;
}

function renderJudge(turn, side, root) {
  const verdict = turn.judgements[side];
  turn.draftFeedback = turn.draftFeedback || {};
  const feedback = h("input", {
    placeholder: t("compare.feedback"),
    value: turn.draftFeedback[side] || "",
    oninput: (e) => { turn.draftFeedback[side] = e.target.value; },
  });
  const on = (ok) => verdict && verdict.source === "human" && verdict.success === ok ? " on" : "";
  const plain = (key) => t(key).replace(/^[✓✗]\s*/, "");
  const up = iconButton(ICON_UP, plain("compare.success"), { class: `ok${on(true)}`, title: t("compare.success") });
  const down = iconButton(ICON_DOWN, plain("compare.failure"), { class: `no${on(false)}`, title: t("compare.failure") });
  const auto = iconButton(ICON_SPARK, t("compare.auto"), { class: "ghost", title: t("compare.autoHint") });
  const allButtons = [up, down, auto];
  const send = (button, body) => busy(button, async () => {
    allButtons.forEach((b) => { b.disabled = true; });
    try {
      const res = await api("/api/judge", { compare_id: turn.data.id, session_id: state.session.id, side, ...body });
      turn.judgements[side] = res;
      if (!body.auto) turn.draftFeedback[side] = "";
      if (res.conflict) $("[data-learn-admit]", turn.el).checked = false;
      renderJudge(turn, side, root);
      renderConflict(turn);
    } finally {
      allButtons.forEach((b) => { b.disabled = false; });
    }
  });
  up.addEventListener("click", () => send(up, { success: true, feedback: feedback.value }));
  down.addEventListener("click", () => send(down, { success: false, feedback: feedback.value }));
  auto.addEventListener("click", () => send(auto, { auto: true }));
  root.replaceChildren(up, down, feedback, auto,
    verdict ? h("div", { class: "verdict" },
      tag("outcome", verdict.success ? "success" : "failure"),
      `${t("compare.judgedBy")} ${t(`source.${verdict.source}`)}`,
      verdict.feedback ? ` — ${verdict.feedback}` : "",
      verdict.conflict ? badge(`⚠ ${t("compare.conflictBadge")}`, "flag") : "") : "");
}

// --- the model's comparison of the two answers ----------------------------------------------

const CONTRAST_KEY = "agentexp.contrast";

function canContrast(turn) {
  const d = turn.data;
  return Boolean(d && ["left", "right"].every((side) => d[side] && !d[side].error && d[side].output));
}

async function runContrast(turn) {
  turn.contrasting = true;
  turn.contrastError = null;
  renderContrast(turn);
  try {
    const res = await api("/api/contrast", { compare_id: turn.data.id, session_id: state.session.id });
    turn.comparison = res.comparison;
    turn.judgements = res.judgements;
    for (const side of ["left", "right"]) {
      renderJudge(turn, side, $(`[data-side="${side}"] [data-judge]`, turn.el));
    }
    renderConflict(turn);
    refreshStatus();
  } catch (err) {
    turn.contrastError = err.message;
  } finally {
    turn.contrasting = false;
    renderContrast(turn);
  }
}

function renderContrast(turn) {
  const box = $("[data-contrast]", turn.el);
  const c = turn.comparison;
  const possible = canContrast(turn);
  box.classList.toggle("hidden", !possible && !c);
  for (const side of ["left", "right"]) {
    const better = Boolean(c && c.better === side);
    const root = $(`[data-side="${side}"]`, turn.el);
    root.classList.toggle("better", better);
    $("[data-better]", root).classList.toggle("hidden", !better);
  }
  const button = $("[data-contrast-btn]", box);
  if (!button.dataset.wired) {
    button.dataset.wired = "1";
    button.addEventListener("click", () => runContrast(turn));
  }
  button.textContent = t(c ? "compare.contrastRerun" : "compare.contrastRun");
  button.classList.toggle("hidden", !possible);
  button.disabled = Boolean(turn.contrasting);
  const verdict = $("[data-contrast-verdict]", box);
  const body = $("[data-contrast-body]", box);
  verdict.replaceChildren();
  if (turn.contrasting) {
    body.replaceChildren(h("div", { class: "pending", role: "status" },
      h("span", { class: "dots" }, h("i"), h("i"), h("i")), h("span", {}, t("compare.contrasting"))));
    return;
  }
  if (turn.contrastError) {
    body.replaceChildren(h("p", { class: "error" }, `${t("error.generic")}: ${turn.contrastError}`));
    return;
  }
  if (!c) {
    body.replaceChildren(h("p", { class: "muted" }, t("compare.contrastIdle")));
    return;
  }
  const name = (side) => t(side === "left" ? "compare.onlyWeb" : "compare.withWeb");
  verdict.replaceChildren(h("span", { class: `contrast-headline ${c.better}` },
    c.better === "tie" ? t("compare.contrastTie") : t("compare.contrastBetter", { side: name(c.better) })));
  body.replaceChildren(
    c.reason ? h("p", { class: "contrast-reason" }, c.reason) : "",
    c.analysis ? h("div", { class: "output contrast-analysis" }, renderText(c.analysis)) : "",
    h("p", { class: "hint" }, `${t("compare.contrastBlind")} ${turn.learned ? "" : t("compare.contrastFilled")}`,
      c.cost ? ` · ${tokens(c.cost)} ${t("meta.tokens")}` : ""),
  );
}

function renderConflict(turn) {
  const judged = Object.values(turn.judgements);
  const conflict = judged.some((v) => v.conflict);
  $("[data-conflict]", turn.el).classList.toggle("hidden", !conflict);
  // Admission after learning is on by default only when a person has judged a side: a verdict
  // from the model alone (auto-judge or the comparison) is one unchecked sample, so its units
  // wait as candidates. Once the box is changed by hand, the choice is the user's.
  const admit = $("[data-learn-admit]", turn.el);
  const human = judged.some((v) => v.source === "human");
  if (!admit.dataset.touched) admit.checked = human && !conflict;
  if (!admit.dataset.wired) {
    admit.dataset.wired = "1";
    admit.addEventListener("change", () => { admit.dataset.touched = "1"; renderConflict(turn); });
  }
  $("[data-admit-note]", turn.el).classList.toggle("hidden",
    admit.checked || conflict || !judged.length || human);
}

async function learn(turn) {
  const button = $("[data-learn-btn]", turn.el);
  if (!Object.keys(turn.judgements).length) {
    const note = actionNote(button);
    note.classList.add("error");
    note.textContent = t("compare.judgeFirst");
    return;
  }
  const target = readLibraryTarget($("[data-learn-target]", turn.el));
  if (!target) return;
  const body = {
    compare_id: turn.data.id,
    session_id: state.session.id,
    task_family: $("[data-learn-family]", turn.el).value.trim() || null,
    maintain: $("[data-learn-admit]", turn.el).checked,
    ...target,
  };
  const bar = progressBar();
  $("[data-learned]", turn.el).before(bar);
  const data = await withProgress(bar, (id) =>
    busy(button, () => api("/api/learn", { ...body, progress_id: id })));
  bar.remove();
  if (!data) return;
  turn.learned = data;
  renderLearned(turn);
  if (target.new_library) await loadLibraries();
  refreshStatus();
}

function renderLearned(turn) {
  const button = $("[data-learn-btn]", turn.el);
  if (!button.dataset.wired) {
    button.dataset.wired = "1";
    button.addEventListener("click", () => learn(turn));
  }
  button.disabled = Boolean(turn.learned);
  $("[data-learned]", turn.el).replaceChildren(turn.learned ? renderFormation(turn.learned) : "");
}

function newSession(project) {
  showTab("compare");
  clearThread();
  const scope = project === undefined ? state.currentProject : project;
  state.session = { id: null, project: scope || null };
  setCurrentProject(scope);
  renderComposerProject();
  renderHistory();
  $("#cmp-task").value = "";
  autosize();
  $("#cmp-task").focus();
  $("#thread").scrollTo({ top: 0 });
  closeSidebar();
}

function renderFormation(data) {
  const parts = [];
  const libId = data.target_library ? data.target_library.id : null;
  if (data.target_library) {
    parts.push(h("div", { class: "sub" }, badge(t("lib.savedTo", { name: data.target_library.name }), "lib-badge")));
  }
  parts.push(h("h4", {}, t("compare.formed")));
  parts.push(data.formed.length ? data.formed.map((u) => h("div", { class: "item" },
    h("div", {}, tag("state", u.status), tag("form", u.form, "accent"), unitLink(u.id, libId)),
    h("div", { class: "unit-title" }, u.title),
    h("div", { class: "text" }, u.text),
    h("div", { class: "sub" }, `${t("col.when")}: ${u.when}`))) : h("p", { class: "muted" }, t("compare.nothingFormed")));
  if (data.rejected && data.rejected.length) {
    parts.push(h("h4", {}, t("formation.rejected")));
    parts.push(data.rejected.map((r) => h("div", { class: "item" },
      h("div", { class: "text" }, r.text), h("div", { class: "sub" }, r.reason))));
  }
  if (data.decisions && data.decisions.length) {
    parts.push(h("h4", {}, t("compare.decisions")));
    parts.push(decisionsTable(data.decisions, libId));
  }
  return h("div", {}, parts);
}

function decisionsTable(decisions, libId = null) {
  return table([t("col.operation"), t("col.unit"), t("col.check"), t("col.reason")],
    decisions.map((d) => h("tr", {},
      h("td", {}, tag("op", d.operation)), h("td", {}, unitLink(d.unit_id, libId),
        d.target_id ? [" → ", unitLink(d.target_id, libId)] : ""),
      h("td", {}, label("check", d.check_level)), h("td", {}, d.reason))));
}

// --- experience overview (aggregate metrics only) ------------------------------------------

async function loadExperience() {
  const params = new URLSearchParams();
  if ($("#xp-library")?.value) params.set("library_id", $("#xp-library").value);
  if ($("#xp-project").value) params.set("project", $("#xp-project").value);
  const qs = params.toString();
  try {
    state.experience = await api(qs ? `/api/experience?${qs}` : "/api/experience");
    renderExperience();
  } catch (err) {
    toast(err.message, true);
  }
}

function openLibraryFiltered({ status = "", project = "", family = "", library_id = "" } = {}) {
  if (library_id && $("#lib-library")) $("#lib-library").value = library_id;
  else if ($("#xp-library")?.value && $("#lib-library")) $("#lib-library").value = $("#xp-library").value;
  $("#lib-status").value = status;
  $("#lib-form").value = "";
  $("#lib-project").value = project;
  $("#lib-family").value = family;
  $("#lib-q").value = "";
  showTab("library");
}

function renderExperience() {
  const d = state.experience;
  if (!d) return;
  const o = d.overview;
  const u = o.usage || { supplied: 0, applied: 0, success: 0, success_rate: null };
  const stat = (labelText, value, extra) => h("div", { class: "stat" },
    h("div", { class: "label" }, labelText),
    h("div", { class: "value" }, value),
    extra || "");

  const statusOrder = ["admitted", "candidate", "deferred", "rejected", "retired"];
  const statusBadges = statusOrder
    .filter((k) => (o.by_status || {})[k])
    .map((k) => badge(`${label("state", k)} ${o.by_status[k]}`, k));

  const reviewSub = o.review !== null
    ? t("xp.reviewSummary", { score: fmt(o.review, 1), n: o.reviewed, total: o.reviewable })
    : t("xp.reviewNone");
  const usageSub = u.applied
    ? t("xp.usageSub", { supplied: u.supplied, rate: pct(u.success_rate) })
    : t("xp.usageNoApply", { supplied: u.supplied });

  $("#xp-overview").replaceChildren(
    stat(t("xp.total"), o.total, h("div", { class: "dist" }, statusBadges)),
    stat(t("xp.avgReliability"), fmt(o.reliability), h("div", {},
      o.reliability !== null
        ? h("div", { class: "bar" }, h("span", { style: `width:${Math.round(o.reliability * 100)}%` }))
        : "",
      h("div", { class: "stat-sub muted" }, reviewSub))),
    stat(t("xp.sources"), `${o.families} / ${o.projects}`, h("div", {},
      h("div", { class: "dist" },
        badge(t("xp.families", { n: o.families }), "accent"),
        badge(t("xp.projectsCount", { n: o.projects }), "plain")),
      h("div", { class: "stat-sub muted" }, t("xp.sourceStats", { t: o.trajectories, d: o.documents })))),
    stat(t("xp.applied"), u.applied, h("div", { class: "stat-sub muted" }, usageSub)),
  );

  const dash = $("#xp-dashboard");
  if (!o.total) {
    return dash.replaceChildren(h("div", { class: "card muted" }, t("xp.empty")));
  }

  const currentProj = $("#xp-project").value || "";

  // 1. Status distribution stacked bar
  const statusCard = h("div", { class: "card xp-section" },
    h("div", { class: "xp-section-head" },
      h("h3", {}, t("xp.statusDist")),
      h("span", { class: "muted" }, t("xp.statusDistHint"))),
    h("div", { class: "xp-stack" },
      statusOrder.filter((k) => (o.by_status || {})[k]).map((k) => {
        const n = o.by_status[k];
        return h("span", {
          class: `seg-${k}`,
          style: `width:${(n / o.total) * 100}%`,
          title: `${label("state", k)}: ${n} (${pct(n / o.total)})`,
        });
      })),
    h("div", { class: "xp-legend" },
      statusOrder.filter((k) => (o.by_status || {})[k]).map((k) => {
        const n = o.by_status[k];
        return h("span", { class: "xp-legend-item" },
          h("i", { class: `dot seg-${k}` }),
          h("span", {}, label("state", k)),
          h("strong", {}, String(n)),
          h("span", { class: "muted" }, pct(n / o.total)));
      })));

  // 2. Admitted vs Candidate overview cards
  const bucketCard = (statusKey, titleKey, emptyKey, bucket, showUsage) => {
    const bu = bucket.usage || { supplied: 0, applied: 0, success: 0, success_rate: null };
    const formBadges = Object.entries(bucket.by_form || {})
      .sort((a, b) => b[1] - a[1])
      .map(([k, n]) => badge(`${label("form", k)} ${n}`, "accent"));
    const secondBadges = showUsage
      ? Object.entries(bucket.by_type || {})
        .sort((a, b) => b[1] - a[1])
        .map(([k, n]) => badge(`${label("type", k)} ${n}`, k === "failure" ? "bad" : k === "success" ? "good" : "plain"))
      : Object.entries(bucket.by_source_kind || {})
        .sort((a, b) => b[1] - a[1])
        .map(([k, n]) => badge(`${t(`xp.sourceKind.${k}`)} ${n}`, "plain"));
    const body = bucket.units ? [
      h("div", { class: "xp-bucket-metrics" },
        h("div", {}, h("div", { class: "label" }, t("xp.statReliability")),
          h("div", { class: "v" }, fmt(bucket.reliability))),
        h("div", {}, h("div", { class: "label" }, t("xp.statReview")),
          h("div", { class: "v" }, bucket.review !== null ? `${fmt(bucket.review, 1)}/5` : "–"),
          bucket.reviewed ? h("div", { class: "sub muted" }, `${bucket.reviewed}/${bucket.units}`) : ""),
        showUsage
          ? h("div", {}, h("div", { class: "label" }, t("xp.statSuppliedApplied")),
            h("div", { class: "v" }, `${bu.supplied} / ${bu.applied}`),
            bu.applied ? h("div", { class: "sub muted" }, `${t("xp.statSuccessRate")} ${pct(bu.success_rate)}`) : "")
          : h("div", {}, h("div", { class: "label" }, t("xp.originLabel")),
            h("div", { class: "dist" }, Object.entries(bucket.by_origin || {})
              .sort((a, b) => b[1] - a[1])
              .map(([k, n]) => badge(`${label("origin", k)} ${n}`, "plain"))))),
      formBadges.length ? h("div", { class: "dist" }, formBadges) : "",
      secondBadges.length ? h("div", { class: "dist" }, secondBadges) : "",
    ] : [h("div", { class: "muted" }, t(emptyKey))];

    return h("div", { class: `card xp-bucket ${statusKey}` },
      h("div", { class: "xp-bucket-head" },
        h("div", {},
          tag("state", statusKey),
          h("h3", {}, t(titleKey))),
        h("button", {
          class: "ghost small", type: "button",
          onclick: () => openLibraryFiltered({ status: statusKey, project: currentProj }),
        }, t("xp.viewList"))),
      h("div", { class: "xp-bucket-total" },
        h("span", { class: "big" }, String(bucket.units)),
        h("span", { class: "muted" }, t("xp.shareOfTotal", { pct: pct(bucket.share) }))),
      ...body);
  };

  const splitRow = h("div", { class: "xp-split" },
    bucketCard("admitted", "xp.admittedTitle", "xp.admittedEmpty", d.admitted, true),
    bucketCard("candidate", "xp.candidateTitle", "xp.candidateEmpty", d.candidate, false));

  // 3. Domain & Project proportion charts
  const proportionCard = (titleKey, hintKey, rows, labelOf) => {
    const maxCount = Math.max(...rows.map((r) => r.total), 1);
    return h("div", { class: "card xp-section" },
      h("div", { class: "xp-section-head" },
        h("h3", {}, t(titleKey)),
        h("span", { class: "muted" }, t(hintKey))),
      h("div", { class: "xp-bars" }, rows.map((r) => {
        const widthPct = (r.total / maxCount) * 100;
        const admW = r.total ? (r.admitted / r.total) * 100 : 0;
        const candW = r.total ? (r.candidate / r.total) * 100 : 0;
        const otherW = Math.max(0, 100 - admW - candW);
        const subText = r.other
          ? t("xp.bucketBreakdownOther", { admitted: r.admitted, candidate: r.candidate, other: r.other })
          : t("xp.bucketBreakdown", { admitted: r.admitted, candidate: r.candidate });
        return h("div", { class: "xp-bar-row" },
          h("div", { class: "xp-bar-top" },
            h("span", { class: "xp-bar-name" }, labelOf(r)),
            h("span", { class: "xp-bar-val" },
              h("strong", {}, String(r.total)),
              h("span", { class: "muted" }, ` · ${pct(r.share)}`))),
          h("div", { class: "xp-bar-track" },
            h("div", { class: "xp-bar-fill", style: `width:${widthPct}%` },
              r.admitted ? h("span", { class: "seg-admitted", style: `width:${admW}%` }) : "",
              r.candidate ? h("span", { class: "seg-candidate", style: `width:${candW}%` }) : "",
              r.other ? h("span", { class: "seg-other", style: `width:${otherW}%` }) : "")),
          h("div", { class: "xp-bar-sub muted" }, `${subText} · ${t("xp.reliability")} ${fmt(r.reliability)}`));
      })));
  };

  const chartsRow = h("div", { class: "xp-charts" },
    proportionCard("xp.domainShare", "xp.domainShareHint", d.by_family || [],
      (r) => r.family || t("xp.noFamily")),
    proportionCard("xp.projectShare", "xp.projectShareHint", d.by_project || [],
      (r) => (r.project ? (r.name || projectName(r.project)) : t("project.general"))));

  // 4. Composition dimensions (Form, Type, Source & Origin)
  const simpleDistCard = (titleKey, counts, nameOf, clsOf = () => "seg-accent", extra = null) => {
    const entries = Object.entries(counts || {}).sort((a, b) => b[1] - a[1]);
    const sum = entries.reduce((acc, [, n]) => acc + n, 0) || 1;
    return h("div", { class: "card xp-section" },
      h("h3", {}, t(titleKey)),
      entries.length
        ? h("div", { class: "xp-bars compact" }, entries.map(([k, n]) => h("div", { class: "xp-bar-row" },
          h("div", { class: "xp-bar-top" },
            h("span", { class: "xp-bar-name" }, nameOf(k)),
            h("span", { class: "xp-bar-val" },
              h("strong", {}, String(n)),
              h("span", { class: "muted" }, ` · ${pct(n / sum)}`))),
          h("div", { class: "xp-bar-track" },
            h("div", { class: "xp-bar-fill", style: `width:${(n / sum) * 100}%` },
              h("span", { class: clsOf(k), style: "width:100%" }))))))
        : h("div", { class: "muted" }, t("common.none")),
      extra || "");
  };

  const originExtra = Object.keys(o.by_origin || {}).length
    ? h("div", { class: "xp-origin-block" },
      h("div", { class: "label" }, t("xp.originLabel")),
      h("div", { class: "dist" }, Object.entries(o.by_origin)
        .sort((a, b) => b[1] - a[1])
        .map(([k, n]) => badge(`${label("origin", k)} ${n} (${pct(n / o.total)})`, "plain"))))
    : null;

  const dimsRow = h("div", { class: "xp-dims" },
    simpleDistCard("xp.formShare", o.by_form, (k) => label("form", k)),
    simpleDistCard("xp.typeShare", o.by_type, (k) => label("type", k),
      (k) => (k === "success" ? "seg-admitted" : k === "failure" ? "seg-rejected" : "seg-accent")),
    simpleDistCard("xp.sourceShare", o.by_source_kind, (k) => t(`xp.sourceKind.${k}`),
      () => "seg-accent", originExtra));

  dash.replaceChildren(statusCard, splitRow, chartsRow, dimsRow);
}

// --- quality assessment: the library's health at a glance, the units with issues and what is
// wrong with each, and (folded away) the audit against declared references (survey §7.2) -------

async function loadQuality() {
  const params = new URLSearchParams();
  if ($("#q-library")?.value) params.set("library_id", $("#q-library").value);
  if ($("#q-project").value) params.set("project", $("#q-project").value);
  const qs = params.toString();
  try {
    state.quality = await api(qs ? `/api/quality?${qs}` : "/api/quality");
    renderQuality();
  } catch (err) {
    toast(err.message, true);
  }
}

function renderQuality() {
  renderHealth();
  renderLibraryReviews();
  renderIssues();
}

const SEVERITY_LEVEL = { high: "bad", medium: "warn", low: "plain" };
const ISSUE_KINDS = ["low_score", "failed_use", "weak_criterion", "low_reliability", "flagged", "bound", "unreachable", "long"];

// Four tiles: the mean review, how many reviewed units have no issue, how many have issues by
// severity, and how many have neither a review nor an issue (not yet checked).
function renderHealth() {
  const box = $("#q-health");
  if (!state.quality) return box.replaceChildren();
  const hl = state.quality.health;
  const r = state.quality.reviews;
  const stat = (labelText, value, cls, extra) => h("div", { class: "stat" },
    h("div", { class: "label" }, labelText),
    h("div", { class: `value ${cls || ""}` }, value),
    extra || "");
  const of = (n, d) => (d ? pct(n / d) : "–");
  box.replaceChildren(h("div", { class: "stats" },
    stat(t("quality.tile.score"), r.score !== null ? `${fmt(r.score, 1)}/5` : "–",
      r.score !== null ? `lv-${reviewLevel(r.score)}` : "",
      h("div", {},
        h("div", { class: "bar" }, h("span", { style: `width:${(hl.reviewed / Math.max(hl.units, 1)) * 100}%` })),
        h("div", { class: "stat-sub muted" }, t("xp.reviewedOf", { n: hl.reviewed, total: hl.units })))),
    stat(t("quality.tile.healthy"), hl.healthy, "lv-good",
      h("div", { class: "stat-sub muted" }, t("quality.tile.healthySub", { share: of(hl.healthy, hl.reviewed) }))),
    stat(t("quality.tile.issues"), hl.with_issues, hl.severity.high ? "lv-bad" : hl.with_issues ? "lv-warn" : "",
      h("div", { class: "dist" }, ["high", "medium", "low"].map((sev) =>
        badge(`${t(`severity.${sev}`)} ${hl.severity[sev]}`, SEVERITY_LEVEL[sev])))),
    stat(t("quality.tile.unchecked"), hl.unchecked, "",
      h("div", { class: "stat-sub muted" }, hl.unchecked ? t("quality.tile.uncheckedSub") : t("quality.tile.allChecked")))));
}

// Units with issues: filter by severity, kind, and status; each card says what is wrong and
// offers the next step (open, refine with the problems as feedback, review again, retire).
const ISSUE_PAGE = 20;

function issueFilter() {
  const q = state.qualityFilter || (state.qualityFilter = { severity: "", kind: "", status: "", text: "", shown: ISSUE_PAGE });
  return q;
}

function shownIssues() {
  const f = issueFilter();
  const needle = f.text.trim().toLowerCase();
  return (state.quality ? state.quality.issues : []).filter((x) =>
    (!f.severity || x.severity === f.severity) &&
    (!f.kind || x.issues.some((i) => i.kind === f.kind)) &&
    (!f.status || x.status === f.status) &&
    (!needle || `${x.title} ${x.text} ${x.id}`.toLowerCase().includes(needle)));
}

function issueLine(i) {
  const text = {
    low_score: () => t("issue.lowScore", { score: i.detail }),
    weak_criterion: () => `${label("review", i.criterion)} ${i.detail}`,
    failed_use: () => t("issue.failedUse", { n: i.count, tasks: i.detail }),
    low_reliability: () => t("issue.lowReliability", { detail: i.detail }),
    flagged: () => label("flag", i.detail),
  }[i.kind];
  return text ? text() : i.detail;
}

// The problems of one unit as feedback for the refinement model.
function issueFeedback(x) {
  const lines = x.issues.map((i) => `- ${label("issue", i.kind)}: ${issueLine(i)}`);
  if (x.feedback) lines.unshift(x.feedback);
  return lines.join("\n");
}

function renderIssues() {
  const box = $("#q-issues");
  if (!state.quality) return box.replaceChildren();
  const f = issueFilter();
  const all = state.quality.issues;
  if (!all.length) {
    const hl = state.quality.health;
    return box.replaceChildren(h("div", { class: "muted" },
      hl.units ? (hl.unchecked ? t("quality.noIssuesUnchecked", { n: hl.unchecked }) : t("quality.noIssues")) : t("quality.empty")));
  }
  const rerenderList = () => { f.shown = ISSUE_PAGE; renderIssues(); };
  const sevSeg = h("div", { class: "seg q-seg" }, ["", "high", "medium", "low"].map((sev) => {
    const n = sev ? all.filter((x) => x.severity === sev).length : all.length;
    return h("button", { type: "button", class: f.severity === sev ? "active" : "",
      onclick: () => { f.severity = sev; rerenderList(); } },
    `${sev ? t(`severity.${sev}`) : t("quality.allSeverities")} ${n}`);
  }));
  const kinds = state.quality.health.kinds;
  const kindSel = h("select", { onchange: (e) => { f.kind = e.target.value; rerenderList(); } },
    h("option", { value: "" }, t("quality.allKinds")),
    ISSUE_KINDS.filter((k) => kinds[k]).map((k) => h("option", { value: k }, `${label("issue", k)} (${kinds[k]})`)));
  kindSel.value = f.kind;
  const statuses = [...new Set(all.map((x) => x.status))];
  const statusSel = h("select", { onchange: (e) => { f.status = e.target.value; rerenderList(); } },
    h("option", { value: "" }, t("quality.allStatuses")),
    statuses.map((st) => h("option", { value: st }, label("state", st))));
  statusSel.value = f.status;
  const search = h("input", { value: f.text, placeholder: t("library.search"),
    oninput: debounce((e) => { f.text = e.target.value; f.shown = ISSUE_PAGE; renderIssueList(); }, 200) });
  const list = h("div", { class: "q-issue-list", id: "q-issue-list" });
  box.replaceChildren(h("div", { class: "filters q-issue-filters" }, sevSeg, kindSel, statusSel, search), list);
  renderIssueList();
}

function renderIssueList() {
  const list = $("#q-issue-list");
  if (!list) return;
  const f = issueFilter();
  const items = shownIssues();
  if (!items.length) return list.replaceChildren(h("div", { class: "muted" }, t("common.none")));
  const cards = items.slice(0, f.shown).map(issueCard);
  if (items.length > f.shown) {
    cards.push(h("button", { class: "ghost q-more", type: "button",
      onclick: () => { f.shown += ISSUE_PAGE; renderIssueList(); } },
    t("quality.showMore", { n: items.length - f.shown })));
  }
  list.replaceChildren(h("div", { class: "muted q-count" }, t("quality.issueCount", { n: items.length })), ...cards);
}

function issueCard(x) {
  const note = h("span", { class: "muted" });
  const reviewBtn = h("button", { class: "small", type: "button",
    onclick: (e) => reviewIssueUnit(x.id, e.currentTarget, note, x.library_id) }, t("quality.reviewAgain"));
  const refineBtn = h("button", { class: "small primary", type: "button",
    onclick: () => openRefineFor(x.id, issueFeedback(x), x.library_id) }, t("quality.refine"));
  const retireBtn = x.status === "admitted" ? h("button", { class: "small danger", type: "button",
    onclick: (e) => retireIssueUnit(x, e.currentTarget, note) }, t("quality.retire")) : "";
  return h("div", { class: `q-issue sev-${x.severity}` },
    h("div", { class: "q-issue-head" },
      badge(t(`severity.${x.severity}`), SEVERITY_LEVEL[x.severity]),
      x.score !== null ? badge(`${fmt(x.score, 1)}/5`, reviewLevel(x.score)) : badge(t("quality.unreviewed"), "plain"),
      tag("state", x.status),
      h("span", { class: "unit-title" }, x.title || short(x.text, 80)),
      unitLink(x.id, x.library_id)),
    h("div", { class: "muted q-issue-text" }, shortExpandable(x.text, 220)),
    h("ul", { class: "q-problems" }, x.issues.map((i) => h("li", {},
      badge(label("issue", i.kind), SEVERITY_LEVEL[i.severity]), " ", h("span", {}, issueLine(i))))),
    x.feedback ? h("div", { class: "q-feedback" }, h("strong", {}, `${t("reading.feedback")}: `), x.feedback) : "",
    h("div", { class: "actions q-issue-actions" }, note,
      h("button", { class: "small ghost", type: "button", onclick: () => openUnit(x.id, x.library_id) }, t("quality.open")),
      reviewBtn, retireBtn, refineBtn));
}

async function reviewIssueUnit(id, button, note, libraryId = null) {
  const libId = libraryId || $("#q-library")?.value || null;
  try {
    const r = await runAssessment({ review: "all", unit_ids: [id], library_id: libId }, button, null, note);
    if (!r) return;
    if (r.review.errors.length) toast(`${t("error.generic")}: ${r.review.errors[0]}`, true);
    else toast(t("quality.reviewedOne"));
    loadQuality();
  } catch (err) {
    toast(`${t("error.generic")}: ${err.message}`, true);
  }
}

async function retireIssueUnit(x, button, note) {
  if (!confirm(t("quality.retireConfirm", { title: x.title || x.id }))) return;
  const reason = `quality: ${x.issues.map((i) => i.kind).join(", ")}`;
  const library_id = x.library_id || $("#q-library")?.value || null;
  const res = await busy(button, () => api("/api/maintenance/retire/apply", { unit_ids: [x.id], reason, library_id }), note);
  if (!res) return;
  toast(t("quality.retired"));
  refreshStatus();
  loadQuality();
}

// Run a long request, showing the progress the server reports for it in the bar ``box``.
// ``work`` is given the id to send as ``progress_id``; ``prefix`` leads the label, and
// ``share`` maps a stage and its fraction onto the whole bar.
async function withProgress(box, work, { prefix = "", share = (f) => f } = {}) {
  const id = `p${Date.now().toString(36)}${Math.random().toString(36).slice(2, 10)}`;
  let running = true;
  const show = ({ stage, done, total }) => {
    const counted = total > 1 || done > 0;  // a single unfinished step has no fraction
    box.classList.toggle("indeterminate", !counted);
    $(".bar span", box).style.width = counted ? `${Math.round(share(done / total, stage) * 100)}%` : "";
    const text = t(`progress.${stage || "wait"}`, { done, total });
    $(":scope > .muted", box).textContent = prefix ? `${prefix} · ${text}` : text;
  };
  show({ stage: null, done: 0, total: 0 });
  box.classList.remove("hidden");
  const poll = async () => {
    while (running) {
      await new Promise((resolve) => setTimeout(resolve, 600));
      if (!running) break;
      try {
        const current = await api(`/api/progress/${id}`);
        if (running && current.stage) show(current);
      } catch { /* the request itself reports failures */ }
    }
  };
  poll();
  try {
    return await work(id);
  } finally {
    running = false;
    box.classList.add("hidden");
    box.classList.remove("indeterminate");
  }
}

function progressBar() {
  return h("div", { class: "progress hidden", role: "status" },
    h("div", { class: "bar" }, h("span")), h("span", { class: "muted" }));
}

// Start an assessment and poll it to the end, showing its progress; returns its result.
async function runAssessment(body, button, progress = null, note = undefined) {
  const job = await busy(button, () => api("/api/assess", body), note);
  if (!job) return null;
  button.disabled = true;
  if (progress) progress.classList.remove("hidden");
  try {
    let current = job;
    while (current.status === "running") {
      if (progress) {
        $(".bar span", progress).style.width = `${current.total ? Math.round((current.done / current.total) * 100) : 0}%`;
        $(":scope > .muted", progress).textContent =
          t(current.stage === "review" ? "xp.reviewProgress" : "audit.progress", current);
      }
      await new Promise((resolve) => setTimeout(resolve, 600));
      current = await api(`/api/assess/${encodeURIComponent(current.id)}`);
    }
    if (current.status === "failed") throw new Error(current.error);
    return current.result;
  } finally {
    button.disabled = false;
    if (progress) progress.classList.add("hidden");
  }
}

// Review scores over the whole library: coverage, the mean and how the scores spread, each
// criterion's mean, and how many units have each kind of issue (a click filters the list).
function renderLibraryReviews() {
  if (!state.quality) return;
  const r = state.quality.reviews;
  const head = h("div", { class: "xp-reviews-head" }, h("h3", {}, t("xp.libReviews")),
    h("span", { class: "muted" }, t("xp.libReviewsScope", { total: r.units })));
  if (!r.reviewed) {
    return $("#q-reviews").replaceChildren(head, h("div", { class: "muted" }, t("xp.libReviewsNone")));
  }
  const share = (n) => `${(n / r.reviewed) * 100}%`;
  const lv = (score) => `lv-${reviewLevel(score)}`;
  // The mean and coverage are on the tiles above; this card shows how the scores spread.
  const summary = h("div", { class: "xp-reviews-col" },
    h("div", { class: "label" }, t("xp.bands")),
    h("div", { class: "bands" }, ["good", "warn", "bad"].map((b) =>
      r.bands[b] ? h("span", { class: `lv-${b}`, style: `width:${share(r.bands[b])}` }) : "")),
    h("div", { class: "dist" }, ["good", "warn", "bad"].map((b) => badge(`${t(`xp.band.${b}`)} ${r.bands[b]}`, b))),
    h("div", { class: "label", style: "margin-top:12px" }, t("xp.byStatus")),
    h("div", { class: "dist" }, Object.entries(r.by_status).map(([status, v]) =>
      badge(`${label("state", status)} ${fmt(v.score, 1)} · ${v.reviewed}`, status))));
  const criteria = h("div", { class: "xp-reviews-col" },
    h("div", { class: "label" }, t("reading.criteria")),
    Object.entries(r.criteria).map(([name, score]) => h("div", { class: "crit-row" },
      h("span", { class: "crit" }, label("review", name), " ",
        h("span", { class: "muted mono" }, (state.quality.criteria.find((c) => c.name === name) || {}).component || "")),
      h("div", { class: `bar ${lv(score)}` }, h("span", { style: `width:${(score / 5) * 100}%` })),
      h("span", { class: `num ${lv(score)}` }, fmt(score, 1)))));
  const kinds = state.quality.health.kinds;
  const most = Math.max(1, ...Object.values(kinds));
  const problems = h("div", { class: "xp-reviews-col" },
    h("div", { class: "label" }, t("quality.byKind")),
    ISSUE_KINDS.some((k) => kinds[k])
      ? ISSUE_KINDS.filter((k) => kinds[k]).map((k) => h("button", { class: "crit-row q-kind-row", type: "button",
        onclick: () => { Object.assign(issueFilter(), { kind: k, severity: "", shown: ISSUE_PAGE }); renderIssues(); $("#q-issues").scrollIntoView({ behavior: "smooth" }); } },
      h("span", { class: "crit" }, label("issue", k)),
      h("div", { class: "bar lv-warn" }, h("span", { style: `width:${(kinds[k] / most) * 100}%` })),
      h("span", { class: "num" }, String(kinds[k]))))
      : h("div", { class: "muted" }, t("quality.noIssues")));
  $("#q-reviews").replaceChildren(head, h("div", { class: "xp-reviews-body" }, summary, criteria, problems));
}

// Review every candidate, deferred, and admitted unit without a current review (or all, with redo).
async function reviewExperience() {
  const redo = $("#q-redo").checked;
  const library_id = $("#q-library")?.value || null;
  try {
    const r = await runAssessment({ review: redo ? "all" : "missing", library_id }, $("#q-review"),
      $("#q-review-progress"), $("#q-review-note"));
    if (!r) return;
    const errCount = r.review.errors.length;
    toast(t("xp.reviewDone", { n: r.review.reviewed, skipped: r.review.skipped }) +
      (errCount ? ` · ${t("xp.reviewFailed", { n: errCount })}` : ""), errCount > 0);
    loadQuality();
    state.experience = null;  // its cards show each unit's review; reloaded when next opened
  } catch (err) {
    toast(`${t("error.generic")}: ${err.message}`, true);
  }
}


// --- library -----------------------------------------------------------------------------

// The unit list comes a page at a time, newest first; "more" appends the next page.
const LIBRARY_PAGE = 200;

async function loadLibrary(more = false) {
  const params = new URLSearchParams();
  for (const [key, id] of [["library_id", "lib-library"], ["status", "lib-status"], ["form", "lib-form"], ["project", "lib-project"], ["family", "lib-family"], ["q", "lib-q"]]) {
    const el = $(`#${id}`);
    const value = el ? el.value.trim() : "";
    if (value) params.set(key, value);
  }
  const offset = more && state.library ? state.library.length : 0;
  params.set("limit", String(LIBRARY_PAGE));
  params.set("offset", String(offset));
  try {
    const page = await api(`/api/units?${params}`);
    state.library = offset ? state.library.concat(page.units) : page.units;
    state.libraryTotal = page.total;
    renderLibrary();
  } catch (err) {
    toast(err.message, true);
  }
}

function renderLibrary() {
  const rows = state.library || [];
  const countEl = $("#lib-count");
  const total = state.libraryTotal ?? rows.length;
  if (countEl) countEl.textContent = state.library ? t("common.count", { n: total }) : "";
  updateLibraryAdmitButton();
  const moreEl = $("#lib-more");
  if (moreEl) {
    moreEl.classList.toggle("hidden", rows.length >= total);
    moreEl.textContent = t("library.more", { shown: rows.length, total });
  }
  const el = $("#lib-table");
  if (!rows.length) return el.replaceChildren(h("tr", {}, h("td", { class: "muted" }, t("library.empty"))));
  const cols = ["status", "form", "guidance", "when", "reliability", "project"];
  el.replaceChildren(
    h("colgroup", {}, cols.map((c) => h("col", { class: `col-${c}` }))),
    h("thead", {}, h("tr", {}, [t("col.status"), t("col.form"), t("col.guidance"), t("col.when"),
      t("col.reliability"), t("common.project")].map((x) => h("th", {}, x)))),
    h("tbody", {}, rows.map((u) => h("tr", {
      class: "clickable",
      tabindex: "0",
      onclick: () => openUnit(u.id, u.library_id || $("#lib-library")?.value || null),
      onkeydown: (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); openUnit(u.id, u.library_id || $("#lib-library")?.value || null); } },
    },
      h("td", {}, tag("state", u.status)), h("td", {}, label("form", u.form)),
      h("td", { class: "text", title: u.text }, h("div", { class: "unit-title" }, u.title),
        h("div", { class: "sub muted" }, short(u.text)), u.flags.length ? h("div", { class: "sub muted" }, u.flags.join(" · ")) : ""),
      h("td", { class: "muted", title: u.when }, short(u.when, 90)),
      h("td", { class: "num" }, fmt(u.reliability)),
      h("td", {}, u.project ? projectName(u.project) : h("span", { class: "muted" }, t("project.general")))))),
  );
}

function _pendingCandidateCount() {
  const libId = $("#lib-library")?.value || state.defaultLibraryId;
  const libObj = state.libraries.find((x) => x.id === libId);
  const units = (libObj && libObj.stats && libObj.stats.units)
    || (state.status && state.status.stats && state.status.stats.units) || {};
  const includeDeferred = $("#lib-status")?.value === "deferred";
  const cands = units.candidate || 0;
  const defs = includeDeferred ? (units.deferred || 0) : 0;
  return cands + defs;
}

function updateLibraryAdmitButton() {
  const btn = $("#lib-admit");
  if (!btn) return;
  const n = _pendingCandidateCount();
  btn.classList.toggle("hidden", n <= 0);
  btn.textContent = n > 0 ? t("library.admitCount", { n }) : t("library.admit");
}

async function admitCandidatesBatch() {
  const btn = $("#lib-admit");
  const n = _pendingCandidateCount();
  if (n <= 0) return toast(t("library.admitEmpty"));
  if (!window.confirm(t("library.admitConfirm", { n }))) return;
  const project = $("#lib-project")?.value || null;
  const library_id = $("#lib-library")?.value || null;
  const include_deferred = $("#lib-status")?.value === "deferred";
  btn.disabled = true;
  try {
    const res = await withProgress($("#lib-admit-progress"), (progress_id) =>
      api("/api/maintenance/admit", {
        library_id,
        project,
        include_deferred,
        batch_size: 50,
        progress_id,
      })
    );
    const s = res.summary || {};
    const args = {
      processed: res.processed,
      total: res.total,
      remaining: res.remaining,
      admitted: s.admit || 0,
      absorbed: s.absorb || 0,
      deferred: s.defer || 0,
      rejected: s.reject || 0,
      error: res.error || "",
    };
    if (res.error) toast(t("library.admitPartial", args), true);
    else if (res.total === 0) toast(t("library.admitEmpty"));
    else toast(t("library.admitDone", args));
    state.experience = null;
    await refreshStatus();
    await loadLibrary();
  } catch (err) {
    toast(`${t("error.generic")}: ${err.message}`, true);
  } finally {
    btn.disabled = false;
    updateLibraryAdmitButton();
  }
}

let lastDrawerTrigger = null;

async function openUnit(id, libraryId = null) {
  lastDrawerTrigger = document.activeElement instanceof HTMLElement ? document.activeElement : null;
  let d;
  try {
    const qs = libraryId ? `?library_id=${encodeURIComponent(libraryId)}` : "";
    d = await api(`/api/units/${encodeURIComponent(id)}${qs}`);
  } catch (err) {
    return toast(err.message, true);
  }
  state.drawer = d;
  renderDrawer();
  $("#drawer").classList.remove("hidden");
  $("#drawer-scrim").classList.remove("hidden");
  $("#drawer-close").focus();
}

function closeDrawer() {
  const drawer = $("#drawer");
  if (drawer.classList.contains("hidden")) return;
  drawer.classList.add("hidden");
  $("#drawer-scrim").classList.add("hidden");
  if (lastDrawerTrigger && document.contains(lastDrawerTrigger)) lastDrawerTrigger.focus();
  lastDrawerTrigger = null;
}

async function reviewSingleUnit(id, button, libraryId = null) {
  let r;
  try {
    r = await runAssessment({ review: "all", unit_ids: [id], library_id: libraryId }, button);
  } catch (err) {
    return toast(`${t("error.generic")}: ${err.message}`, true);
  }
  if (!r) return;
  if (r.review.errors.length) toast(`${t("error.generic")}: ${r.review.errors[0]}`, true);
  await openUnit(id, libraryId);
  const review = state.drawer && state.drawer.summary ? state.drawer.summary.review : null;
  if (r.review.reviewed && review) toast(t("xp.reviewOneDone", { score: fmt(review.score, 1) }));
  if (state.tab === "experience") loadExperience();
  if (state.tab === "library") loadLibrary();
}

function renderDrawer() {
  const d = state.drawer;
  if (!d) return;
  const u = d.unit;
  const s = d.summary;
  const libId = (d.library && d.library.id) || s.library_id || null;
  const libName = (d.library && d.library.name) || s.library_name || null;
  const kv = (pairs) => h("dl", { class: "kv" }, pairs.filter(([, v]) => v !== undefined && v !== null && v !== "")
    .map(([k, v]) => [h("dt", {}, k), h("dd", {}, v)]));
  const reviewBtn = h("button", { class: "small", type: "button", onclick: (e) => reviewSingleUnit(u.id, e.currentTarget, libId) }, t("xp.reviewOne"));
  $("#drawer-body").replaceChildren(
    h("h3", { class: "unit-title" }, s.title),
    h("div", { class: "drawer-badges" }, libBadge(libId, libName), tag("state", s.status), tag("form", s.form, "accent"), tag("origin", u.origin, "plain"), badge(`${label("misc", "check")}: ${s.check_level}`, "plain"),
      ...s.flags.map((f) => badge(f, "flag"))),
    h("div", { class: "drawer-actions" }, reviewBtn),
    h("label", { class: "drawer-project" }, t("project.scope"),
      (() => {
        const select = h("select", { onchange: (e) => rescopeUnit(u.id, e.currentTarget, libId) },
          h("option", { value: "" }, t("project.general")),
          state.projects.map((p) => h("option", { value: p.id }, p.name)));
        select.value = u.project || "";
        return select;
      })()),
    renderReview(s.review),
    h("h4", {}, t("drawer.guidance")), renderText(d.text),
    h("h4", {}, t("drawer.conditions")),
    h("p", {}, u.conditions.when),
    u.conditions.items.length ? table([t("col.condition"), t("drawer.key"), ""], u.conditions.items.map((c) => h("tr", {},
      h("td", {}, c.excludes ? `${t("xp.notWhen")} ` : "", c.statement), h("td", { class: "mono" }, c.key || "–"), h("td", {}, c.essential ? badge(t("drawer.essential"), "bad") : "")))) : "",
    h("h4", {}, t("drawer.usage")),
    kv([
      [t("col.reliability"), fmt(s.reliability)],
      [t("drawer.utility"), `${fmt(d.utility.mean)} (${d.utility.observations} obs)`],
      [t("drawer.gain"), d.gain.describe],
      [t("drawer.usageCounts"),
        `${d.usage.retrieved} / ${d.usage.selected} / ${d.usage.supplied} / ${d.usage.applied}`],
    ]),
    h("h4", {}, t("drawer.meta")),
    kv([
      [t("drawer.id"), u.id], [t("drawer.version"), u.version], [t("drawer.formedBy"), u.formed_by], [t("col.family"), u.task_family],
      [t("drawer.domain"), u.domain], [t("drawer.task"), u.task],
      [t("drawer.source"), u.source], [t("drawer.sourceTime"), u.source_time],
      [t("drawer.producers"), (u.producers || []).join(", ")], [t("drawer.mechanism"), u.mechanism_id],
      [t("drawer.lineage"), (u.lineage || []).length ? h("span", {}, u.lineage.map((id) => [unitLink(id), " "])) : ""],
    ]),
    h("h4", {}, t("drawer.evidence")),
    h("div", {}, d.evidence.length ? d.evidence.map((e) => renderEvidence(e)) : h("p", { class: "muted" }, t("common.none"))),
    h("h4", {}, t("drawer.keys")),
    h("div", {}, d.keys.map((k) => h("div", { class: "item" }, badge(k.kind, "accent"), shortExpandable(k.text, 240)))),
    h("h4", {}, t("drawer.relations")),
    d.relations.length ? table([t("drawer.relType"), "", t("col.check")], d.relations.map((r) => {
      const other = r.src === u.id ? r.dst : r.src;
      return h("tr", {}, h("td", {}, r.src === u.id ? `${r.type} →` : `← ${r.type}`),
        h("td", {}, other.startsWith("exp_") ? unitLink(other) : h("span", { class: "mono" }, other)), h("td", {}, r.check));
    })) : h("p", { class: "muted" }, t("common.none")),
    h("h4", {}, t("drawer.history")),
    table(["v", t("col.operation"), t("col.check"), t("col.reason"), t("drawer.mechanism")], d.history.map((x) => h("tr", {},
      h("td", { class: "num" }, x.version), h("td", {}, tag("op", x.operation)), h("td", {}, x.check_level),
      h("td", {}, x.reason), h("td", { class: "mono muted" }, (x.mechanism_id || "").replace("mech_", "").slice(0, 6))))),
  );
}

async function rescopeUnit(id, select, libraryId = null) {
  select.disabled = true;
  try {
    await api(`/api/units/${encodeURIComponent(id)}/project`, { project: select.value || null, library_id: libraryId }, "PATCH");
    toast(t("project.rescoped", { name: select.value ? projectName(select.value) : t("project.general") }));
  } catch (err) {
    toast(err.message, true);
  } finally {
    select.disabled = false;
  }
  await openUnit(id, libraryId);
  loadProjects();
  if (state.tab === "experience") loadExperience();
  if (state.tab === "library") loadLibrary();
}

function renderEvidence(e) {
  const [start, end] = e.step_span || [0, e.steps.length - 1];
  if (e.document) return renderPassages(e, start, end);
  return h("div", { class: "item" },
    h("div", {}, tag("role", e.role, e.role === "supports" ? "good" : "bad"), e.outcome ? tag("outcome", e.outcome) : "",
      e.derived ? badge(t("xp.derived")) : "", h("span", { class: "muted" }, ` ${e.trajectory_id} · ${t("drawer.steps")} ${start}–${end}`)),
    h("div", { class: "text" }, e.task || ""),
    h("div", { class: "steps" }, e.steps.map((step, i) => h("div", { class: `step${i >= start && i <= end ? " cited" : ""}` },
      h("div", { class: "mono" }, `${i}. ${step.action}`),
      step.observation ? h("div", { class: "obs" }, shortExpandable(step.observation, 300)) : ""))));
}

// A document's evidence: only the cited passages, with the quote the unit rests on.
function renderPassages(e, start, end) {
  const quote = (e.note || "").replace(/^quote:\s*/, "");
  const doc = e.document;
  return h("div", { class: "item" },
    h("div", {}, tag("role", e.role, e.role === "supports" ? "good" : "bad"), e.derived ? badge(t("xp.derived")) : "",
      `📄 ${doc.title}`, h("span", { class: "muted" }, ` · ${t("reading.passage")} ${start === end ? start : `${start}–${end}`}`),
      doc.source && /^https?:\/\//.test(doc.source)
        ? h("a", { class: "link", href: doc.source, target: "_blank", rel: "noopener noreferrer" }, doc.source)
        : doc.source ? h("span", { class: "muted" }, ` · ${doc.source}`) : ""),
    quote ? h("div", { class: "quote" }, quote) : "",
    e.steps.slice(start, end + 1).map((step, i) => h("div", { class: "passage" },
      h("span", { class: "mono" }, `[${start + i}] `), shortExpandable(step.observation, 600))));
}

// --- theory learning -------------------------------------------------------------------------

function readingKind() {
  return $("#rd-kind button.active").dataset.kind;
}

function setReadingKind(kind) {
  document.querySelectorAll("#rd-kind button").forEach((b) => b.classList.toggle("active", b.dataset.kind === kind));
  document.querySelectorAll(".rd-input").forEach((el) => el.classList.toggle("hidden", el.dataset.kind !== kind));
  // A folder's documents each have their own date, found from their metadata or text.
  $(".rd-published").classList.toggle("hidden", kind === "directory");
}

function fileAsBase64(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result).split(",", 2)[1] || "");
    reader.onerror = () => reject(reader.error);
    reader.readAsDataURL(file);
  });
}

async function learnDocument() {
  const kind = readingKind();
  if (kind === "directory") return learnDirectory();
  const target = readLibraryTarget($("#rd-lib-target"));
  if (!target) return;
  const body = {
    kind,
    maintain: $("#rd-maintain").checked,
    project: $("#rd-project").value || null,
    ...target,
    published: $("#rd-published").value.trim(),
  };
  if (kind === "text") body.text = $("#rd-text").value;
  if (kind === "url") body.url = $("#rd-url").value.trim();
  if (kind === "file") {
    const file = $("#rd-file").files[0];
    if (!file) return toast(t("reading.needInput"), true);
    if (file.size > 20 * 1024 * 1024) return toast(t("reading.fileTooLarge"), true);
    body.filename = file.name;
    body.data_base64 = await fileAsBase64(file);
  }
  if ((kind === "text" && !body.text.trim()) || (kind === "url" && !body.url)) return toast(t("reading.needInput"), true);
  $("#rd-limit").replaceChildren();
  $("#rd-limit").classList.add("hidden");
  let limit = null;
  const data = await withProgress($("#rd-progress"), (id) =>
    busy($("#rd-run"), () => api("/api/documents", { ...body, progress_id: id }).catch((err) => {
      if (err.code === "read_limit") limit = err.detail;
      throw err;
    }), $("#rd-note")));
  if (limit) return offerReadLimit(limit);
  if (!data) return;
  state.reading = data;
  if (target.new_library) {
    $("#rd-lib-target").dataset.mode = "existing";
    if (data.target_library) $("#rd-lib-target").dataset.defaultId = data.target_library.id;
    await loadLibraries();
  }
  renderReadingResult();
  refreshStatus();
}

async function learnDirectory() {
  const path = $("#rd-dir").value.trim();
  if (!path) return toast(t("reading.needDir"), true);
  const target = readLibraryTarget($("#rd-lib-target"));
  if (!target) return;
  const body = {
    path,
    recursive: $("#rd-recursive").checked,
    skip_existing: $("#rd-skip-existing").checked,
    maintain: $("#rd-maintain").checked,
    project: $("#rd-project").value || null,
    ...target,
  };
  const bar = $("#rd-progress");
  const fill = bar.querySelector(".bar span");
  const labelEl = bar.querySelector("span.muted");
  const data = await busy($("#rd-run"), async () => {
    bar.classList.remove("hidden");
    fill.style.width = "0%";
    labelEl.textContent = t("progress.wait");
    try {
      let job = await api("/api/documents/batch", body);
      while (job.status === "running") {
        const pct = job.total ? Math.min(100, Math.round((job.done / job.total) * 100)) : 0;
        fill.style.width = `${pct}%`;
        const key = job.stage === "read" ? "progress.batchRead" : `progress.${job.stage || "wait"}`;
        labelEl.textContent = t(key, { done: job.done, total: job.total });
        await new Promise((r) => setTimeout(r, 400));
        job = await api(`/api/documents/batch/${job.id}`);
      }
      if (job.status === "failed") throw new Error(job.error || "batch failed");
      return job.result;
    } finally {
      bar.classList.add("hidden");
    }
  }, $("#rd-note"));
  if (!data) return;
  state.reading = data;
  if (target.new_library) {
    $("#rd-lib-target").dataset.mode = "existing";
    if (data.target_library) $("#rd-lib-target").dataset.defaultId = data.target_library.id;
    await loadLibraries();
  }
  renderReadingResult();
  refreshStatus();
}

// A candidate's review: overall score, feedback, and the per-criterion scores with comments.
const reviewLevel = (score) => (score >= 4 ? "good" : score >= 3 ? "warn" : "bad");
function renderReview(r, { open = false } = {}) {
  if (!r) return "";
  return h("div", { class: `review ${reviewLevel(r.score)}` },
    h("div", { class: "review-head" },
      h("span", { class: "review-score" }, `${fmt(r.score, 1)}/5`),
      h("span", { class: "review-title" }, t("reading.reviewScore"))),
    h("div", { class: "review-feedback" }, `${t("reading.feedback")}: ${r.feedback}`),
    h("details", { class: "folded", open },
      h("summary", {}, t("reading.criteria")),
      h("table", { class: "review-criteria" }, r.criteria.map((c) =>
        h("tr", {},
          h("td", { class: "crit" }, label("review", c.criterion)),
          h("td", { class: `num ${reviewLevel(c.score)}` }, String(c.score)),
          h("td", {}, c.comment))))));
}

// One learned unit: the guidance and when it applies are shown; the passages it rests on are folded.
function renderFormedUnit(u, i, libId = null) {
  const evidence = u.evidence || [];
  return h("div", { class: "learned" },
    h("div", { class: "learned-head" }, h("span", { class: "learned-no" }, `${i + 1}.`),
      tag("state", u.status), tag("form", u.form, "accent"), unitLink(u.id, libId),
      u.review ? badge(`${t("reading.reviewScore")} ${fmt(u.review.score, 1)}`, reviewLevel(u.review.score)) : ""),
    h("div", { class: "unit-title" }, u.title),
    h("div", { class: "text" }, u.text),
    u.when ? h("div", { class: "sub" }, `${t("col.when")}: ${u.when}`) : "",
    renderReview(u.review, { open: true }),
    evidence.length ? h("details", { class: "folded" },
      h("summary", {}, t("reading.supports", { n: evidence.length })),
      h("div", { class: "folded-body" }, evidence.map((e) => {
        const [start, end] = e.step_span || [0, 0];
        return renderPassages(e, start, end);
      }))) : "");
}

// The document needs more model calls than the settings allow: say so, and offer to raise
// the setting to what it needs and read again, or to open the settings.
function offerReadLimit({ needed, limit, max }) {
  $("#rd-note").textContent = "";
  $("#rd-note").classList.remove("error");
  const box = $("#rd-limit");
  const fits = needed <= max;
  const openSettings = () => {
    showTab("settings");
    const input = $("#st-read-calls");
    if (fits && !input.disabled) { input.value = needed; markDirty(); }
    input.focus();
  };
  const raise = async (button) => {
    const done = await busy(button, () => api("/api/settings/reading", { max_windows: needed }));
    if (!done) return;
    state.settings = done;
    $("#st-read-calls").value = needed;  // other unsaved edits on the settings page stay
    toast(t("reading.limitRaised", { n: needed }));
    learnDocument();
  };
  box.replaceChildren(
    h("span", {}, t(fits ? "reading.overLimit" : "reading.overMax", { needed, limit, max })),
    h("div", { class: "actions" },
      fits && (!state.settings || state.settings.editable)
        ? h("button", { class: "small primary", onclick: (e) => raise(e.currentTarget) },
          t("reading.raiseAndRead", { n: needed }))
        : "",
      h("button", { class: "small", onclick: openSettings }, t("reading.openSettings"))));
  box.classList.remove("hidden");
}

function renderReadingResult() {
  if (!state.reading) return;
  const el = state.reading.items
    ? renderBatchReadingOutcome(state.reading)
    : renderReadingOutcome(state.reading);
  $("#rd-result").replaceChildren(el);
}

function renderBatchReadingOutcome(data) {
  const header = h("div", { class: "item" },
    h("div", {}, badge("batch", "accent"), `📁 ${data.directory}`),
    h("div", { class: "sub" }, [
      t("reading.batchSummary", {
        ok: data.succeeded,
        total: data.total_files,
        failed: data.failed,
        skipped: data.skipped,
      }),
      t("reading.batchConcurrency", { n: data.max_concurrency }),
      data.cost ? `${tokens(data.cost)} ${t("meta.tokens")} · ${fmt(data.cost.seconds, 1)} ${t("meta.seconds")}` : "",
    ].filter(Boolean).join(" · ")));
  const fileRows = h("details", { class: "folded", open: data.failed > 0 },
    h("summary", {}, `${t("reading.batchFiles")} (${data.items.length})`),
    h("div", { class: "folded-body" }, data.items.map((item) => h("div", { class: "item" },
      h("div", {},
        badge(item.error ? "failed" : item.skipped ? "skipped" : item.kind || "ok",
          item.error ? "bad" : item.skipped ? "warn" : "good"),
        " ", h("span", { class: "mono" }, item.path)),
      h("div", { class: "sub" }, item.error
        ? item.error
        : item.skipped
          ? t("reading.batchSkipped")
          : `${item.title || ""} · ${t("reading.passages", { n: item.passages })} · ${t("common.count", { n: item.formed })}`)))));
  const libId = data.target_library ? data.target_library.id : null;
  const formed = data.formed.map((u, i) => renderFormedUnit(u, i, libId));
  const parts = [
    data.target_library ? h("div", { class: "sub" }, badge(t("lib.savedTo", { name: data.target_library.name }), "lib-badge")) : "",
    header, fileRows, h("h4", {}, t("compare.formed")),
    formed.length ? h("div", { class: "learned-list" }, formed) : h("p", { class: "muted" }, t("compare.nothingFormed"))];
  if (data.rejected.length) {
    parts.push(h("details", { class: "folded" },
      h("summary", {}, `${t("formation.rejected")} (${data.rejected.length})`),
      h("div", { class: "folded-body" }, data.rejected.map((r) => h("div", { class: "item" },
        h("div", { class: "text" }, r.text), h("div", { class: "sub" }, r.reason))))));
  }
  if (data.errors && data.errors.length) {
    parts.push(h("h4", {}, t("reading.errors")));
    parts.push(data.errors.map((x) => h("div", { class: "sub muted" }, x)));
  }
  if (data.decisions.length) {
    parts.push(h("h4", {}, t("compare.decisions")));
    parts.push(decisionsTable(data.decisions));
  }
  return h("div", {}, parts);
}

// What one reading produced: the formed units, the rejected ones, and admission decisions.
function renderReadingOutcome(data) {
  const doc = data.document;
  const header = h("div", { class: "item" },
    h("div", {}, badge(doc.kind, "accent"), `📄 ${doc.title}`),
    h("div", { class: "sub" }, [t("reading.passages", { n: doc.passages }),
      doc.published ? `${t("drawer.sourceTime")} ${doc.published}` : "", doc.source || "", data.cost ? `${tokens(data.cost)} ${t("meta.tokens")} · ${fmt(data.cost.seconds, 1)} ${t("meta.seconds")}` : ""]
      .filter(Boolean).join(" · ")));
  const libId = data.target_library ? data.target_library.id : null;
  const formed = data.formed.map((u, i) => renderFormedUnit(u, i, libId));
  const parts = [
    data.target_library ? h("div", { class: "sub" }, badge(t("lib.savedTo", { name: data.target_library.name }), "lib-badge")) : "",
    header, h("h4", {}, t("compare.formed")),
    formed.length ? h("div", { class: "learned-list" }, formed) : h("p", { class: "muted" }, t("compare.nothingFormed"))];
  if (data.rejected.length) {
    parts.push(h("details", { class: "folded" },
      h("summary", {}, `${t("formation.rejected")} (${data.rejected.length})`),
      h("div", { class: "folded-body" }, data.rejected.map((r) => h("div", { class: "item" },
        h("div", { class: "text" }, r.text), h("div", { class: "sub" }, r.reason))))));
  }
  if (data.errors && data.errors.length) {
    parts.push(h("h4", {}, t("reading.errors")));
    parts.push(data.errors.map((x) => h("div", { class: "sub muted" }, x)));
  }
  if (data.decisions.length) {
    parts.push(h("h4", {}, t("compare.decisions")));
    parts.push(decisionsTable(data.decisions));
  }
  return h("div", {}, parts);
}

// --- skills ------------------------------------------------------------------------------------

function skillKind() {
  return $("#sk-kind button.active").dataset.kind;
}

function setSkillKind(kind) {
  document.querySelectorAll("#sk-kind button").forEach((b) => b.classList.toggle("active", b.dataset.kind === kind));
  document.querySelectorAll(".sk-input").forEach((el) => el.classList.toggle("hidden", el.dataset.kind !== kind));
}

async function loadSkills() {
  const kind = skillKind();
  const body = { kind };
  if (kind === "path") body.path = $("#sk-path").value.trim();
  if (kind === "url") body.url = $("#sk-url").value.trim();
  if (kind === "file") {
    const file = $("#sk-file").files[0];
    if (!file) return toast(t("skills.needInput"), true);
    if (file.size > 20 * 1024 * 1024) return toast(t("reading.fileTooLarge"), true);
    body.filename = file.name;
    body.data_base64 = await fileAsBase64(file);
  }
  if ((kind === "path" && !body.path) || (kind === "url" && !body.url)) return toast(t("skills.needInput"), true);
  const data = await busy($("#sk-load"), () => api("/api/skills/load", body), $("#sk-load-note"));
  if (!data) return;
  state.skills = data.skills.map((s) => ({ ...s, checked: data.skills.length === 1 }));
  state.skillResults = [];
  $("#sk-filter").value = "";
  renderSkills();
  renderSkillResults();
}

function shownSkills() {
  const q = $("#sk-filter").value.trim().toLowerCase();
  return (state.skills || []).filter((s) => !q || `${s.name} ${s.description}`.toLowerCase().includes(q));
}

function renderSkills() {
  if (!state.skills) return;
  $("#sk-picker").classList.remove("hidden");
  $("#sk-list").replaceChildren(...shownSkills().map((s) => h("label", { class: "sk-item" },
    h("input", {
      type: "checkbox", checked: s.checked, disabled: state.skillsRunning,
      onchange: (e) => { s.checked = e.target.checked; renderSkillCount(); },
    }),
    h("div", {},
      h("strong", {}, s.name),
      s.description ? h("div", { class: "sub" }, short(s.description, 240)) : "",
      h("div", { class: "sub" }, [t("skills.size", { n: s.references.length, chars: s.chars }), s.location].join(" · "))))));
  renderSkillCount();
}

function renderSkillCount() {
  const shown = shownSkills();
  const checked = shown.filter((s) => s.checked).length;
  $("#sk-all").checked = shown.length > 0 && checked === shown.length;
  $("#sk-all").indeterminate = checked > 0 && checked < shown.length;
  $("#sk-all").disabled = Boolean(state.skillsRunning);
  $("#sk-count").textContent = t("skills.selected", { n: state.skills.filter((s) => s.checked).length, total: state.skills.length });
}

// One request per skill, so each result shows as it arrives and one failure does not lose the rest.
async function learnSkills() {
  const picked = (state.skills || []).filter((s) => s.checked);
  if (!picked.length) return toast(t("skills.needSelection"), true);
  let target = readLibraryTarget($("#sk-lib-target"));
  if (!target) return;
  const createdNew = Boolean(target.new_library);
  const options = {
    references: $("#sk-references").checked,
    whole: $("#sk-whole").checked,
    maintain: $("#sk-maintain").checked,
    project: $("#sk-project").value || null,
    task_family: $("#sk-family").value.trim() || null,
    focus: $("#sk-focus").value.trim(),
  };
  const run = $("#sk-run");
  const note = $("#sk-note");
  state.skillsRunning = true;
  state.skillResults = [];
  run.disabled = $("#sk-load").disabled = true;
  note.classList.remove("error");
  renderSkills();
  renderSkillResults();
  for (const [i, s] of picked.entries()) {
    note.textContent = t("skills.busy", { i: i + 1, n: picked.length, name: s.name });
    try {
      const request = { ...options, ...target, files: s.files, location: s.location, folder: s.folder };
      // Each skill takes an equal part of the bar, split between reading and review.
      const share = (f, stage) => (i + (stage === "review" ? 0.6 + 0.4 * f : 0.6 * f)) / picked.length;
      const data = await withProgress($("#sk-progress"),
        (id) => api("/api/skills/learn", { ...request, progress_id: id }),
        { prefix: `${i + 1}/${picked.length}`, share });
      // If the first skill created a new library, reuse it for subsequent skills in this batch.
      if (target.new_library && data.target_library) {
        target = { library_id: data.target_library.id };
      }
      state.skillResults.push({ name: s.name, data });
      s.checked = false;
    } catch (err) {
      state.skillResults.push({ name: s.name, error: err.message });
    }
    renderSkillResults();
  }
  note.textContent = "";
  state.skillsRunning = false;
  run.disabled = $("#sk-load").disabled = false;
  if (createdNew && target.library_id) {
    $("#sk-lib-target").dataset.mode = "existing";
    $("#sk-lib-target").dataset.defaultId = target.library_id;
    await loadLibraries();
  }
  renderSkills();
  refreshStatus();
}

function renderSkillResults() {
  $("#sk-result").replaceChildren(...(state.skillResults || []).map((r) => h("div", { class: "sk-result" },
    r.error ? h("div", { class: "item" }, h("strong", {}, r.name), h("div", { class: "sub" }, `${t("error.generic")}: ${r.error}`))
      : renderReadingOutcome(r.data))));
}

// --- formation -------------------------------------------------------------

const TRAJECTORY_BATCH = 50;

// The library's stored episodes; selections are kept by id across filtering.
async function loadTrajectories() {
  const query = new URLSearchParams();
  for (const [key, id] of [["library_id", "tr-library"], ["outcome", "tr-outcome"], ["project", "tr-project"], ["q", "tr-q"]]) {
    const el = $(`#${id}`);
    const value = el ? el.value.trim() : "";
    if (value) query.set(key, value);
  }
  const request = (state.trajectoryRequest || 0) + 1;
  state.trajectoryRequest = request;
  try {
    const data = await api(`/api/trajectories?${query}`);
    if (request !== state.trajectoryRequest) return;
    state.trajectories = data.trajectories;
  } catch (err) {
    return toast(`${t("error.generic")}: ${err.message}`, true);
  }
  renderTrajectories();
}

function shownTrajectories() {
  const unformed = $("#tr-unformed").checked;
  return (state.trajectories || []).filter((x) => !unformed || !x.units);
}

// Only what is on screen is formed, so a filter never leaves hidden rows selected.
function pickedTrajectories() {
  return shownTrajectories().filter((x) => state.picked.has(x.id));
}

function renderTrajectories() {
  if (!state.trajectories) return;
  const shown = shownTrajectories();
  $("#tr-list").replaceChildren(...(shown.length ? shown.map((x) => {
    const project = state.projects.find((p) => p.id === x.project);
    return h("label", { class: "sk-item" },
      h("input", {
        type: "checkbox", checked: state.picked.has(x.id),
        onchange: (e) => { state.picked[e.target.checked ? "add" : "delete"](x.id); renderTrajectoryCount(); },
      }),
      h("div", {},
        h("div", {}, tag("outcome", x.outcome), h("strong", {}, short(x.task, 200))),
        h("div", { class: "sub" }, [t("formation.steps", { n: x.steps }), x.task_family, project && project.name,
          new Date(x.created_at).toLocaleString(), x.units ? t("formation.cited", { n: x.units }) : ""]
          .filter(Boolean).join(" · "))));
  }) : [h("p", { class: "muted" }, t("formation.none"))]));
  renderTrajectoryCount();
}

function renderTrajectoryCount() {
  const shown = shownTrajectories();
  const n = pickedTrajectories().length;
  $("#tr-all").checked = shown.length > 0 && n === shown.length;
  $("#tr-all").indeterminate = n > 0 && n < shown.length;
  $("#tr-count").textContent = t("formation.selected", { n, total: shown.length });
}

async function formTrajectories() {
  const ids = pickedTrajectories().map((x) => x.id);
  if (!ids.length) return toast(t("formation.needSelection"), true);
  if (ids.length > TRAJECTORY_BATCH) return toast(t("formation.tooMany", { n: TRAJECTORY_BATCH }), true);
  const target = readLibraryTarget($("#tr-lib-target"));
  if (!target) return;
  // The list is oldest-last; form in the order the episodes happened.
  const body = {
    ids: ids.reverse(),
    source_library_id: $("#tr-library")?.value || null,
    maintain: $("#tr-maintain").checked,
    ...target,
  };
  const data = await withProgress($("#tr-progress"), (id) =>
    busy($("#tr-run"), () => api("/api/trajectories/form", { ...body, progress_id: id }), $("#tr-note")));
  if (!data) return;
  state.formation = data;
  state.picked.clear();
  if (target.new_library) {
    $("#tr-lib-target").dataset.mode = "existing";
    if (data.target_library) $("#tr-lib-target").dataset.defaultId = data.target_library.id;
    await loadLibraries();
  }
  renderFormationResult();
  loadTrajectories();
  refreshStatus();
}

function renderFormationResult() {
  if (!state.formation) return;
  const errors = state.formation.errors || [];
  $("#tr-result").replaceChildren(renderFormation(state.formation),
    ...errors.map((x) => h("div", { class: "sub muted" }, x)));
}

// --- retrieval -------------------------------------------------------------------------------

async function runSearch() {
  const query = $("#rt-query").value.trim();
  if (!query) return $("#rt-query").focus();
  const library_ids = selectedLibraryIds("retrieval");
  const body = { query, project: $("#rt-project").value || null, library_ids, plan: $("#rt-plan").checked };
  const steps = new SearchSteps($("#rt-steps"));
  state.search = null;
  $("#rt-result").replaceChildren();
  const data = await busy($("#rt-run"), async () => {
    let result = null;
    try {
      await streamApi("/api/search/stream", body, (event) => {
        if (event.type === "result") result = event.data;
        else if (event.type === "error") throw new Error(event.message);
        else steps.add(event);
      });
    } finally {
      steps.stop();
    }
    return result;
  });
  if (!data) return;
  state.search = data;
  renderSearch();
}

// The retrieval debugger's steps, built as the server reports them: each step shows its
// elapsed time while it runs, the model calls made in it (prompt, reasoning, output) and,
// once done, what it found. Elements are updated in place, so an opened fold stays open.
class SearchSteps {
  constructor(box) {
    this.list = h("ol", { class: "trace" });
    this.steps = {};
    this.calls = {};
    this.n = 0;
    box.replaceChildren(h("div", { class: "card" }, h("h3", {}, t("retrieval.steps")), this.list));
    this.timer = setInterval(() => this.tick(), 200);
  }

  stop() {
    clearInterval(this.timer);
    for (const step of Object.values(this.steps)) {
      if (step.started && !step.done) step.time.textContent = "";
    }
  }

  tick() {
    const now = performance.now();
    for (const step of Object.values(this.steps)) {
      if (step.started && !step.done) step.time.textContent = `${((now - step.started) / 1000).toFixed(1)} s`;
    }
    for (const call of Object.values(this.calls)) {
      if (!call.done) call.time.textContent = `${((now - call.started) / 1000).toFixed(1)} s`;
    }
  }

  step(stage, again) {
    const key = again ? `${stage}:again` : stage;
    if (this.steps[key]) return this.steps[key];
    const title = t(`retrieval.step.${stage}${again ? "Again" : ""}`);
    const sum = h("span", { class: "trace-sum" });
    const time = h("span", { class: "trace-sum" });
    const icon = h("span", { class: "dots" }, h("i"), h("i"), h("i"));
    const body = h("div", { class: "trace-body" });
    const step = { sum, time, icon, body, started: performance.now(), done: false };
    this.list.append(h("li", { class: "trace-step" }, h("details", { open: true },
      h("summary", {}, h("span", { class: "trace-n" }, ++this.n), h("span", { class: "trace-title" }, title),
        icon, sum, time),
      body)));
    this.steps[key] = step;
    this.current = step;
    return step;
  }

  finish(step, seconds, summary, ...content) {
    step.done = true;
    step.icon.remove();
    step.sum.textContent = summary || "";
    step.time.textContent = seconds == null ? "" : `${fmt(seconds, 1)} s`;
    step.body.append(...content.filter(Boolean));
  }

  add(e) {
    if (e.type === "model") return this.model(e);
    if (e.type !== "stage") return;
    if (e.stage === "query") {
      const q = e.query;
      const rows = ["task", "points", "subgoal", "next_action", "symptoms", "observations", "help"]
        .filter((k) => (Array.isArray(q[k]) ? q[k].length : q[k]))
        .flatMap((k) => [h("dt", {}, t(`retrieval.q.${k}`)),
          h("dd", {}, Array.isArray(q[k]) ? h("ol", { class: "plain-list" }, q[k].map((x) => h("li", {}, x))) : q[k])]);
      const step = this.step("query");
      return this.finish(step, null, q.points.length ? t("retrieval.pointsN", { n: q.points.length }) : "",
        h("dl", { class: "kv" }, rows));
    }
    const step = this.step(e.stage, e.again);
    if (e.status !== "done") return;
    if (e.stage === "plan") {
      return this.finish(step, e.seconds,
        e.points.length ? t("retrieval.pointsN", { n: e.points.length }) : t("retrieval.pointsNone"),
        e.points.length ? h("ol", { class: "plain-list" }, e.points.map((p) => h("li", {}, p))) : null);
    }
    if (e.stage === "retrieve") {
      const sources = Object.entries(e.sources || {}).map(([k, v]) => `${k} ${v}`).join(" · ");
      return this.finish(step, e.seconds, t("retrieval.retrievedN", { n: e.count }),
        sources ? h("div", { class: "sub muted" }, sources) : null);
    }
    if (e.stage === "select") {
      return this.finish(step, e.seconds,
        `${label("retrieval", e.decision)} · ${t("retrieval.selectedN", { s: e.selected.length, e: e.excluded.length })}`,
        e.reason ? h("p", { class: "muted" }, e.reason) : null,
        e.selected.map((x) => h("div", { class: "item" },
          h("div", {}, badge(t("retrieval.selected"), "selected"), " ", h("span", { class: "unit-title" }, x.title)),
          x.adapted ? h("div", { class: "sub" }, `${t("retrieval.adaptedAs")}: ${x.adapted}`) : null)),
        e.excluded.length ? h("details", { class: "raw" },
          h("summary", {}, `${t("retrieval.excluded")} (${e.excluded.length})`),
          e.excluded.map((x) => h("div", { class: "item" },
            h("div", {}, badge(t("retrieval.excluded"), "excluded"), " ", h("span", { class: "unit-title" }, x.title)),
            h("div", { class: "sub" }, x.why)))) : null);
    }
    if (e.stage === "adapt") {
      return this.finish(step, e.seconds, t("retrieval.adapter", { a: e.adapter, n: e.items }));
    }
  }

  model(e) {
    if (e.phase === "start") {
      const reasoning = h("pre", { class: "block" });
      const output = h("pre", { class: "block" }, t("retrieval.waiting"));
      const time = h("span", { class: "tool-meta" });
      const reasoningBox = h("div", { class: "hidden" }, h("div", { class: "sub muted" }, t("retrieval.reasoning")), reasoning);
      const call = { reasoning, reasoningBox, output, time, started: performance.now(), done: false };
      this.calls[e.id] = call;
      const host = (this.current || this.step(e.stage)).body;
      host.append(h("details", { class: "raw", open: true },
        h("summary", {}, `${t("retrieval.model")} #${e.id} · ${e.model || ""} `, time),
        h("details", { class: "raw" }, h("summary", {}, t("retrieval.prompt")),
          h("pre", {}, e.system ? `[system]\n${e.system}\n\n[user]\n${e.prompt}` : e.prompt)),
        reasoningBox,
        h("div", { class: "sub muted" }, t("retrieval.response")), output));
      return;
    }
    const call = this.calls[e.id];
    if (!call) return;
    call.done = true;
    call.time.textContent = e.seconds == null ? "" : `${fmt(e.seconds, 1)} s`;
    if (e.reasoning) {
      call.reasoning.textContent = e.reasoning;
      call.reasoningBox.classList.remove("hidden");
    }
    call.output.textContent = e.error ? `${t("error.generic")}: ${e.error}` : (e.response || "—");
    if (e.error) call.output.classList.add("error");
  }
}

function renderSearch() {
  const d = state.search;
  if (!d) return;
  const outcomeKey = (v) => v.replace(/\s+/g, "_");
  $("#rt-result").replaceChildren(
    h("div", { class: "card" }, h("h3", {}, t("retrieval.candidates")),
      d.not_reached ? h("p", { class: "muted" }, t("retrieval.notReached", { n: d.not_reached })) : "",
      d.candidates.length ? table(["#", t("col.outcome"), t("col.score"), t("col.source"), t("col.guidance"), t("col.reason")],
        d.candidates.map((c, i) => h("tr", {
          class: "clickable",
          tabindex: "0",
          onclick: () => openUnit(c.id, c.library_id),
          onkeydown: (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); openUnit(c.id, c.library_id); } },
        },
          h("td", { class: "num" }, i + 1),
          h("td", {}, badge(label("retrieval", outcomeKey(c.outcome)), c.outcome === "selected" ? "selected" : c.outcome === "excluded" ? "excluded" : "")),
          h("td", { class: "num" }, fmt(c.score, 4)), h("td", {}, c.source),
          h("td", { class: "text" }, h("div", { class: "unit-title" }, libBadge(c.library_id, c.library_name), " ", c.title), short(c.text),
            h("div", { class: "sub muted" }, short(c.when, 100))),
          h("td", { class: "muted" }, c.why || "")))) : h("p", { class: "muted" }, t("retrieval.none"))),
    h("div", { class: "card" }, h("h3", {}, t("retrieval.decision")),
      h("p", {}, badge(label("retrieval", d.decision), d.decision === "use" ? "good" : "flag"), d.reason || "", d.explored ? badge(t("retrieval.explored")) : ""),
      h("h3", {}, t("retrieval.final")), h("pre", { class: "block" }, d.guidance.rendered || "—")),
  );
}

// --- batch evaluation ------------------------------------------------------------------------

const EVAL_JOB_KEY = "agentexp.evalJob";

async function pollEvalJob(job) {
  const button = $("#ev-run");
  const progress = $("#ev-progress");
  button.disabled = true;
  progress.classList.remove("hidden");
  sessionStorage.setItem(EVAL_JOB_KEY, job.id);
  try {
    let current = job;
    while (current.status === "running") {
      const pctDone = current.total ? Math.round((current.done / current.total) * 100) : 0;
      $(".bar span", progress).style.width = `${pctDone}%`;
      $(":scope > .muted", progress).textContent = t("eval.progress", current);
      await new Promise((resolve) => setTimeout(resolve, 800));
      current = await api(`/api/eval/${encodeURIComponent(current.id)}`);
    }
    sessionStorage.removeItem(EVAL_JOB_KEY);
    if (current.status === "failed") throw new Error(current.error);
    state.eval = current.result;
    renderEval();
    refreshStatus();
  } catch (err) {
    sessionStorage.removeItem(EVAL_JOB_KEY);
    toast(`${t("eval.failed")}: ${err.message}`, true);
  } finally {
    button.disabled = false;
    progress.classList.add("hidden");
  }
}

async function runEval() {
  const tasks = $("#ev-tasks").value.split("\n").map((line) => line.trim()).filter(Boolean).map((line) => {
    const sep = line.indexOf("||");
    if (sep === -1) return { task: line, reference: "" };
    return { task: line.slice(0, sep).trim(), reference: line.slice(sep + 2).trim() };
  }).filter((x) => x.task);
  if (!tasks.length) return $("#ev-tasks").focus();
  const repeats = Number($("#ev-repeats").value) || 1;
  const library_ids = selectedLibraryIds("eval");
  const button = $("#ev-run");
  const job = await busy(button, () => api("/api/eval", { tasks, repeats, library_ids }));
  if (!job) return;
  await pollEvalJob(job);
}

async function resumeEvalIfRunning() {
  const jobId = sessionStorage.getItem(EVAL_JOB_KEY);
  if (!jobId) return;
  try {
    const job = await api(`/api/eval/${encodeURIComponent(jobId)}`);
    if (job.status === "running") {
      pollEvalJob(job);
    } else {
      sessionStorage.removeItem(EVAL_JOB_KEY);
      if (job.status === "finished" && job.result) {
        state.eval = job.result;
        renderEval();
      }
    }
  } catch {
    sessionStorage.removeItem(EVAL_JOB_KEY);
  }
}

function renderEval() {
  const d = state.eval;
  if (!d) return;
  const s = d.success;
  const stat = (label, value, bar) => h("div", { class: "stat" }, h("div", { class: "label" }, label),
    h("div", { class: "value" }, value), bar !== undefined ? h("div", { class: "bar" }, h("span", { style: `width:${Math.round(bar * 100)}%` })) : "");
  const tr = d.transitions;
  const group = (key, label) => h("div", { class: "stat" }, h("div", { class: "label" }, `${label} (${tr[key].length})`),
    h("ul", {}, tr[key].map((x) => h("li", {}, short(x, 90)))));
  $("#ev-result").replaceChildren(
    h("div", { class: "stats" },
      stat(t("eval.with"), pct(s.a), s.a), stat(t("eval.without"), pct(s.b), s.b),
      stat(t("eval.diff"), `${s.difference >= 0 ? "+" : ""}${fmt(s.difference)}${s.stderr !== null ? ` ± ${fmt(s.stderr)}` : ""}`),
      stat(t("eval.n"), s.n)),
    h("div", { class: "card", style: "margin-top:14px" }, h("div", { class: "transitions" },
      group("only_with", t("eval.onlyWith")), group("only_without", t("eval.onlyWithout")),
      group("both", t("eval.both")), group("neither", t("eval.neither")))),
    h("div", { class: "card" }, h("h3", {}, t("eval.cost")),
      table(["", t("eval.llmCalls"), t("meta.tokens"), t("meta.seconds")], [
        ["with", d.cost_with], ["without", d.cost_without],
      ].map(([name, c]) => h("tr", {}, h("td", {}, name === "with" ? t("compare.with") : t("compare.without")),
        h("td", { class: "num" }, c.llm_calls), h("td", { class: "num" }, tokens(c)), h("td", { class: "num" }, fmt(c.seconds, 1)))))),
    h("div", { class: "card" }, h("h3", {}, t("eval.runs")),
      table([t("col.task"), "", t("col.success")], d.runs.map((r) => h("tr", {},
        h("td", {}, short(r.task, 120)), h("td", {}, r.condition === "with" ? t("compare.with") : t("compare.without")),
        h("td", {}, tag("outcome", r.success ? "success" : "failure")))))),
  );
}

// --- settings ------------------------------------------------------------------------------
// The model, embedder, and library file the app serves. Saving opens them and switches the
// whole app over; API keys entered here stay in the server process and are never shown again.

state.settings = null;

async function loadSettings() {
  try {
    state.settings = await api("/api/settings");
    fillSettings();
    markDirty(false);
  } catch (err) {
    toast(err.message, true);
  }
}

function fillOptions(select, providers, value) {
  const names = Object.keys(providers);
  if (value && !names.includes(value)) names.push(value);  // an embedded app's own model
  select.replaceChildren(...names.map((n) => h("option", { value: n }, t(`provider.${n}`) === `provider.${n}` ? n : t(`provider.${n}`))));
  select.value = value || names[0];
}

function fillSettings() {
  const data = state.settings;
  if (!data) return;
  const s = data.settings;
  $("#st-llm-provider").value = s.llm_provider;  // renderSettings rebuilds the options
  $("#st-emb-provider").value = s.embedder_provider;
  const llmDefault = (data.llm_defaults || {})[s.llm_provider] || {};
  $("#st-llm-model").value = s.llm_model || llmDefault.model || "";
  $("#st-llm-url").value = s.llm_base_url || llmDefault.base_url || "";
  $("#st-llm-concurrency").value = s.llm_max_concurrency || 4;
  state.llmProvider = s.llm_provider;
  $("#st-emb-model").value = s.embedder_model;
  $("#st-emb-url").value = s.embedder_base_url;
  $("#st-library-dir").value = s.library_dir || "library";
  $("#st-db").value = s.db;
  $("#st-judge").checked = s.judge_support;
  $("#st-judge-selection").checked = s.judge_selection;
  $("#st-adapter").value = s.adapter || "strategy_synthesis";
  $("#st-search-provider").value = s.search_provider || "tavily";
  $("#st-search-results").value = s.search_max_results;
  $("#st-read-units").value = s.reading_max_units;
  $("#st-read-calls").value = s.reading_max_windows;
  $("#st-search-key").value = "";
  $("#st-llm-key").value = "";
  $("#st-emb-key").value = "";
  $("#st-reindex").classList.add("hidden");
  $("#st-test-result").textContent = "";
  renderSettings();
  if (typeof renderMaintenance === "function") renderMaintenance();
}

function renderSettings() {
  const data = state.settings;
  if (!data) return;
  // Option labels follow the language; keep what is selected.
  fillOptions($("#st-llm-provider"), data.llm_providers, $("#st-llm-provider").value || data.settings.llm_provider);
  fillOptions($("#st-emb-provider"), data.embedder_providers, $("#st-emb-provider").value || data.settings.embedder_provider);
  const search = $("#st-search-provider");
  fillOptions(search, data.search_providers, search.options.length ? search.value : data.settings.search_provider || "tavily");
  const adapterEl = $("#st-adapter");
  if (adapterEl) {
    const adapterNames = [...(data.adapters || ["direct", "strategy_synthesis"])];
    const current = adapterEl.options.length ? adapterEl.value : (data.settings.adapter || "strategy_synthesis");
    if (current && !adapterNames.includes(current)) adapterNames.push(current);
    adapterEl.replaceChildren(...adapterNames.map((n) => h("option", { value: n }, t(`adapter.${n}`) === `adapter.${n}` ? n : t(`adapter.${n}`))));
    adapterEl.value = current || adapterNames[0];
  }
  const editable = data.editable;
  $("#st-readonly").classList.toggle("hidden", editable);
  document.querySelectorAll("#tab-settings input, #tab-settings select, #st-save, #st-reset, #st-reindex-btn")
    .forEach((el) => { el.disabled = !editable; });
  $("#st-library-dir-state").replaceChildren(
    ...(data.library_dir_resolved
      ? [
          h("span", { class: "mono" }, data.library_dir_resolved),
          " · ",
          data.library_dir_exists ? t("settings.dirExists") : t("settings.dirNew"),
        ]
      : []));
  $("#st-db-state").replaceChildren(
    h("span", { class: "mono" }, data.db_resolved),
    " · ",
    data.db_exists ? t("settings.dbExists") : t("settings.dbNew"));
  const recent = data.settings.recent.filter((r) => r !== data.settings.db);
  $("#st-recent").replaceChildren(...recent.map((r) => h("option", { value: r })));
  $("#st-recent-chips").replaceChildren(...(recent.length ? [h("span", { class: "muted" }, t("settings.recent"))] : []),
    ...recent.map((r) => h("button", { class: "chip mono", type: "button", title: r,
      onclick: () => { $("#st-db").value = r; markDirty(); } }, r.split(/[\\/]/).pop())));
  renderKeyState();
  renderSettingsLibraries();
}

function renderKeyState() {
  const data = state.settings;
  if (!data) return;
  const show = (providers, provider, nameEl, stateEl, row) => {
    const key = providers[provider];
    if (row) row.classList.toggle("hidden", !key);
    nameEl.textContent = key || "";
    if (!key) { stateEl.textContent = t("settings.noKey"); stateEl.className = "setting-note"; return; }
    const set = data.keys[key];
    stateEl.textContent = set ? t("settings.keySet") : t("settings.keyMissing");
    stateEl.className = "setting-note " + (set ? "ok" : "bad");
  };
  show(data.llm_providers, $("#st-llm-provider").value, $("#st-llm-keyname"), $("#st-llm-keystate"));
  show(data.embedder_providers, $("#st-emb-provider").value, $("#st-emb-keyname"), $("#st-emb-keystate"), $("#st-emb-key-row"));
  $("#st-search-count-row").classList.remove("hidden");
  show(data.search_providers, $("#st-search-provider").value, $("#st-search-keyname"), $("#st-search-keystate"), $("#st-search-key-row"));
}

function markDirty(dirty = true) {
  state.settingsDirty = dirty;
  $("#st-saved").textContent = dirty ? t("settings.unsaved") : "";
  $("#st-saved").className = "setting-note" + (dirty ? " warn-text" : "");
}

function settingsBody(reindex = false) {
  const data = state.settings;
  const keys = {};
  const llmKey = data.llm_providers[$("#st-llm-provider").value];
  const embKey = data.embedder_providers[$("#st-emb-provider").value];
  if (llmKey && $("#st-llm-key").value.trim()) keys[llmKey] = $("#st-llm-key").value.trim();
  if (embKey && $("#st-emb-key").value.trim()) keys[embKey] = $("#st-emb-key").value.trim();
  const searchKey = data.search_providers[$("#st-search-provider").value];
  if (searchKey && $("#st-search-key").value.trim()) keys[searchKey] = $("#st-search-key").value.trim();
  const results = Math.round(Number($("#st-search-results").value));
  const within = (el, max, fallback) => {
    const n = Math.round(Number($(el).value));
    return n >= 1 && n <= max ? n : fallback;
  };
  const concurrency = Math.round(Number($("#st-llm-concurrency").value));
  return {
    settings: {
      ...data.settings,
      library_dir: $("#st-library-dir").value.trim() || "library",
      db: $("#st-db").value.trim(),
      llm_provider: $("#st-llm-provider").value,
      llm_model: $("#st-llm-model").value.trim(),
      llm_base_url: $("#st-llm-url").value.trim(),
      llm_max_concurrency: concurrency >= 1 && concurrency <= 32 ? concurrency : 4,
      embedder_provider: $("#st-emb-provider").value,
      embedder_model: $("#st-emb-model").value.trim(),
      embedder_base_url: $("#st-emb-url").value.trim(),
      judge_support: $("#st-judge").checked,
      judge_selection: $("#st-judge-selection").checked,
      adapter: $("#st-adapter").value || "strategy_synthesis",
      search_provider: $("#st-search-provider").value,
      search_max_results: results >= 1 && results <= 10 ? results : 5,
      reading_max_units: within("#st-read-units", 100, data.settings.reading_max_units),
      reading_max_windows: within("#st-read-calls", 200, data.settings.reading_max_windows),
    },
    api_keys: keys,
    reindex,
  };
}

async function testModel() {
  const out = $("#st-test-result");
  out.className = "setting-note";
  out.textContent = t("settings.testing");
  $("#st-test").disabled = true;
  try {
    const r = await api("/api/settings/test", settingsBody());
    out.textContent = r.ok ? t("settings.testOk", { seconds: r.seconds.toFixed(1), reply: r.reply }) : r.error;
    out.className = "setting-note " + (r.ok ? "ok" : "bad");
  } catch (err) {
    out.textContent = err.message;
    out.className = "setting-note bad";
  } finally {
    $("#st-test").disabled = false;
  }
}

async function saveSettings(reindex) {
  const button = reindex ? $("#st-reindex-btn") : $("#st-save");
  button.disabled = true;
  $("#st-saved").textContent = t("settings.applying");
  try {
    const data = await api("/api/settings", settingsBody(reindex));
    state.settings = data;
    fillSettings();
    markDirty(false);
    const savedTo = [data.saved_to, data.keys_saved_to].filter(Boolean).join(", ");
    $("#st-saved").textContent = [savedTo && t("settings.saved", { path: savedTo }), data.note].filter(Boolean).join(" · ");
    toast(t("settings.applied"));
    // A new library or model: everything shown so far belonged to the old one.
    clearThread();
    state.session = { id: null, project: null };
    state.library = null; state.libraryTotal = null; state.experience = null; state.drawer = null;
    if (typeof resetMaintenanceState === "function") resetMaintenanceState();
    $("#drawer").classList.add("hidden"); $("#drawer-scrim").classList.add("hidden");
    loadProjects();
    loadSessions();
    loadLibraries();
    refreshStatus();
  } catch (err) {
    if (err.code === "embedder_mismatch") {
      $("#st-reindex").classList.remove("hidden");
      $("#st-saved").textContent = "";
    } else {
      $("#st-saved").className = "setting-note bad";
      $("#st-saved").textContent = `${t("error.generic")}: ${err.message}`;
    }
  } finally {
    button.disabled = false;
  }
}

// --- wiring ----------------------------------------------------------------------------------

const TABS = ["compare", "reading", "experience", "library", "formation", "skills", "dedup", "conflicts", "refine", "merge", "retire", "distill", "retrieval", "eval", "quality", "settings"];

// Sidebar menu groups fold open and shut; every group starts open and remembers being closed.
const NAV_CLOSED_KEY = "agentexp.navClosed";

function setNavGroupOpen(group, open) {
  group.classList.toggle("open", open);
  group.querySelector(".nav-group-toggle").setAttribute("aria-expanded", String(open));
  const closed = new Set(JSON.parse(localStorage.getItem(NAV_CLOSED_KEY) || "[]"));
  if (open) closed.delete(group.id); else closed.add(group.id);
  localStorage.setItem(NAV_CLOSED_KEY, JSON.stringify([...closed]));
}

function initNavGroups() {
  const closed = new Set(JSON.parse(localStorage.getItem(NAV_CLOSED_KEY) || "[]"));
  document.querySelectorAll(".nav-group.collapsible").forEach((group) => {
    if (closed.has(group.id)) setNavGroupOpen(group, false);
    group.querySelector(".nav-group-toggle").addEventListener("click", () =>
      setNavGroupOpen(group, !group.classList.contains("open")));
  });
}

function showTab(name) {
  if (state.tab === "settings" && name !== "settings" && state.settingsDirty) {
    if (!confirm(t("settings.unsavedLeave"))) return;
    markDirty(false);
  }
  document.querySelectorAll(".sidebar [data-tab]").forEach((b) => {
    const active = b.dataset.tab === name;
    b.classList.toggle("active", active);
    if (active) b.setAttribute("aria-current", "page");
    else b.removeAttribute("aria-current");
    const group = b.closest(".nav-group.collapsible");
    if (active && group && !group.classList.contains("open")) setNavGroupOpen(group, true);
  });
  document.querySelectorAll(".view").forEach((s) => s.classList.toggle("hidden", s.id !== `tab-${name}`));
  state.tab = name;
  renderPageTitle();
  if (name === "library") loadLibrary();
  if (name === "experience") loadExperience();
  if (name === "formation") loadTrajectories();
  if (name === "quality") loadQuality();
  if (name === "settings") loadSettings();
  if (typeof loadMaintenanceTab === "function") loadMaintenanceTab(name);
  if (location.hash.slice(1) !== name) history.replaceState(null, "", `#${name}`);
  closeSidebar();
}

function renderPageTitle() {
  const name = state.tab || "compare";
  $("#page-title").textContent = t(`tab.${name}`);
  $("#page-desc").textContent = t(`page.${name}`);
  document.title = `${t(`tab.${name}`)} · AgentExp`;
}

function openSidebar() {
  $("#app").classList.add("nav-open");
  $("#sidebar-open").setAttribute("aria-expanded", "true");
}
// The sidebar's width: dragged on its right edge, kept between visits, double-click resets it.
const SIDEBAR_W_KEY = "agentexp.sidebarWidth";
const SIDEBAR_W = { min: 200, max: 480 };

function setSidebarWidth(px, save = true) {
  const root = document.documentElement;
  if (px == null) {
    root.style.removeProperty("--sidebar-w");
    localStorage.removeItem(SIDEBAR_W_KEY);
  } else {
    px = Math.round(Math.min(SIDEBAR_W.max, Math.max(SIDEBAR_W.min, px)));
    root.style.setProperty("--sidebar-w", `${px}px`);
    if (save) localStorage.setItem(SIDEBAR_W_KEY, String(px));
  }
  $("#sidebar-resizer").setAttribute("aria-valuenow", String(Math.round($("#sidebar").getBoundingClientRect().width)));
}

function initSidebarResize() {
  const handle = $("#sidebar-resizer");
  const saved = Number(localStorage.getItem(SIDEBAR_W_KEY));
  setSidebarWidth(saved || null, false);
  handle.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;
    e.preventDefault();
    handle.setPointerCapture(e.pointerId);
    $("#app").classList.add("resizing");
    const left = $("#sidebar").getBoundingClientRect().left;
    const move = (ev) => setSidebarWidth(ev.clientX - left, false);
    const up = () => {
      handle.removeEventListener("pointermove", move);
      handle.removeEventListener("pointerup", up);
      handle.removeEventListener("pointercancel", up);
      $("#app").classList.remove("resizing");
      setSidebarWidth($("#sidebar").getBoundingClientRect().width);
    };
    handle.addEventListener("pointermove", move);
    handle.addEventListener("pointerup", up);
    handle.addEventListener("pointercancel", up);
  });
  handle.addEventListener("dblclick", () => setSidebarWidth(null));
  handle.addEventListener("keydown", (e) => {
    const step = e.shiftKey ? 40 : 10;
    const width = $("#sidebar").getBoundingClientRect().width;
    if (e.key === "ArrowLeft") setSidebarWidth(width - step);
    else if (e.key === "ArrowRight") setSidebarWidth(width + step);
    else if (e.key === "Home") setSidebarWidth(SIDEBAR_W.min);
    else if (e.key === "End") setSidebarWidth(SIDEBAR_W.max);
    else return;
    e.preventDefault();
  });
}

function closeSidebar() {
  $("#app").classList.remove("nav-open");
  $("#sidebar-open").setAttribute("aria-expanded", "false");
}

function rerender() {
  applyI18n();
  $("#lang span").textContent = LANG === "zh" ? "English" : "中文";
  renderPageTitle();
  renderSuggestions();
  fillProjectSelects();
  syncLibraryUI();
  renderHistory();
  state.turns.forEach((turn) => { applyI18n(turn.el); renderTurn(turn); });
  renderLibrary();
  renderExperience();
  renderDrawer();
  renderTrajectories();
  renderFormationResult();
  renderReadingResult();
  renderSkills();
  renderSkillResults();
  renderSearch();
  renderEval();
  if (state.quality) renderQuality();
  renderSettings();
  if (typeof renderMaintenance === "function") renderMaintenance();
  if (state.status) refreshStatus();
}

function init() {
  document.querySelectorAll(".sidebar [data-tab]").forEach((b) => b.addEventListener("click", () => showTab(b.dataset.tab)));
  $("#new-session").addEventListener("click", () => newSession());
  $("#project-add").addEventListener("click", () => openProjectDialog(null));
  $("#project-form").addEventListener("submit", saveProject);
  $("#pj-cancel").addEventListener("click", () => $("#project-dialog").close());
  $("#pj-delete").addEventListener("click", deleteProject);
  $("#cmp-project").addEventListener("change", (e) => {
    state.session.project = e.target.value || null;
    setCurrentProject(state.session.project);
    renderHistory();
  });
  $("#rd-project").addEventListener("change", (e) => { e.target.dataset.touched = "1"; });
  $("#sidebar-open").addEventListener("click", openSidebar);
  $("#sidebar-close").addEventListener("click", closeSidebar);
  $("#scrim").addEventListener("click", closeSidebar);
  $("#lang").addEventListener("click", () => { setLang(LANG === "zh" ? "en" : "zh"); rerender(); });
  $("#seed").addEventListener("click", async () => {
    const data = await busy($("#seed"), () => api("/api/seed", {}));
    if (data) { toast(t("seed.done", { formed: data.formed })); refreshStatus(); loadLibrary(); loadExperience(); }
  });
  const task = $("#cmp-task");
  task.addEventListener("input", autosize);
  task.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); if (!$("#cmp-run").disabled) runCompare(); }
  });
  $("#cmp-run").addEventListener("click", runCompare);
  const contrast = $("#cmp-contrast");
  contrast.checked = localStorage.getItem(CONTRAST_KEY) !== "off";
  contrast.addEventListener("change", () => localStorage.setItem(CONTRAST_KEY, contrast.checked ? "on" : "off"));
  const debouncedLibrary = debounce(() => loadLibrary(), 300);
  for (const id of ["lib-library", "lib-status", "lib-form", "lib-project"]) $(`#${id}`).addEventListener("change", () => { loadLibrary(); if (id === "lib-library") refreshStatus(); });
  for (const id of ["lib-family", "lib-q"]) {
    $(`#${id}`).addEventListener("input", debouncedLibrary);
    $(`#${id}`).addEventListener("keydown", (e) => e.key === "Enter" && loadLibrary());
  }
  $("#lib-refresh").addEventListener("click", () => loadLibrary());
  $("#lib-more").addEventListener("click", () => loadLibrary(true));
  $("#lib-admit").addEventListener("click", admitCandidatesBatch);
  $("#xp-library").addEventListener("change", () => { loadExperience(); refreshStatus(); });
  $("#xp-project").addEventListener("change", loadExperience);
  $("#xp-refresh").addEventListener("click", loadExperience);
  $("#q-review").addEventListener("click", reviewExperience);
  $("#q-refresh").addEventListener("click", loadQuality);
  $("#q-library").addEventListener("change", loadQuality);
  $("#q-project").addEventListener("change", loadQuality);
  for (const [btnSel, menuSel] of [["#cmp-libs-btn", "#cmp-libs-menu"], ["#rt-libs-btn", "#rt-libs-menu"], ["#ev-libs-btn", "#ev-libs-menu"]]) {
    const btn = $(btnSel);
    const menu = $(menuSel);
    if (btn && menu) {
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        const opening = menu.classList.contains("hidden");
        document.querySelectorAll(".lib-pick-menu").forEach((m) => m.classList.add("hidden"));
        menu.classList.toggle("hidden", !opening);
        btn.setAttribute("aria-expanded", String(opening));
      });
      menu.addEventListener("click", (e) => e.stopPropagation());
    }
  }
  document.addEventListener("click", () => {
    document.querySelectorAll(".lib-pick-menu").forEach((m) => m.classList.add("hidden"));
    document.querySelectorAll(".lib-pick-btn").forEach((b) => b.setAttribute("aria-expanded", "false"));
  });
  $("#st-lib-add").addEventListener("click", addRegisteredLibrary);
  $("#st-lib-scan").addEventListener("click", scanLibraryDirectory);
  $("#drawer-close").addEventListener("click", closeDrawer);
  $("#drawer-scrim").addEventListener("click", closeDrawer);
  document.addEventListener("keydown", (e) => {
    if (e.key !== "Escape") return;
    closeDrawer();
    closeSidebar();
  });
  state.picked = new Set();
  for (const id of ["tr-library", "tr-outcome", "tr-project"]) $(`#${id}`).addEventListener("change", () => { if (id === "tr-library") state.picked.clear(); loadTrajectories(); });
  $("#tr-q").addEventListener("input", debounce(loadTrajectories));
  $("#tr-refresh").addEventListener("click", loadTrajectories);
  $("#tr-unformed").addEventListener("change", renderTrajectories);
  $("#tr-all").addEventListener("change", (e) => {
    for (const x of shownTrajectories()) state.picked[e.target.checked ? "add" : "delete"](x.id);
    renderTrajectories();
  });
  $("#tr-run").addEventListener("click", formTrajectories);
  document.querySelectorAll("#rd-kind button").forEach((b) => b.addEventListener("click", () => setReadingKind(b.dataset.kind)));
  $("#rd-run").addEventListener("click", learnDocument);
  document.querySelectorAll("#sk-kind button").forEach((b) => b.addEventListener("click", () => setSkillKind(b.dataset.kind)));
  $("#sk-load").addEventListener("click", loadSkills);
  $("#sk-run").addEventListener("click", learnSkills);
  $("#sk-filter").addEventListener("input", renderSkills);
  $("#sk-all").addEventListener("change", (e) => { shownSkills().forEach((s) => { s.checked = e.target.checked; }); renderSkills(); });
  $("#rt-run").addEventListener("click", runSearch);
  $("#ev-run").addEventListener("click", runEval);
  $("#st-llm-provider").addEventListener("change", () => {
    // Swap in the new provider's model and base URL, unless the old ones were edited by hand.
    const defaults = (state.settings && state.settings.llm_defaults) || {};
    const before = defaults[state.llmProvider] || {};
    const after = defaults[$("#st-llm-provider").value] || {};
    for (const [id, field] of [["#st-llm-model", "model"], ["#st-llm-url", "base_url"]]) {
      const el = $(id);
      if (!el.value.trim() || el.value.trim() === (before[field] || "")) el.value = after[field] || "";
    }
    state.llmProvider = $("#st-llm-provider").value;
    $("#st-test-result").textContent = ""; renderKeyState(); markDirty();
  });
  $("#st-emb-provider").addEventListener("change", () => { renderKeyState(); markDirty(true); });
  $("#st-search-provider").addEventListener("change", () => { renderKeyState(); markDirty(true); });
  document.querySelectorAll("#tab-settings input").forEach((el) => el.addEventListener("input", () => markDirty(true)));
  $("#st-judge").addEventListener("change", () => markDirty(true));
  $("#st-judge-selection").addEventListener("change", () => markDirty(true));
  $("#st-db").addEventListener("input", () => { $("#st-reindex").classList.add("hidden"); });
  $("#st-test").addEventListener("click", testModel);
  $("#st-save").addEventListener("click", () => saveSettings(false));
  $("#st-reindex-btn").addEventListener("click", () => saveSettings(true));
  $("#st-reset").addEventListener("click", () => { fillSettings(); markDirty(false); });
  initNavGroups();
  initSidebarResize();
  if (typeof initMaintenance === "function") initMaintenance();
  window.addEventListener("hashchange", () => TABS.includes(location.hash.slice(1)) && showTab(location.hash.slice(1)));
  const start = location.hash.slice(1);
  state.tab = TABS.includes(start) ? start : "compare";
  state.session.project = state.currentProject;
  rerender();
  showTab(state.tab);
  refreshStatus();
  loadProjects();
  loadSessions();
  resumeEvalIfRunning();
}

init();
