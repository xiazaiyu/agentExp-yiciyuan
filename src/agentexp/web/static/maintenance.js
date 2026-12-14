// Maintenance UI: deduplication, conflict detection, refinement, merging, retirement, distillation.
// Uses DOM helpers (h, $, api, busy, toast, t, badge, tag, pct, fmt, short, unitLink, table) from app.js.
"use strict";

const MAINT_TABS = ["dedup", "conflicts", "refine", "merge", "retire", "distill"];

const maintState = {
  dedup: null,
  dedupPicked: new Set(),
  conflicts: null,
  refineMode: "unit",
  refineList: null,
  refineSelected: null,
  refineDraft: null,
  refineFeedback: "",
  refineAuto: null,
  mergeUnits: null,
  mergePicked: new Set(),
  mergeMode: "absorb",
  mergePreview: null,
  retireData: null,
  retirePicked: new Set(),
  distillData: null,
  distillPicked: new Set(),
  distillProposal: null,
  distillProposalIds: [],
};

function resetMaintenanceState() {
  maintState.dedup = null;
  maintState.dedupPicked.clear();
  maintState.conflicts = null;
  maintState.refineList = null;
  maintState.refineSelected = null;
  maintState.refineDraft = null;
  maintState.refineFeedback = "";
  maintState.refineAuto = null;
  maintState.mergeUnits = null;
  maintState.mergePicked.clear();
  maintState.mergePreview = null;
  maintState.retireData = null;
  maintState.retirePicked.clear();
  maintState.distillData = null;
  maintState.distillPicked.clear();
  maintState.distillProposal = null;
  maintState.distillProposalIds = [];
}

function maintLib(sel) {
  return ($(sel) && $(sel).value) || null;
}

function maintUnitCol(titleLabel, u, libId = null) {
  return h("div", { class: "pair-col" },
    h("h4", {},
      titleLabel,
      unitLink(u.id, libId),
      tag("state", u.status),
      badge(pct(u.reliability), u.reliability >= 0.6 ? "good" : "warn"),
      u.task_family ? badge(u.task_family, "scope-general") : ""),
    u.title ? h("div", { class: "unit-title" }, u.title) : "",
    h("div", { class: "text" }, short(u.text || "", 260)),
    u.when ? h("div", { class: "unit-when" }, `${t("xp.when")}: ${u.when}`) : "");
}

// ============================================================================================
// 1. Deduplication (经验去重)
// ============================================================================================

async function scanDedup() {
  const threshold = Number($("#dd-threshold").value) || 0.85;
  const project = $("#dd-project").value || null;
  const library_id = maintLib("#dd-library");
  const include_candidates = $("#dd-candidates").checked;
  const require_same_conditions = $("#dd-same-cond").checked;
  const data = await busy($("#dd-scan"), () => api("/api/maintenance/dedup/scan", {
    threshold, project, library_id, include_candidates, require_same_conditions,
  }));
  if (!data) return;
  maintState.dedup = data;
  maintState.dedupPicked = new Set(data.pairs.map((p) => `${p.operation}:${p.loser.id}:${p.survivor.id}`));
  renderDedup();
}

async function applyDedupPairs(pairs, btn) {
  if (!pairs.length) return;
  const library_id = maintLib("#dd-library");
  const res = await busy(btn, () => api("/api/maintenance/dedup/apply", { pairs, library_id }));
  if (!res) return;
  toast(t("maint.dedup.done", { n: res.count }));
  refreshStatus();
  await scanDedup();
}

function renderDedup() {
  const root = $("#dd-result");
  if (!root) return;
  const data = maintState.dedup;
  if (!data) { root.replaceChildren(); return; }
  const modeLabel = t(data.mode === "vector" ? "maint.dedup.modeVector" : "maint.dedup.modeLexical");
  const selectedPairs = data.pairs.filter((p) => maintState.dedupPicked.has(`${p.operation}:${p.loser.id}:${p.survivor.id}`));
  const head = h("div", { class: "card maint-summary" },
    h("div", {},
      h("span", {}, t("maint.dedup.summary", {
        admitted: data.scanned_admitted, candidates: data.scanned_candidates, n: data.pairs.length,
      })),
      " ",
      badge(modeLabel, data.mode)),
    data.pairs.length ? h("button", {
      class: "primary small",
      disabled: !selectedPairs.length,
      onclick: (e) => applyDedupPairs(
        selectedPairs.map((p) => ({ operation: p.operation, unit_id: p.loser.id, target_id: p.survivor.id })),
        e.currentTarget,
      ),
    }, t("maint.dedup.applySelected", { n: selectedPairs.length })) : "");

  if (!data.pairs.length) {
    root.replaceChildren(head, h("div", { class: "card muted" }, t("maint.dedup.empty")));
    return;
  }

  const cards = data.pairs.map((p) => {
    const key = `${p.operation}:${p.loser.id}:${p.survivor.id}`;
    const checked = maintState.dedupPicked.has(key);
    return h("div", { class: "maint-pair" },
      h("div", { class: "maint-pair-head" },
        h("label", { class: "check" },
          h("input", {
            type: "checkbox", checked,
            onchange: (e) => {
              if (e.target.checked) maintState.dedupPicked.add(key);
              else maintState.dedupPicked.delete(key);
              renderDedup();
            },
          }),
          tag("op", p.operation, "accent"),
          badge(t("maint.dedup.similarity", { pct: pct(p.similarity) }), "good"),
          p.same_conditions ? badge(t("maint.dedup.sameCondTag"), "preserved") : ""),
        h("button", {
          class: "small",
          onclick: (e) => applyDedupPairs(
            [{ operation: p.operation, unit_id: p.loser.id, target_id: p.survivor.id }],
            e.currentTarget,
          ),
        }, t("maint.dedup.applyOne"))),
      h("div", { class: "pair-grid" },
        maintUnitCol(t("maint.dedup.survivor"), p.survivor, maintLib("#dd-library")),
        maintUnitCol(t("maint.dedup.loser"), p.loser, maintLib("#dd-library"))));
  });
  root.replaceChildren(head, ...cards);
}

// ============================================================================================
// 2. Conflict Detection (冲突检测)
// ============================================================================================

async function scanConflicts() {
  const use_llm = $("#cf-llm").checked;
  const max_groups = Number($("#cf-max").value) || 30;
  const project = $("#cf-project").value || null;
  const library_id = maintLib("#cf-library");
  const progress_id = `cf_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`;
  const bar = $("#cf-progress");
  const fill = $(".bar span", bar);
  const labelEl = $(".muted", bar);
  let polling = true;
  if (use_llm) {
    bar.classList.remove("hidden");
    fill.style.width = "0%";
    labelEl.textContent = t("progress.wait");
    (async () => {
      while (polling) {
        try {
          const p = await api(`/api/progress/${progress_id}`);
          if (p.stage && p.total) {
            fill.style.width = `${Math.min(100, Math.round((p.done / p.total) * 100))}%`;
            labelEl.textContent = t("progress.conflicts", { done: p.done, total: p.total });
          }
        } catch { /* ignore transient poll errors */ }
        await new Promise((r) => setTimeout(r, 350));
      }
    })();
  }
  let data;
  try {
    data = await busy($("#cf-scan"), () => api("/api/maintenance/conflicts/scan", {
      use_llm, max_groups, project, library_id, progress_id,
    }));
  } finally {
    polling = false;
    bar.classList.add("hidden");
  }
  if (!data) return;
  maintState.conflicts = data;
  renderConflicts();
}

async function resolveConflict(payload, btn) {
  const library_id = maintLib("#cf-library");
  const res = await busy(btn, () => api("/api/maintenance/conflicts/resolve", { ...payload, library_id }));
  if (!res) return;
  toast(t("maint.conflicts.resolved"));
  refreshStatus();
  await scanConflicts();
}

function renderConflicts() {
  const root = $("#cf-result");
  if (!root) return;
  const data = maintState.conflicts;
  if (!data) { root.replaceChildren(); return; }
  const summary = h("div", { class: "card maint-summary" },
    h("span", {}, t("maint.conflicts.summary", {
      checked: data.checked, total: data.total_candidates,
      conflicts: data.conflicting, compatible: data.compatible, unresolved: data.unresolved,
    })),
    badge(data.scorer, "scope-general"));

  if (!data.items.length) {
    root.replaceChildren(summary, h("div", { class: "card muted" }, t("maint.conflicts.empty")));
    return;
  }

  const cards = data.items.map((item) => {
    const [a, b] = item.units;
    const hasConflictRel = item.relations.includes("conflicts_with") || item.relations.includes("contradicts");
    return h("div", { class: "maint-pair" },
      h("div", { class: "maint-pair-head" },
        h("div", { class: "maint-row-meta" },
          tag("verdict", item.status, item.status),
          item.decision ? badge(item.decision, "scope-general") : "",
          ...item.relations.map((r) => badge(r, "accent"))),
        h("span", { class: "muted" }, item.reason)),
      h("div", { class: "pair-grid" },
        maintUnitCol("A", a, maintLib("#cf-library")),
        maintUnitCol("B", b, maintLib("#cf-library"))),
      h("div", { class: "maint-pair-actions" },
        !hasConflictRel ? h("button", {
          class: "small",
          onclick: (e) => resolveConflict({ action: "mark_conflict", unit_ids: [a.id, b.id], reason: item.reason }, e.currentTarget),
        }, t("maint.conflicts.markConflict")) : "",
        h("button", {
          class: "small",
          onclick: (e) => resolveConflict({ action: "mark_alternative", unit_ids: [a.id, b.id] }, e.currentTarget),
        }, t("maint.conflicts.markAlt")),
        hasConflictRel ? h("button", {
          class: "small ghost",
          onclick: (e) => resolveConflict({ action: "dismiss", unit_ids: [a.id, b.id] }, e.currentTarget),
        }, t("maint.conflicts.dismiss")) : "",
        h("button", {
          class: "small ghost danger",
          onclick: (e) => resolveConflict({ action: "retire_unit", unit_ids: [a.id, b.id], retire_id: a.id, reason: item.reason }, e.currentTarget),
        }, t("maint.conflicts.retireA")),
        h("button", {
          class: "small ghost danger",
          onclick: (e) => resolveConflict({ action: "retire_unit", unit_ids: [a.id, b.id], retire_id: b.id, reason: item.reason }, e.currentTarget),
        }, t("maint.conflicts.retireB")),
        h("button", {
          class: "small ghost",
          onclick: () => openRefineFor(a.id, "", maintLib("#cf-library")),
        }, `${t("maint.conflicts.goRefine")} A`)));
  });
  root.replaceChildren(summary, ...cards);
}

// ============================================================================================
// 3. Refinement (经验精炼)
// ============================================================================================

function setRefineMode(mode) {
  maintState.refineMode = mode;
  document.querySelectorAll("#rf-mode button").forEach((b) => b.classList.toggle("active", b.dataset.mode === mode));
  $("#rf-panel-unit").classList.toggle("hidden", mode !== "unit");
  $("#rf-panel-auto").classList.toggle("hidden", mode !== "auto");
}

// Open the refinement editor on a unit, optionally with feedback for the model already filled
// in (the quality page passes the problems it found). Units outside the admitted list (a
// candidate, say) are fetched on their own.
async function openRefineFor(unitId, feedback = "", libraryId = null) {
  if (libraryId && $("#rf-library")) $("#rf-library").value = libraryId;
  showTab("refine");
  setRefineMode("unit");
  const libId = libraryId || maintLib("#rf-library");
  await loadRefineCandidates();
  let found = (maintState.refineList && maintState.refineList.units || []).find((u) => u.id === unitId);
  if (!found) {
    try {
      const qs = libId ? `?library_id=${encodeURIComponent(libId)}` : "";
      const d = await api(`/api/maintenance/refine/unit/${encodeURIComponent(unitId)}${qs}`);
      found = { ...d.unit, diagnostics: [], unreviewed_failures: [] };
    } catch (err) {
      return toast(err.message, true);
    }
  }
  maintState.refineSelected = found;
  maintState.refineDraft = null;
  maintState.refineFeedback = feedback;
  renderRefine();
  const editor = $("#rf-editor");
  if (editor) editor.scrollIntoView({ behavior: "smooth", block: "start" });
}

async function loadRefineCandidates() {
  const params = new URLSearchParams();
  if ($("#rf-library")?.value) params.set("library_id", $("#rf-library").value);
  if ($("#rf-project").value) params.set("project", $("#rf-project").value);
  const qs = params.toString() ? `?${params}` : "";
  try {
    maintState.refineList = await api(`/api/maintenance/refine/candidates${qs}`);
    renderRefine();
  } catch (err) {
    toast(err.message, true);
  }
}

async function runRefineAuto(dryRun, btn) {
  const library_id = maintLib("#rf-auto-library");
  const res = await busy(btn, () => api("/api/maintenance/refine/auto", { dry_run: dryRun, library_id }), $("#rf-auto-note"));
  if (!res) return;
  maintState.refineAuto = res;
  if (!dryRun) {
    toast(t("maint.refine.autoDone", { n: res.decisions.length }));
    refreshStatus();
    loadRefineCandidates();
  }
  renderRefineAuto();
}

function renderRefineAuto() {
  const root = $("#rf-auto-result");
  if (!root) return;
  const data = maintState.refineAuto;
  if (!data) { root.replaceChildren(); return; }
  if (!data.decisions.length) {
    root.replaceChildren(h("p", { class: "muted", style: "margin-top:12px" }, t("maint.refine.autoEmpty")));
    return;
  }
  const head = h("p", { class: "muted", style: "margin-top:12px" },
    t("maint.refine.autoSummary", { usage: data.reviewed_usage, n: data.decisions.length }));
  const cards = data.decisions.map((d) => h("div", { class: "maint-pair" },
    h("div", { class: "maint-pair-head" },
      h("div", { class: "maint-row-meta" }, tag("op", d.operation, "accent"), unitLink(d.unit_id, maintLib("#rf-auto-library"))),
      h("span", { class: "muted" }, d.reason)),
    d.before && d.after ? h("div", { class: "diff-box" },
      h("div", { class: "diff-col" },
        h("strong", {}, t("maint.refine.before")),
        h("div", { class: "text" }, d.before.text),
        h("div", { class: "unit-when" }, `${t("xp.when")}: ${d.before.when}`)),
      h("div", { class: "diff-col after" },
        h("strong", {}, t("maint.refine.after")),
        h("div", { class: "text" }, d.after.text),
        h("div", { class: "unit-when" }, `${t("xp.when")}: ${d.after.when}`))) : ""));
  root.replaceChildren(head, ...cards);
}

function renderRefine() {
  const listEl = $("#rf-list");
  const editorEl = $("#rf-editor");
  if (!listEl || !editorEl) return;
  const data = maintState.refineList;
  if (!data) { listEl.replaceChildren(); return; }
  const needle = ($("#rf-q").value || "").trim().toLowerCase();
  const units = data.units.filter((u) => !needle || `${u.title} ${u.text} ${u.id}`.toLowerCase().includes(needle));

  if (!units.length) {
    listEl.replaceChildren(h("div", { class: "muted" }, t("common.none")));
  } else {
    listEl.replaceChildren(...units.map((u) => {
      const selected = maintState.refineSelected && maintState.refineSelected.id === u.id;
      return h("div", { class: `maint-row${selected ? " selected" : ""}` },
        h("div", { class: "maint-row-body" },
          h("div", { class: "maint-row-meta" },
            unitLink(u.id, maintLib("#rf-library")),
            badge(pct(u.reliability), u.reliability >= 0.6 ? "good" : "warn"),
            u.review ? badge(`${fmt(u.review.score, 1)}/5`, reviewLevel(u.review.score)) : "",
            u.unreviewed_failures.length ? badge(t("maint.refine.failures", { n: u.unreviewed_failures.length }), "conflict") : "",
            ...u.flags.map((f) => badge(f, "unresolved")),
            ...u.diagnostics.map((d) => badge(d.kind, "unresolved"))),
          u.title ? h("div", { class: "unit-title" }, u.title) : "",
          h("div", { class: "muted" }, short(u.text || "", 160))),
        h("button", {
          class: "small",
          onclick: () => {
            maintState.refineSelected = u;
            maintState.refineDraft = null;
            maintState.refineFeedback = "";
            renderRefine();
          },
        }, t("maint.refine.pick")));
    }));
  }

  const u = maintState.refineSelected;
  if (!u) { editorEl.classList.add("hidden"); editorEl.replaceChildren(); return; }
  editorEl.classList.remove("hidden");
  const draft = maintState.refineDraft || {
    title: u.title || "",
    text: u.text || "",
    when: u.when || "",
    analysis: u.analysis || "",
    decision_guide: u.decision_guide || "",
    conditions: u.conditions || [],
    summary: "",
  };

  const fbInput = h("textarea", { rows: maintState.refineFeedback ? "5" : "2", placeholder: t("maint.refine.feedbackHint") },
    maintState.refineFeedback || "");
  fbInput.addEventListener("input", () => { maintState.refineFeedback = fbInput.value; });
  const titleInput = h("input", { value: draft.title || "" });
  const textInput = h("textarea", { rows: "4" }, draft.text || "");
  const whenInput = h("input", { value: draft.when || "" });
  const analysisInput = h("textarea", { rows: "2" }, draft.analysis || "");
  const decisionGuideInput = h("textarea", { rows: "2" }, draft.decision_guide || "");
  const reasonInput = h("input", { value: draft.summary || "" });

  const proposeBtn = h("button", {
    type: "button",
    onclick: async () => {
      const res = await busy(proposeBtn, () => api("/api/maintenance/refine/unit", {
        unit_id: u.id, library_id: maintLib("#rf-library"), mode: "propose", feedback: fbInput.value,
      }));
      if (!res) return;
      maintState.refineDraft = res.proposal;
      renderRefine();
    },
  }, t("maint.refine.propose"));

  const saveBtn = h("button", {
    class: "primary", type: "button",
    onclick: async () => {
      const res = await busy(saveBtn, () => api("/api/maintenance/refine/unit", {
        unit_id: u.id, library_id: maintLib("#rf-library"), mode: "apply",
        title: titleInput.value, text: textInput.value, when: whenInput.value,
        analysis: analysisInput.value, decision_guide: decisionGuideInput.value,
        conditions: draft.conditions, reason: reasonInput.value,
      }));
      if (!res) return;
      toast(t("maint.refine.saved", { version: res.unit.version }));
      maintState.refineSelected = null;
      maintState.refineDraft = null;
      maintState.refineFeedback = "";
      refreshStatus();
      loadRefineCandidates();
    },
  }, t("maint.refine.save"));

  editorEl.replaceChildren(h("div", { class: "editor-card" },
    h("h3", {}, t("maint.refine.editing", { id: u.id })),
    h("label", { class: "field" }, h("span", {}, t("maint.refine.feedback")), fbInput),
    h("div", { class: "actions", style: "margin-bottom:12px" }, proposeBtn),
    draft.summary ? h("p", { class: "muted" }, draft.summary) : "",
    h("label", { class: "field" }, h("span", {}, t("maint.refine.title")), titleInput),
    h("label", { class: "field" }, h("span", {}, t("maint.refine.text")), textInput),
    h("label", { class: "field" }, h("span", {}, t("maint.refine.when")), whenInput),
    h("div", { class: "pair-grid" },
      h("label", { class: "field" }, h("span", {}, t("maint.refine.analysis")), analysisInput),
      h("label", { class: "field" }, h("span", {}, t("maint.refine.decisionGuide")), decisionGuideInput)),
    h("label", { class: "field" }, h("span", {}, t("maint.refine.reason")), reasonInput),
    h("div", { class: "actions" }, saveBtn)));
}

// ============================================================================================
// 4. Merge (经验合并)
// ============================================================================================

function setMergeMode(mode) {
  maintState.mergeMode = mode;
  document.querySelectorAll("#mg-mode button").forEach((b) => b.classList.toggle("active", b.dataset.mode === mode));
  maintState.mergePreview = null;
  renderMergeResult();
}

async function loadMergeUnits() {
  const project = $("#mg-project").value || "";
  const library_id = maintLib("#mg-library");
  const q = ($("#mg-q").value || "").trim();
  const params = new URLSearchParams({ status: "admitted" });
  if (library_id) params.set("library_id", library_id);
  if (project) params.set("project", project);
  if (q) params.set("q", q);
  try {
    maintState.mergeUnits = (await api(`/api/units?${params}`)).units;
    renderMergeList();
  } catch (err) {
    toast(err.message, true);
  }
}

function renderMergeList() {
  const listEl = $("#mg-list");
  if (!listEl) return;
  const units = maintState.mergeUnits || [];
  $("#mg-count").textContent = t("maint.merge.selected", { n: maintState.mergePicked.size });
  listEl.replaceChildren(...units.map((u) => {
    const checked = maintState.mergePicked.has(u.id);
    return h("label", { class: "sk-item" },
      h("input", {
        type: "checkbox", checked,
        onchange: (e) => {
          if (e.target.checked) maintState.mergePicked.add(u.id);
          else maintState.mergePicked.delete(u.id);
          $("#mg-count").textContent = t("maint.merge.selected", { n: maintState.mergePicked.size });
        },
      }),
      h("div", { class: "sk-meta" },
        h("div", { class: "maint-row-meta" },
          unitLink(u.id, maintLib("#mg-library")),
          u.task_family ? badge(u.task_family, "scope-general") : "",
          badge(pct(u.reliability), u.reliability >= 0.6 ? "good" : "warn")),
        h("div", {}, u.title || short(u.text || "", 120))));
  }));
}

async function previewMerge() {
  const ids = [...maintState.mergePicked];
  if (ids.length < 2) { toast(t("maint.merge.needTwo"), true); return; }
  const res = await busy($("#mg-preview"), () => api("/api/maintenance/merge/preview", {
    unit_ids: ids, library_id: maintLib("#mg-library"), mode: maintState.mergeMode,
  }), $("#mg-note"));
  if (!res) return;
  maintState.mergePreview = res;
  renderMergeResult();
}

function renderMergeResult() {
  const root = $("#mg-result");
  if (!root) return;
  const data = maintState.mergePreview;
  if (!data) { root.replaceChildren(); return; }

  if (data.mode === "absorb") {
    const allUnits = [data.survivor, ...data.losers];
    const survivorSel = h("select", {},
      ...allUnits.map((u) => h("option", { value: u.id, selected: u.id === data.survivor.id }, `${u.id} · ${u.title || short(u.text, 50)}`)));
    survivorSel.addEventListener("change", async () => {
      const res = await api("/api/maintenance/merge/preview", {
        unit_ids: allUnits.map((u) => u.id), library_id: maintLib("#mg-library"), mode: "absorb", survivor_id: survivorSel.value,
      });
      maintState.mergePreview = res;
      renderMergeResult();
    });
    const applyBtn = h("button", {
      class: "primary",
      onclick: async () => {
        const res = await busy(applyBtn, () => api("/api/maintenance/merge/apply", {
          unit_ids: allUnits.map((u) => u.id), library_id: maintLib("#mg-library"), mode: "absorb", survivor_id: survivorSel.value,
        }));
        if (!res) return;
        toast(t("maint.merge.done", { id: res.survivor.id, n: res.retired.length }));
        maintState.mergePicked.clear();
        maintState.mergePreview = null;
        refreshStatus();
        loadMergeUnits();
        renderMergeResult();
      },
    }, t("maint.merge.apply"));

    root.replaceChildren(h("div", { class: "card" },
      h("label", { class: "field narrow" }, h("span", {}, t("maint.merge.survivorPick")), survivorSel),
      maintUnitCol(t("maint.dedup.survivor"), data.result),
      h("div", { class: "actions", style: "margin-top:12px" }, applyBtn)));
    return;
  }

  // LLM synthesis preview with editable fields
  const p = data.proposal;
  const titleInput = h("input", { value: p.title || "" });
  const textInput = h("textarea", { rows: "4" }, p.text || "");
  const whenInput = h("input", { value: p.when || "" });
  const analysisInput = h("textarea", { rows: "2" }, p.analysis || "");
  const decisionGuideInput = h("textarea", { rows: "2" }, p.decision_guide || "");
  const applyBtn = h("button", {
    class: "primary",
    onclick: async () => {
      const res = await busy(applyBtn, () => api("/api/maintenance/merge/apply", {
        unit_ids: data.sources.map((u) => u.id),
        library_id: maintLib("#mg-library"),
        mode: "llm",
        title: titleInput.value,
        text: textInput.value,
        when: whenInput.value,
        analysis: analysisInput.value,
        decision_guide: decisionGuideInput.value,
        conditions: p.conditions || [],
        reason: p.summary || "",
      }));
      if (!res) return;
      toast(t("maint.merge.done", { id: res.survivor.id, n: res.retired.length }));
      maintState.mergePicked.clear();
      maintState.mergePreview = null;
      refreshStatus();
      loadMergeUnits();
      renderMergeResult();
    },
  }, t("maint.merge.apply"));

  root.replaceChildren(h("div", { class: "card" },
    p.summary ? h("p", { class: "muted" }, p.summary) : "",
    h("label", { class: "field" }, h("span", {}, t("maint.refine.title")), titleInput),
    h("label", { class: "field" }, h("span", {}, t("maint.refine.text")), textInput),
    h("label", { class: "field" }, h("span", {}, t("maint.refine.when")), whenInput),
    h("div", { class: "pair-grid" },
      h("label", { class: "field" }, h("span", {}, t("maint.refine.analysis")), analysisInput),
      h("label", { class: "field" }, h("span", {}, t("maint.refine.decisionGuide")), decisionGuideInput)),
    h("div", { class: "actions" }, applyBtn)));
}

// ============================================================================================
// 5. Retirement & Archive (经验淘汰)
// ============================================================================================

async function scanRetire() {
  const retire_below = Number($("#rtm-below").value);
  const min_observations = Number($("#rtm-obs").value);
  const protect_coverage = $("#rtm-protect").checked;
  const project = $("#rtm-project").value || null;
  const library_id = maintLib("#rtm-library");
  const data = await busy($("#rtm-scan"), () => api("/api/maintenance/retire/scan", {
    retire_below: Number.isFinite(retire_below) ? retire_below : null,
    min_observations: Number.isFinite(min_observations) ? min_observations : null,
    protect_coverage, project, library_id,
  }));
  if (!data) return;
  maintState.retireData = data;
  maintState.retirePicked = new Set(data.recommended.map((r) => r.unit.id));
  renderRetire();
}

async function applyRetire(ids, btn) {
  if (!ids.length) return;
  const res = await busy(btn, () => api("/api/maintenance/retire/apply", { unit_ids: ids, library_id: maintLib("#rtm-library") }));
  if (!res) return;
  toast(t("maint.retire.done", { n: res.count }));
  refreshStatus();
  await scanRetire();
}

async function restoreUnit(unitId, btn) {
  const res = await busy(btn, () => api("/api/maintenance/retire/restore", { unit_id: unitId, library_id: maintLib("#rtm-library") }));
  if (!res) return;
  toast(t("maint.retire.restored", { id: unitId }));
  refreshStatus();
  await scanRetire();
}

async function purgeUnit(unitId, btn) {
  if (!confirm(t("maint.retire.purgeConfirm", { id: unitId }))) return;
  const res = await busy(btn, () => api("/api/maintenance/retire/purge", { unit_id: unitId, library_id: maintLib("#rtm-library") }));
  if (!res) return;
  toast(t("maint.retire.purged", { id: unitId }));
  refreshStatus();
  await scanRetire();
}

function renderRetire() {
  const root = $("#rtm-result");
  if (!root) return;
  const data = maintState.retireData;
  if (!data) { root.replaceChildren(); return; }

  const picked = data.recommended.filter((r) => maintState.retirePicked.has(r.unit.id)).map((r) => r.unit.id);
  const recCard = h("div", { class: "card" },
    h("div", { class: "maint-summary" },
      h("h3", {}, t("maint.retire.recommendedTitle", { n: data.recommended.length })),
      data.recommended.length ? h("button", {
        class: "primary small", disabled: !picked.length,
        onclick: (e) => applyRetire(picked, e.currentTarget),
      }, t("maint.retire.applySelected", { n: picked.length })) : ""),
    !data.recommended.length ? h("p", { class: "muted" }, t("maint.retire.noneRecommended"))
      : h("div", { class: "maint-list" }, data.recommended.map((r) => h("div", { class: "maint-row" },
        h("label", { class: "check" },
          h("input", {
            type: "checkbox", checked: maintState.retirePicked.has(r.unit.id),
            onchange: (e) => {
              if (e.target.checked) maintState.retirePicked.add(r.unit.id);
              else maintState.retirePicked.delete(r.unit.id);
              renderRetire();
            },
          })),
        h("div", { class: "maint-row-body" },
          h("div", { class: "maint-row-meta" }, unitLink(r.unit.id), badge(pct(r.unit.reliability), "conflict"), h("span", { class: "muted" }, r.reason)),
          h("div", {}, r.unit.title || short(r.unit.text, 140))),
        h("button", {
          class: "small danger",
          onclick: (e) => applyRetire([r.unit.id], e.currentTarget),
        }, t("maint.retire.retireOne"))))));

  const heldCard = data.held.length ? h("div", { class: "card" },
    h("h3", {}, t("maint.retire.heldTitle", { n: data.held.length })),
    h("div", { class: "maint-list" }, data.held.map((r) => h("div", { class: "maint-row" },
      h("div", { class: "maint-row-body" },
        h("div", { class: "maint-row-meta" }, unitLink(r.unit.id), r.flag ? badge(r.flag, "unresolved") : "", h("span", { class: "muted" }, r.reason)),
        h("div", {}, r.unit.title || short(r.unit.text, 140))))))) : "";

  const activeCard = h("div", { class: "card" },
    h("h3", {}, t("maint.retire.activeTitle", { n: data.active.length })),
    data.active.length ? h("div", { class: "maint-list" }, data.active.map((u) => h("div", { class: "maint-row" },
      h("div", { class: "maint-row-body" },
        h("div", { class: "maint-row-meta" }, unitLink(u.id), badge(pct(u.reliability), u.reliability >= 0.6 ? "good" : "warn"), u.task_family ? badge(u.task_family, "scope-general") : ""),
        h("div", {}, u.title || short(u.text, 140))),
      h("button", {
        class: "small ghost danger",
        onclick: (e) => applyRetire([u.id], e.currentTarget),
      }, t("maint.retire.retireOne"))))) : h("p", { class: "muted" }, t("common.none")));

  const archivedCard = h("div", { class: "card" },
    h("h3", {}, t("maint.retire.archivedTitle", { n: data.archived.length })),
    data.archived.length ? h("div", { class: "maint-list" }, data.archived.map((u) => h("div", { class: "maint-row" },
      h("div", { class: "maint-row-body" },
        h("div", { class: "maint-row-meta" }, unitLink(u.id), tag("state", u.status), badge(pct(u.reliability), "scope-general")),
        h("div", {}, u.title || short(u.text, 140))),
      h("div", { class: "actions" },
        u.status === "retired" ? h("button", {
          class: "small",
          onclick: (e) => restoreUnit(u.id, e.currentTarget),
        }, t("maint.retire.restore")) : "",
        h("button", {
          class: "small ghost danger",
          onclick: (e) => purgeUnit(u.id, e.currentTarget),
        }, t("maint.retire.purge")))))) : h("p", { class: "muted" }, t("common.none")));

  root.replaceChildren(recCard, heldCard, activeCard, archivedCard);
}

// ============================================================================================
// 6. Distillation / Region Consolidation (经验提炼)
// ============================================================================================

async function loadDistillRegions() {
  const params = new URLSearchParams();
  if ($("#ds-library")?.value) params.set("library_id", $("#ds-library").value);
  if ($("#ds-project").value) params.set("project", $("#ds-project").value);
  const qs = params.toString() ? `?${params}` : "";
  try {
    maintState.distillData = await api(`/api/maintenance/distill/regions${qs}`);
    renderDistill();
  } catch (err) {
    toast(err.message, true);
  }
}

async function proposeDistill(unitIds, btn) {
  if (unitIds.length < 2) { toast(t("maint.merge.needTwo"), true); return; }
  const res = await busy(btn, () => api("/api/maintenance/distill/propose", { unit_ids: unitIds, library_id: maintLib("#ds-library") }), $("#ds-note"));
  if (!res) return;
  maintState.distillProposal = res;
  maintState.distillProposalIds = unitIds;
  renderDistillProposal();
}

async function applyDistill(unitIds, btn) {
  const res = await busy(btn, () => api("/api/maintenance/distill/apply", { unit_ids: unitIds, library_id: maintLib("#ds-library") }));
  if (!res) return;
  if (res.applied) {
    toast(t("maint.distill.applied"));
    maintState.distillProposal = null;
    maintState.distillPicked.clear();
    refreshStatus();
    loadDistillRegions();
  } else {
    toast(`${t("maint.distill.notReplaced")}${(res.notes || []).join("; ")}`, true);
  }
}

async function rollbackDistillRegion(regionId, btn) {
  if (!confirm(t("maint.distill.rollbackConfirm", { id: regionId }))) return;
  const res = await busy(btn, () => api("/api/maintenance/distill/rollback", { region_id: regionId, library_id: maintLib("#ds-library") }));
  if (!res) return;
  toast(t("maint.distill.rolledBack", { id: regionId }));
  refreshStatus();
  loadDistillRegions();
}

function renderDistill() {
  const data = maintState.distillData;
  const candEl = $("#ds-candidates");
  const listEl = $("#ds-list");
  const histEl = $("#ds-history");
  if (!candEl || !listEl || !histEl || !data) return;

  // Discovered regions
  if (!data.candidates.length) {
    candEl.replaceChildren(h("div", { class: "card muted" }, t("maint.distill.noCandidates")));
  } else {
    candEl.replaceChildren(h("div", { class: "card" },
      h("h3", {}, t("maint.distill.candidatesTitle", { n: data.candidates.length })),
      ...data.candidates.map((reg) => h("div", { class: "maint-pair" },
        h("div", { class: "maint-pair-head" },
          h("div", { class: "maint-row-meta" },
            badge(reg.id, "accent"),
            reg.task_family ? badge(reg.task_family, "scope-general") : "",
            h("span", { class: "muted" }, reg.reason)),
          h("button", {
            class: "primary small",
            onclick: (e) => proposeDistill(reg.unit_ids, e.currentTarget),
          }, t("maint.distill.previewRegion"))),
        h("div", { class: "maint-list" }, reg.units.map((u) => h("div", { class: "maint-row" },
          h("div", { class: "maint-row-body" },
            h("div", { class: "maint-row-meta" }, unitLink(u.id), badge(pct(u.reliability), "good")),
            h("div", {}, u.title || short(u.text, 140))))))))));
  }

  // Custom picker
  $("#ds-count").textContent = t("maint.merge.selected", { n: maintState.distillPicked.size });
  listEl.replaceChildren(...data.admitted.map((u) => h("label", { class: "sk-item" },
    h("input", {
      type: "checkbox", checked: maintState.distillPicked.has(u.id),
      onchange: (e) => {
        if (e.target.checked) maintState.distillPicked.add(u.id);
        else maintState.distillPicked.delete(u.id);
        $("#ds-count").textContent = t("maint.merge.selected", { n: maintState.distillPicked.size });
      },
    }),
    h("div", { class: "sk-meta" },
      h("div", { class: "maint-row-meta" }, unitLink(u.id), u.task_family ? badge(u.task_family, "scope-general") : ""),
      h("div", {}, u.title || short(u.text, 120))))));

  // History
  if (!data.history.length) {
    histEl.replaceChildren();
  } else {
    histEl.replaceChildren(h("div", { class: "card" },
      h("h3", {}, t("maint.distill.historyTitle", { n: data.history.length })),
      h("div", { class: "maint-list" }, data.history.map((rec) => h("div", { class: "maint-row" },
        h("div", { class: "maint-row-body" },
          h("div", { class: "maint-row-meta" },
            badge(rec.region_id, "accent"),
            badge(rec.status, rec.status === "applied" ? "good" : "unresolved"),
            rec.task_family ? badge(rec.task_family, "scope-general") : "",
            h("span", { class: "muted" }, rec.check || "")),
          h("div", { class: "muted" },
            `${(rec.original_ids || []).join(", ")} → ${(rec.new_ids || []).join(", ")}`)),
        rec.status === "applied" ? h("button", {
          class: "small danger",
          onclick: (e) => rollbackDistillRegion(rec.region_id, e.currentTarget),
        }, t("maint.distill.rollback")) : "")))));
  }

  renderDistillProposal();
}

function renderDistillProposal() {
  const root = $("#ds-proposal");
  if (!root) return;
  const data = maintState.distillProposal;
  if (!data) { root.replaceChildren(); return; }
  if (!data.ok || !data.proposal) {
    root.replaceChildren(h("div", { class: "card warn" },
      `${t("maint.distill.notReplaced")}${(data.notes || []).join("; ")}`));
    return;
  }
  const p = data.proposal;
  const fateRows = (p.conditions || []).map((c) => h("tr", {},
    h("td", {}, unitLink(c.source)),
    h("td", {}, c.statement),
    h("td", {}, tag("fate", c.fate, c.fate)),
    h("td", {}, c.note || "–")));

  const applyBtn = h("button", {
    class: "primary",
    onclick: () => applyDistill(maintState.distillProposalIds, applyBtn),
  }, t("maint.distill.apply"));

  root.replaceChildren(h("div", { class: "card" },
    h("div", { class: "maint-summary" },
      h("h3", {}, t("maint.distill.proposalTitle")),
      badge(p.check || "", "good")),
    h("h4", {}, t("maint.distill.newUnits", { n: p.units.length })),
    ...p.units.map((u, idx) => h("div", { class: "maint-pair" },
      h("div", { class: "unit-title" }, `${idx + 1}. ${u.title || ""}`),
      h("div", { class: "text" }, u.text),
      u.when ? h("div", { class: "unit-when" }, `${t("xp.when")}: ${u.when}`) : "")),
    fateRows.length ? h("div", { style: "margin-top:12px" },
      h("h4", {}, t("maint.distill.condFates")),
      table([t("drawer.id"), t("col.when"), t("col.status"), t("col.reason")], fateRows)) : "",
    h("div", { class: "actions", style: "margin-top:12px" }, applyBtn)));
}

// ============================================================================================
// Lifecycle wiring (called by app.js)
// ============================================================================================

function loadMaintenanceTab(name) {
  if (name === "dedup" && !maintState.dedup) scanDedup();
  if (name === "conflicts" && !maintState.conflicts) scanConflicts();
  if (name === "refine") loadRefineCandidates();
  if (name === "merge") loadMergeUnits();
  if (name === "retire") scanRetire();
  if (name === "distill") loadDistillRegions();
}

function renderMaintenance() {
  renderDedup();
  renderConflicts();
  renderRefine();
  renderRefineAuto();
  renderMergeList();
  renderMergeResult();
  renderRetire();
  renderDistill();
}

function initMaintenance() {
  $("#dd-scan").addEventListener("click", scanDedup);
  $("#dd-library")?.addEventListener("change", () => { maintState.dedup = null; maintState.dedupPicked.clear(); scanDedup(); });
  $("#cf-scan").addEventListener("click", scanConflicts);
  $("#cf-library")?.addEventListener("change", () => { maintState.conflicts = null; scanConflicts(); });

  document.querySelectorAll("#rf-mode button").forEach((b) => b.addEventListener("click", () => setRefineMode(b.dataset.mode)));
  $("#rf-library")?.addEventListener("change", () => { maintState.refineSelected = null; maintState.refineDraft = null; loadRefineCandidates(); });
  $("#rf-project").addEventListener("change", loadRefineCandidates);
  $("#rf-q").addEventListener("input", debounce(renderRefine, 200));
  $("#rf-refresh").addEventListener("click", loadRefineCandidates);
  $("#rf-auto-preview").addEventListener("click", (e) => runRefineAuto(true, e.currentTarget));
  $("#rf-auto-apply").addEventListener("click", (e) => runRefineAuto(false, e.currentTarget));

  document.querySelectorAll("#mg-mode button").forEach((b) => b.addEventListener("click", () => setMergeMode(b.dataset.mode)));
  $("#mg-library")?.addEventListener("change", () => { maintState.mergePicked.clear(); maintState.mergePreview = null; renderMergeResult(); loadMergeUnits(); });
  $("#mg-project").addEventListener("change", loadMergeUnits);
  $("#mg-q").addEventListener("input", debounce(loadMergeUnits, 250));
  $("#mg-refresh").addEventListener("click", loadMergeUnits);
  $("#mg-clear").addEventListener("click", () => { maintState.mergePicked.clear(); renderMergeList(); });
  $("#mg-preview").addEventListener("click", previewMerge);

  $("#rtm-scan").addEventListener("click", scanRetire);
  $("#rtm-library")?.addEventListener("change", () => { maintState.retireData = null; maintState.retirePicked.clear(); scanRetire(); });

  $("#ds-library")?.addEventListener("change", () => { maintState.distillPicked.clear(); maintState.distillProposal = null; loadDistillRegions(); });
  $("#ds-project").addEventListener("change", loadDistillRegions);
  $("#ds-refresh").addEventListener("click", loadDistillRegions);
  $("#ds-clear").addEventListener("click", () => { maintState.distillPicked.clear(); renderDistill(); });
  $("#ds-propose").addEventListener("click", (e) => proposeDistill([...maintState.distillPicked], e.currentTarget));
}
