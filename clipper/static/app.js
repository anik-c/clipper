// Home screen: start jobs, follow their progress, list clips.
import { openEditor } from "./editor.js";
import { $, api, el, fmtTime } from "./util.js";

let chosen = null;
const drop = $("drop"), fileInput = $("file");
function choose(file) {
  chosen = file;
  $("drop-title").textContent = file ? file.name : "Drop a video here or click to choose";
  $("drop-sub").textContent = file ? (file.size / 1048576).toFixed(0) + " MB" : "MP4, MOV, MKV, WebM";
  if (file) $("path").value = "";
}
drop.onclick = () => fileInput.click();
drop.onkeydown = (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); fileInput.click(); } };
fileInput.onchange = () => choose(fileInput.files[0] || null);
drop.ondragover = (e) => { e.preventDefault(); drop.classList.add("over"); };
drop.ondragleave = () => drop.classList.remove("over");
drop.ondrop = (e) => { e.preventDefault(); drop.classList.remove("over"); if (e.dataTransfer.files[0]) choose(e.dataTransfer.files[0]); };
$("path").oninput = () => { if ($("path").value) choose(null); };

function setStatus(text, isError = false) {
  $("form-status").textContent = text;
  $("form-status").className = isError ? "hint error" : "hint";
}

function uploadFile(file) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("PUT", "/api/upload?name=" + encodeURIComponent(file.name));
    xhr.upload.onprogress = (e) => setStatus("Uploading " + Math.round(100 * e.loaded / e.total) + "%");
    xhr.onload = () => {
      let body = {};
      try { body = JSON.parse(xhr.responseText); } catch {}
      xhr.status < 300 ? resolve(body) : reject(new Error(body.detail || "Upload failed"));
    };
    xhr.onerror = () => reject(new Error("Upload failed. Is the app still running?"));
    xhr.send(file);
  });
}

$("go").onclick = async () => {
  const path = $("path").value.trim();
  if (!chosen && !path) return setStatus("Choose a video or enter a path first.", true);
  $("go").disabled = true;
  try {
    const payload = { options: {
      num_clips: +$("num").value, min_seconds: +$("min").value, max_seconds: +$("max").value,
      content_type: $("type").value, layout: $("layout").value, whisper_model: $("model").value,
      ai: $("ai").value, llm: $("llm").value.trim() || null, captions: $("captions").checked, auto_render: $("auto-render").checked } };
    if (chosen) payload.upload_id = (await uploadFile(chosen)).upload_id; else payload.path = path;
    await api("/api/jobs", { method: "POST", body: payload });
    setStatus("Added. Progress is shown below.");
    choose(null); fileInput.value = ""; $("path").value = "";
    refresh();
  } catch (err) {
    setStatus(err.message, true);
  } finally {
    $("go").disabled = false;
  }
};

function clipCard(job, clip) {
  const state = job.renders?.[clip.n];
  const busy = state && (state.status === "queued" || state.status === "running");
  const legacy = !("proxy" in clip);  // made before the editor existed: no edits or proxy
  const rendered = legacy || !!clip.rendered_at;
  const stale = rendered && clip.edited_at > clip.rendered_at + 0.5;
  const src = `/media/${job.id}/${clip.file}?v=${clip.rendered_at || 0}`;
  const caption = [clip.title, clip.description, clip.hashtags.join(" ")].filter(Boolean).join("\n\n");
  const copy = el("button", { textContent: "Copy caption", type: "button" });
  copy.onclick = async () => {
    try { await navigator.clipboard.writeText(caption); copy.textContent = "Copied"; }
    catch { copy.textContent = "Copy failed"; }
    setTimeout(() => (copy.textContent = "Copy caption"), 1500);
  };
  const edit = el("button", { className: "edit", textContent: "Edit", type: "button" });
  edit.onclick = () => openEditor(job.id, clip.n);
  const renderBtn = el("button", { type: "button", disabled: busy,
    textContent: busy ? (state.status === "queued" ? "Waiting…" : `Exporting ${Math.round(state.progress * 100)}%`)
                      : rendered ? "Export again" : "Export" });
  renderBtn.onclick = async () => { await api(`/api/jobs/${job.id}/clips/${clip.n}/render`, { method: "POST" }); refresh(); };

  const actions = legacy ? [] : [edit, renderBtn];
  if (rendered) actions.push(el("a", { href: `/media/${job.id}/${clip.file}?download=1`, textContent: "Download" }));
  actions.push(copy);
  const failed = state?.status === "failed" ? el("div", { className: "reason error", textContent: "Export failed: " + state.message }) : "";

  return el("article", { className: "clip" }, [
    rendered
      ? el("video", { src, poster: `/media/${job.id}/${clip.thumbnail}?v=${clip.rendered_at}`, controls: true, preload: "none", playsInline: true })
      : el("div", { className: "unrendered", textContent: "Not exported yet. Edit it, then export." }),
    el("div", { className: "clip-body" }, [
      el("div", { className: "clip-title", textContent: clip.title || "Untitled clip" }),
      el("div", { className: "meta" }, [
        el("span", { className: "score", textContent: Math.round(clip.score), title: "Predicted strength, 0-100" }),
        el("span", { textContent: Math.round(clip.duration) + "s" }),
        el("span", { textContent: "from " + fmtTime(clip.start) }),
        el("span", { textContent: clip.picked_by === "ai" ? "picked by " + (clip.ai_model || "AI") : "built-in scoring" }),
        stale ? el("span", { className: "stale", textContent: "edited since export" }) : "",
      ]),
      el("div", { className: "reason", textContent: clip.reason }),
      failed,
      el("div", { className: "clip-actions" }, actions),
    ]),
  ]);
}

const rendered = new Map();  // job id -> signature, so playing videos are not rebuilt on every poll
function jobCard(job) {
  const label = { queued: "Waiting", running: job.message, done: `${job.result?.clips.length ?? 0} clips`, failed: "Failed: " + job.message }[job.status];
  const busy = Object.values(job.renders || {}).some((r) => r.status === "queued" || r.status === "running");
  const remove = el("button", { className: "link", textContent: "Remove", type: "button" });
  remove.onclick = async () => {
    if (!confirm(`Remove "${job.name}" and all its clips?`)) return;
    try { await api("/api/jobs/" + job.id, { method: "DELETE" }); } catch (err) { alert(err.message); }
    refresh();
  };
  const tools = [el("span", { className: "status " + job.status, textContent: label })];
  if (job.status === "done") {
    const all = el("button", { type: "button", textContent: "Export all" });
    all.onclick = async () => { await api(`/api/jobs/${job.id}/render`, { method: "POST" }); refresh(); };
    tools.push(all);
  }
  if (job.status === "failed") {
    const retry = el("button", { type: "button", textContent: "Retry" });
    retry.onclick = async () => {
      try { await api(`/api/jobs/${job.id}/retry`, { method: "POST" }); } catch (err) { alert(err.message); }
      refresh();
    };
    tools.push(retry);
  }
  if (job.status !== "running" && !busy) tools.push(remove);
  const card = el("section", { className: "panel job" }, [
    el("div", { className: "job-head" }, [
      el("span", { className: "job-name", textContent: job.name }),
      el("span", { className: "job-tools" }, tools),
    ]),
  ]);
  card.dataset.id = job.id;
  if (job.status === "running" || job.status === "queued")
    card.append(el("div", { className: "bar" }, el("i", { style: `width:${Math.round(job.progress * 100)}%` })));
  if (job.result?.note) card.append(el("div", { className: "note", textContent: job.result.note }));
  if (job.result) card.append(el("div", { className: "clips" }, job.result.clips.map((c) => clipCard(job, c))));
  return card;
}

export async function refresh() {
  if ($("home").hidden) return;
  let jobs;
  try { jobs = await api("/api/jobs"); } catch { return; }
  const root = $("jobs");
  if (!jobs.length) { rendered.clear(); root.replaceChildren(el("p", { className: "empty", textContent: "Nothing yet. Clips will appear here." })); return; }
  root.querySelector(".empty")?.remove();
  const ids = new Set(jobs.map((j) => j.id));
  for (const node of [...root.children]) if (!ids.has(node.dataset.id)) { rendered.delete(node.dataset.id); node.remove(); }
  jobs.forEach((job, i) => {
    const sig = JSON.stringify([job.status, job.message, job.progress, job.renders,
      job.result?.clips.map((c) => [c.rendered_at, c.edited_at, c.title, c.duration])]);
    let node = root.querySelector(`[data-id="${job.id}"]`);
    if (!node || rendered.get(job.id) !== sig) {
      const fresh = jobCard(job);
      node ? node.replaceWith(fresh) : root.append(fresh);
      node = fresh;
      rendered.set(job.id, sig);
    }
    if (root.children[i] !== node) root.insertBefore(node, root.children[i]);
  });
}
window.addEventListener("clipper:editor-closed", refresh);
api("/api/llm").then((info) => { $("llm").placeholder = info.default; }).catch(() => {});
refresh();
setInterval(refresh, 1500);
