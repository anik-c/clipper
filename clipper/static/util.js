// Small helpers shared by the home screen and the editor.
export const $ = (id) => document.getElementById(id);
export const el = (tag, props = {}, children = []) => {
  const node = Object.assign(document.createElement(tag), props);
  for (const child of [].concat(children)) node.append(child);
  return node;
};
export async function api(path, options = {}) {
  const res = await fetch(path, options.body !== undefined && typeof options.body !== "string"
    ? { ...options, headers: { "Content-Type": "application/json" }, body: JSON.stringify(options.body) }
    : options);
  let body = null;
  try { body = await res.json(); } catch {}
  if (!res.ok) throw new Error(errorText(body?.detail) || `Request failed (${res.status})`);
  return body;
}
function errorText(detail) {
  if (Array.isArray(detail)) return detail.map((d) => d.msg.replace(/^Value error, /, "")).join("; ");
  return detail || "";
}
export const fmtTime = (s) => Math.floor(s / 60) + ":" + String(Math.floor(s % 60)).padStart(2, "0");
