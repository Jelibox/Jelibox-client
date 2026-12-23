// Small helpers shared by the pages: element builder, API calls, toast, dialogs, theme.

export function h(tag, attrs = {}, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === 'class') el.className = v;
    else if (k.startsWith('on')) el.addEventListener(k.slice(2), v);
    else if (v === true) el.setAttribute(k, '');
    else if (v !== false && v != null) el.setAttribute(k, v);
  }
  for (const kid of kids.flat()) if (kid != null && kid !== false) el.append(kid.nodeType ? kid : document.createTextNode(kid));
  return el;
}

let onSignedOut = () => {};
export function whenSignedOut(fn) { onSignedOut = fn; }

// The task the page works in (detection, segmentation ...): every call says it, so the server reads and writes the
// labels of that task. Links that are not fetch() calls add ?task= themselves (taskQuery).
let task = null;
export function setTask(t) { task = t || null; }
export function currentTask() { return task; }
export function taskQuery() { return task ? '?task=' + encodeURIComponent(task) : ''; }

export async function api(path, method = 'GET', body, options = {}) {
  const res = await fetch('/api/' + path, {
    method, credentials: 'same-origin', keepalive: !!options.keepalive,
    headers: { 'Content-Type': 'application/json', 'X-Jelibox': '1', ...(task ? { 'X-Jelibox-Task': task } : {}) },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  let data = {};
  try { data = await res.json(); } catch (e) { /* not JSON */ }
  if (res.status === 401) onSignedOut();
  if (!res.ok) { const err = new Error(data.error || httpProblem(res)); err.status = res.status; err.data = data; throw err; }
  return data;
}

// What to say when the answer is not Jelibox's own JSON: over HTTP/2 the status text is empty, and a proxy or tunnel
// (Cloudflare) answers 524 / 504 / 502 when a request takes too long or the server is busy.
function httpProblem(res) {
  if ([502, 504, 524].includes(res.status)) return `The connection was cut (HTTP ${res.status}): the tunnel or proxy in front of Jelibox gives up on a request that takes too long, or the server did not answer. The server may still be working: wait a little and try again.`;
  return res.statusText || `The server answered with an error (HTTP ${res.status}).`;
}

export function toast(text) {
  let box = document.getElementById('toasts');
  if (!box) { box = h('div', { id: 'toasts' }); document.body.append(box); }
  const el = h('div', { class: 'toast' }, text);
  box.append(el);
  setTimeout(() => el.remove(), 3200);
}

export function theme() { return document.documentElement.dataset.theme === 'dark' ? 'dark' : 'light'; }
export function setTheme(next) {
  document.documentElement.dataset.theme = next;
  try { localStorage.setItem('jelibox-theme', next); } catch (e) { /* private mode */ }
}

// sticky: a click outside does not close it (an upload or a choice in progress)
export function dialog(title, content, sticky = false) {
  const overlay = h('div', { class: 'overlay', onmousedown: (e) => { if (!sticky && e.target === overlay) overlay.remove(); } },
    h('div', { class: 'dialog' }, h('h3', {}, title), content));
  document.body.append(overlay);
  return overlay;
}

export function notice(title, message) {
  return new Promise((resolve) => {
    const body = h('div', {}, h('p', { style: 'white-space:pre-line' }, message));
    const overlay = dialog(title, body, true);
    const done = () => { overlay.remove(); resolve(); };
    body.append(h('div', { class: 'row' }, h('button', { class: 'btn primary', onclick: done }, 'OK')));
  });
}

export function confirmBox(title, message, okText = 'OK', danger = false) {
  return new Promise((resolve) => {
    const body = h('div', {}, h('p', { style: 'white-space:pre-line' }, message));
    const overlay = dialog(title, body, true);
    const done = (v) => { overlay.remove(); resolve(v); };
    body.append(h('div', { class: 'row' },
      h('button', { class: 'btn', onclick: () => done(false) }, 'Cancel'),
      h('button', { class: 'btn ' + (danger ? 'danger solid' : 'primary'), onclick: () => done(true) }, okText)));
  });
}

export function fmtTime(s) { s = Math.round(s); return Math.floor(s / 60) + ':' + String(s % 60).padStart(2, '0'); }

// A progress window for a job that is already started (the answer of a 202). Resolves with its final state.
// `stoppable`: a Stop button asks the server to end it (the job decides where it can stop).
export function watchJob(title, started, stoppable = false) {
  const text = h('p', { class: 'muted' }, started.text || 'Working ...');
  const bar = h('div', { class: 'bar' }, h('i', {}));
  const body = h('div', {}, text, bar);
  const overlay = dialog(title, body, true);
  const fill = bar.firstChild;
  let stopBtn = null;
  if (stoppable) {
    stopBtn = h('button', { class: 'btn', onclick: async () => {
      stopBtn.disabled = true; stopBtn.textContent = 'Stopping ...';
      try { await api('jobs/' + started.id + '/cancel', 'POST', {}); } catch (e) { /* it ended meanwhile */ }
    } }, 'Stop');
    body.append(h('div', { class: 'row' }, stopBtn));
  }
  return new Promise((resolve) => {
    async function tick() {
      let job;
      try { job = await api('jobs/' + started.id); } catch (err) { overlay.remove(); resolve({ state: 'error', error: err.message }); return; }
      text.textContent = job.text + (job.total ? `  (${job.done} / ${job.total}, ${fmtTime(job.seconds)})` : '');
      bar.classList.toggle('busy', !job.total);
      fill.style.width = job.total ? Math.min(100, 100 * job.done / job.total) + '%' : '';
      if (job.state === 'running') { setTimeout(tick, 400); return; }
      overlay.remove(); resolve(job);
    }
    tick();
  });
}

// Browser for the file system of the SERVER. Folder mode: "Use this folder". File mode (`ext`, e.g. '.pt'): click a file.
// Resolves with the chosen path, or null.
export function pickServer({ start = '', ext = '' } = {}) {
  return new Promise((resolve) => {
    const list = h('div', { class: 'folders' });
    const here = h('code', { class: 'here' });
    let current = start || '';
    const overlay = dialog(ext ? `Choose a ${ext} file on the server` : 'Folder on the server', h('div', {}, here, list), true);
    const close = (value) => { overlay.remove(); resolve(value); };
    const join = (base, name) => base.replace(/[\\/]+$/, '') + (base.includes('\\') ? '\\' : '/') + name;
    async function open(path) {
      let data;
      try { data = await api('folders?path=' + encodeURIComponent(path) + (ext ? '&ext=' + encodeURIComponent(ext) : '')); }
      catch (err) { toast(err.message); return; }
      current = data.path;
      here.textContent = data.path || 'Start places';
      list.replaceChildren(
        ...(data.path ? [h('div', { class: 'folder', onclick: () => open(data.parent) }, '⬑  ..')] : []),
        ...(data.path ? [] : data.roots.map((r) => h('div', { class: 'folder', onclick: () => open(r) }, '📁  ' + r))),
        ...data.folders.map((n) => h('div', { class: 'folder', onclick: () => open(join(data.path, n)) }, '📁  ' + n)),
        ...(data.files || []).map((n) => h('div', { class: 'folder file', onclick: () => close(join(data.path, n)) }, '📄  ' + n)),
        ...(data.path && !data.folders.length && !(data.files || []).length ? [h('p', { class: 'muted', style: 'margin:8px' }, ext ? 'No subfolders and no ' + ext + ' files.' : 'No subfolders.')] : []));
    }
    overlay.firstChild.append(h('div', { class: 'row' },
      h('button', { class: 'btn', onclick: () => close(null) }, 'Cancel'),
      ext ? null : h('button', { class: 'btn primary', onclick: () => current ? close(current) : toast('Open a folder first.') }, 'Use this folder')));
    open(current);
  });
}


// A small menu under a button: items = [{ label, onclick, hint, disabled }] (null / false are skipped), '-' = a line,
// { head } = a title. Closes on a click outside, Escape, or after a choice.
export function menu(anchor, items) {
  document.querySelectorAll('.menu').forEach((m) => m.remove());
  const box = h('div', { class: 'menu', role: 'menu' });
  const close = () => { box.remove(); document.removeEventListener('mousedown', outside, true); document.removeEventListener('keydown', esc, true); };
  const outside = (e) => { if (!box.contains(e.target) && e.target !== anchor && !anchor.contains(e.target)) close(); };
  const esc = (e) => { if (e.key === 'Escape') { e.stopPropagation(); close(); } };
  for (const it of items) {
    if (!it) continue;
    if (it === '-') box.append(h('hr'));
    else if (it.head) box.append(h('div', { class: 'menu-head' }, it.head));
    else box.append(h('button', { role: 'menuitem', disabled: !!it.disabled, title: it.title || '', onclick: () => { close(); it.onclick(); } },
      it.label, it.hint ? h('small', {}, it.hint) : null));
  }
  document.body.append(box);
  const r = anchor.getBoundingClientRect(), w = box.offsetWidth;
  box.style.top = `${r.bottom + 6}px`;
  box.style.left = `${Math.max(8, Math.min(r.right - w, window.innerWidth - w - 8))}px`;
  setTimeout(() => { document.addEventListener('mousedown', outside, true); document.addEventListener('keydown', esc, true); });
  return box;
}

// A button that opens a menu (label + a small arrow)
export function menuButton(label, items, opts = {}) {
  const b = h('button', { class: 'btn' + (opts.cls ? ' ' + opts.cls : ''), title: opts.title || '', 'aria-haspopup': 'menu',
    onclick: () => (document.querySelector('.menu') ? document.querySelectorAll('.menu').forEach((m) => m.remove()) : menu(b, typeof items === 'function' ? items() : items)) },
  label, h('span', { class: 'caret-down' }, '▾'));
  return b;
}
