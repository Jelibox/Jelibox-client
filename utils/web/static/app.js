// Jelibox web page: sign in, workspace list, mode menu, users. Plain JavaScript, nothing to build.

const app = document.getElementById('app');
const state = { user: null, workspaces: [], selected: null, open: new Set(), mode: null, modes: [], tasks: [], task: null };

import { h, api, toast, dialog, confirmBox, theme, setTheme, whenSignedOut, watchJob, pickServer, setTask, menuButton } from './ui.js';
import { openEditor } from './editor.js';
import { splitBar } from './export.js';
import { openAnalyze } from './analyze.js';
import { claudeSettings } from './chat.js';
import { monitorPanel } from './sysmon.js';

whenSignedOut(() => { if (state.user) { state.user = null; render(); } });

function toggleTheme() {
  setTheme(theme() === 'dark' ? 'light' : 'dark');
  render();
}

// ------------------------------------------------------------------ sign in
// Sign in and "choose a new password" share one layout: a brand panel on the left, the form on the right.
function authShell(form) {
  const ghost = (cls, text) => h('div', { class: 'ghost-box ' + cls }, h('span', {}, text));
  const points = ['Boxes and polygons in a fast, keyboard-friendly editor',
    'Label Assistant: YOLO-World, YOLOE, SAM 2, LocateAnything or your own model',
    'Train, analyze and export, straight to your device'];
  return h('div', { class: 'auth' },
    h('aside', { class: 'auth-art' },
      h('div', { class: 'auth-brand' }, h('img', { src: '/static/jelibox.svg', alt: '' }), h('b', {}, 'Jelibox')),
      h('div', { class: 'auth-scene', 'aria-hidden': 'true' }, ghost('g1', 'boots  0.94'), ghost('g2', 'helmet  0.91'), ghost('g3', 'person  0.97')),
      h('div', { class: 'auth-copy' },
        h('h1', {}, 'Soft to use. Sharp on every object.'),
        h('p', {}, 'Annotate, auto-label, train and export your computer-vision datasets from any browser on your network.'),
        h('ul', {}, ...points.map((t) => h('li', {}, t))))),
    h('main', { class: 'auth-form' },
      h('button', { class: 'btn ghost auth-theme', type: 'button', onclick: () => { setTheme(theme() === 'dark' ? 'light' : 'dark'); render(); } },
        theme() === 'dark' ? 'Light' : 'Dark'),
      form,
      h('p', { class: 'auth-foot' }, 'Jelibox runs on your own computer. Your pictures stay on it unless you use the optional Claude chat.'),
      h('p', { class: 'auth-foot' }, 'Official Jelibox software. Get it only from ',
        h('a', { href: 'https://github.com/Jelibox/Jelibox-client', target: '_blank', rel: 'noopener noreferrer' }, 'github.com/Jelibox/Jelibox-client'), '.')));
}

// A password box with a Show / Hide button
function passwordBox(autocomplete) {
  const input = h('input', { type: 'password', autocomplete });
  const toggle = h('button', { type: 'button', class: 'pw-toggle', tabindex: '-1', onclick: () => {
    const hidden = input.type === 'password';
    input.type = hidden ? 'text' : 'password';
    toggle.textContent = hidden ? 'Hide' : 'Show';
  } }, 'Show');
  return { input, node: h('div', { class: 'pw' }, input, toggle) };
}

function loginView() {
  const error = h('div', { class: 'error', hidden: true });
  const user = h('input', { type: 'text', autocomplete: 'username', autofocus: true, placeholder: 'admin' });
  const pass = passwordBox('current-password');
  async function submit(e) {
    e.preventDefault();
    error.hidden = true;
    try {
      const data = await api('login', 'POST', { username: user.value, password: pass.input.value });
      state.user = data.user;
      await start();
    } catch (err) { error.textContent = err.message; error.hidden = false; pass.input.value = ''; pass.input.focus(); }
  }
  return authShell(h('form', { class: 'auth-card', onsubmit: submit },
    h('h2', {}, 'Welcome back'), h('p', { class: 'lead' }, 'Sign in to your Jelibox workspace.'),
    h('label', {}, 'User name'), user, h('label', {}, 'Password'), pass.node, error,
    h('button', { class: 'btn primary wide', type: 'submit' }, 'Sign in')));
}

function passwordView(forced) {
  const error = h('div', { class: 'error', hidden: true });
  const old = passwordBox('current-password');
  const fresh = passwordBox('new-password');
  const again = passwordBox('new-password');
  async function submit(e) {
    e.preventDefault();
    error.hidden = true;
    if (fresh.input.value !== again.input.value) { error.textContent = 'The two new passwords are not the same.'; error.hidden = false; return; }
    try {
      const data = await api('password', 'POST', { old: old.input.value, new: fresh.input.value });
      state.user = data.user;
      toast('Password changed.');
      await start();
    } catch (err) { error.textContent = err.message; error.hidden = false; }
  }
  const form = h('form', { class: forced ? 'auth-card' : 'card', onsubmit: submit },
    h('h2', {}, 'Choose a new password'),
    h('p', { class: 'lead' }, forced ? `Welcome, ${state.user.name}. Replace the temporary password before you continue.` : ''),
    h('label', {}, 'Current password'), old.node, h('label', {}, 'New password (6 characters or more)'), fresh.node,
    h('label', {}, 'New password again'), again.node, error,
    h('div', { class: 'row' }, h('button', { class: 'btn primary', type: 'submit' }, 'Save password'),
      forced ? h('button', { class: 'btn', type: 'button', onclick: signOut }, 'Sign out') : null));
  return forced ? authShell(form) : h('div', {}, form);
}

async function signOut() {
  try { await api('logout', 'POST', {}); } catch (e) { /* already out */ }
  state.user = null; render();
}

// ------------------------------------------------------------------ workspaces
function modeTitle() { const m = state.modes.find((x) => x.id === state.mode); return m ? m.title : ''; }

function chooseMode() {
  const box = h('div', { class: 'modes' });                 // the window keeps its size: more modes than fit scroll
  const overlay = dialog('Choose the Label Assistant mode', box);
  for (const m of state.modes) {
    box.append(h('button', {
      class: 'mode' + (m.id === state.mode ? ' on' : ''),
      onclick: async () => {
        try { const data = await api('mode', 'PUT', { mode: m.id }); state.mode = data.mode; overlay.remove(); render(); }
        catch (err) { toast(err.message); }
      },
    }, h('b', {}, m.title), h('span', {}, m.summary), h('em', {}, m.needs)));
  }
}

async function refresh() {
  try { state.workspaces = (await api('workspaces/recount', 'POST', {})).workspaces; toast('Counted.'); render(); }
  catch (err) { toast(err.message); }
}

function manageUsers() {
  const box = h('div', {});
  const overlay = dialog('Users', box);
  async function draw() {
    const { users } = await api('users');
    const name = h('input', { type: 'text', placeholder: 'user name' });
    const pass = h('input', { type: 'password', placeholder: 'password', autocomplete: 'new-password' });
    const error = h('div', { class: 'error', hidden: true });
    box.replaceChildren(
      h('table', { class: 'users' }, users.map((u) => h('tr', {},
        h('td', {}, u.name, u.admin ? h('span', { class: 'badge' }, 'admin') : null),
        h('td', { style: 'text-align:right' },
          h('button', { class: 'btn small', title: 'Which workspaces this account sees, and as what', onclick: () => rolesDialog(u.name) }, 'Roles'), ' ',
          h('button', { class: 'btn small', onclick: async () => {
            const p = prompt(`New temporary password for ${u.name} (they must change it at the next sign in):`);
            if (!p) return;
            try { await api('users/' + encodeURIComponent(u.name), 'POST', { password: p }); toast('Password reset.'); } catch (e) { toast(e.message); }
          } }, 'Reset password'), ' ',
          h('button', { class: 'btn small danger', disabled: u.name === state.user.name, onclick: async () => {
            if (!confirm(`Delete the user ${u.name}?`)) return;
            try { await api('users/' + encodeURIComponent(u.name), 'DELETE'); draw(); } catch (e) { toast(e.message); }
          } }, 'Delete')))))
      , h('label', {}, 'New user'), name, pass, error,
      h('div', { class: 'row' },
        h('button', { class: 'btn primary', onclick: async () => {
          try { await api('users', 'POST', { username: name.value, password: pass.value }); draw(); }
          catch (e) { error.textContent = e.message; error.hidden = false; }
        } }, 'Add user'),
        h('button', { class: 'btn', title: 'Claude Code on this server: is it ready, and which model the Claude chat uses', onclick: () => { overlay.remove(); claudeSettings(); } }, 'Claude Code'),
        h('button', { class: 'btn', onclick: () => overlay.remove() }, 'Close')));
  }
  draw().catch((e) => { box.textContent = e.message; });
}

// ------------------------------------------------------------------ rights (roles per workspace, see access.py)
const can = (ws, right) => state.user.admin || ((ws && ws.roles) || []).includes(right);
const ROLE_NAMES = { annotator: 'Annotator', reviewer: 'Reviewer', manager: 'Manager' };

// The super admin gives an account its roles, workspace by workspace (several roles add up)
async function rolesDialog(name) {
  const box = h('div', {});
  const overlay = dialog(`Roles of ${name}`, box);
  async function draw(data) {
    box.replaceChildren(
      h('p', { class: 'muted' }, data.admin ? `${name} is an administrator: every workspace, every right, no role needed.`
        : 'Annotator: annotates the pictures assigned to them. Reviewer: approves or rejects them. Manager: assigns pictures and ' +
          'runs the workspace (classes, import, training, export). Without a role a workspace is not shown.'),
      data.workspaces.length ? h('table', { class: 'users roles' },
        h('tr', {}, h('th', {}, 'Workspace'), ...Object.values(ROLE_NAMES).map((t) => h('th', {}, t))),
        ...data.workspaces.map((ws) => h('tr', {}, h('td', {}, ws), ...Object.keys(ROLE_NAMES).map((role) => {
          const box2 = h('input', { type: 'checkbox', disabled: data.admin, onchange: async () => {
            const now = new Set(data.roles[ws] || []);
            if (box2.checked) now.add(role); else now.delete(role);
            try { draw(await api(`users/${encodeURIComponent(name)}/roles`, 'PUT', { workspace: ws, roles: [...now] })); }
            catch (err) { toast(err.message); box2.checked = !box2.checked; }
          } });
          box2.checked = (data.roles[ws] || []).includes(role);
          return h('td', { style: 'text-align:center' }, box2);
        }))))
        : h('p', { class: 'muted' }, 'There is no workspace yet.'),
      h('div', { class: 'row' }, h('button', { class: 'btn', onclick: () => overlay.remove() }, 'Close')));
  }
  try { draw(await api(`users/${encodeURIComponent(name)}/roles`)); } catch (err) { box.textContent = err.message; }
}

// ------------------------------------------------------------------ assignments (assignments.py)
const when = (t) => new Date(t * 1000).toLocaleString([], { dateStyle: 'medium', timeStyle: 'short' });
function timeLeft(row) {
  const s = row.deadline - Date.now() / 1000;
  if (row.late) return 'late';
  if (s <= 0) return 'deadline passed';
  const d = Math.floor(s / 86400), hrs = Math.floor((s % 86400) / 3600), m = Math.floor((s % 3600) / 60);
  return d ? `${d} d ${hrs} h left` : hrs ? `${hrs} h ${m} min left` : `${m} min left`;
}
const progress = (r) => `${r.counts.submitted + r.counts.approved} / ${r.total} submitted` + (r.counts.rejected ? ` · ${r.counts.rejected} rejected` : '')
  + (r.counts.approved ? ` · ${r.counts.approved} approved` : '');
// a deadline input: local date and time -> epoch seconds
function deadlineInput(seconds) {
  const d = new Date((seconds || Date.now() / 1000 + 3 * 86400) * 1000);
  const pad = (n) => String(n).padStart(2, '0');
  const box = h('input', { type: 'datetime-local', value: `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}T${pad(d.getHours())}:${pad(d.getMinutes())}` });
  return { node: box, get: () => new Date(box.value).getTime() / 1000 };
}

// A manager hands out pictures of this task: who, how many, until when
async function assignmentsDialog(wsName) {
  const box = h('div', {});
  const overlay = dialog(`Assignments: ${wsName} (${taskTitle(state.task)})`, box, true);
  overlay.firstChild.classList.add('wide');
  const path = `workspaces/${encodeURIComponent(wsName)}/assignments`;
  async function act(fn) { try { draw(await fn()); } catch (err) { toast(err.message); } }
  const reload = () => api(path);
  // the team's numbers, from the activity log (who saved, submitted, got approved / rejected; pictures per hour)
  const team = h('div', {});
  api(`workspaces/${encodeURIComponent(wsName)}/activity`).then(({ people }) => {
    team.replaceChildren(h('h4', {}, 'Team'), people.length ? h('table', { class: 'users assign' },
      h('tr', {}, ...['Account', 'Saved', 'Submitted', 'Approved', 'Rejected', 'Hours', 'Per hour'].map((t) => h('th', {}, t))),
      ...people.map((p) => h('tr', {}, h('td', {}, h('b', {}, p.user)), h('td', {}, p.saved), h('td', {}, p.submitted),
        h('td', {}, p.approved), h('td', {}, p.rejected + (p.rejected_share != null ? ` (${Math.round(p.rejected_share * 100)}%)` : '')),
        h('td', {}, p.hours), h('td', {}, p.per_hour == null ? '-' : p.per_hour))))
      : h('p', { class: 'muted' }, 'Nothing saved in this task yet.'),
    h('p', { class: 'muted', style: 'font-size:12px' }, 'Hours count the time between saves; a pause of more than 10 minutes is left out. Approved / rejected are the reviewers\' decisions on the pictures this account made.'));
  }).catch(() => {});
  function draw(data) {
    const who = h('select', {}, data.annotators.map((u) => h('option', { value: u }, u)));
    const count = h('input', { type: 'number', min: 1, max: Math.max(1, data.free), value: Math.min(50, Math.max(1, data.free)), style: 'width:90px' });
    const due = deadlineInput();
    const note = h('input', { type: 'text', maxlength: 500, placeholder: 'optional, e.g. boxes tight around the helmet' });
    const rows = data.assignments.map((r) => h('tr', { class: r.late ? 'late' : '' },
      h('td', {}, h('b', {}, r.annotator), r.note ? h('div', { class: 'muted' }, r.note) : null),
      h('td', {}, progress(r), h('div', { class: 'muted' }, `${r.saved || 0} saved, not submitted`)),
      h('td', {}, when(r.deadline), h('div', { class: r.late ? 'error' : 'muted' }, timeLeft(r))),
      h('td', { style: 'text-align:right;white-space:nowrap' },
        h('button', { class: 'btn small', onclick: () => {
          const d = deadlineInput(Math.max(r.deadline, Date.now() / 1000 + 86400));
          const b2 = h('div', {}, h('label', {}, 'New deadline'), d.node);
          const o2 = dialog('Extend the deadline', b2);
          b2.append(h('div', { class: 'row' }, h('button', { class: 'btn', onclick: () => o2.remove() }, 'Cancel'),
            h('button', { class: 'btn primary', onclick: () => { o2.remove(); act(async () => { await api(`${path}/${r.id}`, 'PUT', { deadline: d.get() }); return reload(); }); } }, 'Save')));
        } }, 'Extend'), ' ',
        h('button', { class: 'btn small', disabled: data.annotators.length < 2, title: 'Give the pictures not done yet to another annotator', onclick: () => {
          const sel = h('select', {}, data.annotators.filter((u) => u !== r.annotator).map((u) => h('option', { value: u }, u)));
          const b2 = h('div', {}, h('p', { class: 'muted' }, 'The pictures still to do (and rejected ones) go to:'), sel);
          const o2 = dialog('Move the open pictures', b2);
          b2.append(h('div', { class: 'row' }, h('button', { class: 'btn', onclick: () => o2.remove() }, 'Cancel'),
            h('button', { class: 'btn primary', onclick: () => { o2.remove(); act(async () => { const m = await api(`${path}/${r.id}`, 'PUT', { move_to: sel.value }); toast(`${m.moved} picture(s) moved.`); return reload(); }); } }, 'Move')));
        } }, 'Move'), ' ',
        h('button', { class: 'btn small danger', onclick: async () => {
          if (!(await confirmBox('Cancel assignment', `Cancel the assignment of ${r.annotator}? Its pictures become free again; what was saved stays.`, 'Cancel assignment', true))) return;
          act(async () => { await api(`${path}/${r.id}`, 'DELETE'); return reload(); });
        } }, 'Cancel'))));
    box.replaceChildren(
      data.assignments.length ? h('table', { class: 'users assign' },
        h('tr', {}, h('th', {}, 'Annotator'), h('th', {}, 'Progress'), h('th', {}, 'Deadline'), h('th', {}, '')), ...rows)
        : h('p', { class: 'muted' }, 'No assignment in this task yet.'),
      h('h4', {}, 'New assignment'),
      data.annotators.length ? h('div', { class: 'form' },
        h('p', { class: 'muted' }, `${data.free} picture(s) of this task are not labelled and not assigned; a new assignment takes them in order.`),
        h('label', {}, 'Annotator'), who, h('label', {}, 'Pictures'), count, h('label', {}, 'Deadline'), due.node,
        h('label', {}, 'Note for the annotator'), note,
        h('div', { class: 'row' }, h('button', { class: 'btn primary', disabled: !data.free, onclick: () => act(() =>
          api(path, 'POST', { annotator: who.value, count: Number(count.value), deadline: due.get(), note: note.value })) }, 'Assign')))
        : h('p', { class: 'muted' }, 'Nobody has the annotator role in this workspace. An administrator gives it (account menu > Users and roles > Roles).'),
      team,
      h('div', { class: 'row' }, h('button', { class: 'btn', onclick: () => overlay.remove() }, 'Close')));
  }
  try { draw(await reload()); } catch (err) { box.textContent = err.message; }
}

// An annotator's page: their assignments in this task, the rejected ones first
function myAssignments() {
  const box = h('div', { class: 'mine' }, h('h3', {}, 'My assignments'), h('p', { class: 'muted' }, 'Loading ...'));
  api('assignments/mine').then(({ assignments }) => {
    const here = assignments.filter((r) => r.task === state.task);
    box.replaceChildren(h('h3', {}, 'My assignments'), here.length ? h('table', { class: 'users assign' },
      h('tr', {}, h('th', {}, 'Workspace'), h('th', {}, 'Progress'), h('th', {}, 'Deadline'), h('th', {}, '')),
      ...here.map((r) => h('tr', { class: r.late ? 'late' : '' },
        h('td', {}, h('b', {}, r.workspace), r.note ? h('div', { class: 'muted' }, r.note) : null),
        h('td', {}, progress(r), r.counts.todo + r.counts.rejected ? h('div', { class: 'muted' }, `${r.counts.todo + r.counts.rejected} to do, ${r.saved} saved`) : null),
        h('td', {}, when(r.deadline), h('div', { class: r.late ? 'error' : 'muted' }, timeLeft(r))),
        h('td', { style: 'text-align:right' }, r.instance ? h('button', { class: 'btn small primary', onclick: () => { location.hash = `#/${state.task}/ws/` + encodeURIComponent(r.instance); } }, 'Open') : null))))
      : h('p', { class: 'muted' }, `Nothing assigned to you in ${taskTitle(state.task)}.`));
  }).catch((err) => { box.replaceChildren(h('p', { class: 'error' }, err.message)); });
  return box;
}

function noAccessView() {
  return h('div', { style: 'height:100%' }, header('NO ACCESS'),
    h('div', { class: 'task-page' }, h('h2', {}, `Welcome, ${state.user.name}.`),
      h('p', { class: 'muted' }, 'You have no access to a workspace yet. Ask an administrator to give you a role (annotator, reviewer or manager).'),
      h('button', { class: 'btn', style: 'margin-top:12px', onclick: async () => { state.user = (await api('me')).user; await start(); } }, 'Check again')));
}

// ------------------------------------------------------------------ tasks
const taskOf = (id) => state.tasks.find((t) => t.id === id);
const taskTitle = (id) => (taskOf(id) || { title: id }).title;
const TASK_NOTES = {
  detection: 'Boxes around every object. What most models learn from.',
  segmentation: 'The outline of every object (polygons).',
  pose: 'Points on every object (a skeleton), like joints of a person.',
  classification: 'One class for the whole picture.',
};

// One glyph per task, white on its colour: a box, an outline, a skeleton, a tagged picture
const TASK_ICONS = {
  detection: '<svg viewBox="0 0 64 64" fill="none" stroke="#fff" stroke-width="3"><rect x="10" y="16" width="44" height="36" rx="3"/><rect x="10" y="7" width="22" height="9" rx="2" fill="#fff" stroke="none"/><g fill="#fff" stroke="none"><rect x="7" y="13" width="6" height="6"/><rect x="51" y="13" width="6" height="6"/><rect x="7" y="49" width="6" height="6"/><rect x="51" y="49" width="6" height="6"/></g></svg>',
  segmentation: '<svg viewBox="0 0 64 64" fill="none" stroke="#fff" stroke-width="3" stroke-linejoin="round"><path d="M14 40 L20 16 L38 10 L54 24 L50 46 L30 54 Z" fill="rgba(255,255,255,.22)"/><g fill="#fff" stroke="none"><circle cx="14" cy="40" r="4"/><circle cx="20" cy="16" r="4"/><circle cx="38" cy="10" r="4"/><circle cx="54" cy="24" r="4"/><circle cx="50" cy="46" r="4"/><circle cx="30" cy="54" r="4"/></g></svg>',
  pose: '<svg viewBox="0 0 64 64" fill="none" stroke="#fff" stroke-width="3" stroke-linecap="round"><path d="M32 18 V36 M32 22 L20 30 L16 40 M32 22 L44 30 L48 40 M32 36 L24 48 L22 58 M32 36 L40 48 L42 58"/><g fill="#fff" stroke="none"><circle cx="32" cy="10" r="6"/><circle cx="20" cy="30" r="3.5"/><circle cx="44" cy="30" r="3.5"/><circle cx="16" cy="40" r="3.5"/><circle cx="48" cy="40" r="3.5"/><circle cx="24" cy="48" r="3.5"/><circle cx="40" cy="48" r="3.5"/><circle cx="32" cy="36" r="3.5"/></g></svg>',
  classification: '<svg viewBox="0 0 64 64" fill="none" stroke="#fff" stroke-width="3" stroke-linejoin="round"><rect x="8" y="12" width="40" height="34" rx="4"/><path d="M12 40 L24 28 L32 36 L38 30 L46 38"/><circle cx="36" cy="21" r="3.5" fill="#fff" stroke="none"/><path d="M40 40 H56 L60 47 L56 54 H40 Z" fill="#fff" stroke="none"/></svg>',
};
function taskIcon(id) {
  const box = document.createElement('div');
  box.innerHTML = TASK_ICONS[id] || '';
  const svg = box.firstChild;
  if (svg) svg.setAttribute('class', 'ticon');
  return svg;
}

function taskPicker() {
  const last = localStorage.getItem('jelibox-task');
  const tiles = state.tasks.map((t) => {
    const n = state.workspaces.filter((w) => (w.tasks || []).includes(t.id)).length;
    return h('button', {
      class: 'task-tile' + (t.id === last ? ' on' : ''), style: `--task:${t.color}`, disabled: !t.ready,
      onclick: () => { location.hash = '#/' + t.id; },
    }, taskIcon(t.id), h('b', {}, t.title), h('span', {}, TASK_NOTES[t.id] || ''),
      h('em', {}, t.ready ? `${n} workspace${n === 1 ? '' : 's'}` : 'Coming in a next version'));
  });
  return h('div', { style: 'height:100%' }, header('TASKS'),
    h('div', { class: 'task-page' }, h('h2', {}, 'What do you want to annotate?'),
      h('div', { class: 'task-grid' }, tiles)));
}

function copyToTask(ws) {
  const target = state.task;
  const shapes = ['detection', 'segmentation'];
  const other = shapes.find((t) => t !== target && (ws.tasks || []).includes(t));
  const source = shapes.includes(target) && other ? other : (ws.tasks || [])[0];
  const how = !source ? 'It has no annotations yet: it starts empty, with its classes.'
    : source === 'segmentation' && target === 'detection' ? 'Its outlines become boxes (the box around each polygon).'
    : source === 'detection' && target === 'segmentation' ? 'Its boxes become 4-point polygons.'
    : `Its ${taskTitle(source)} annotations stay there; this task starts empty, with the same classes.`;
  confirmBox(`Copy ${ws.name} to ${taskTitle(target)}?`,
    `No picture is copied: the workspace keeps one set of pictures and gets ${taskTitle(target)} annotations of its own. ${how}`,
    'Copy').then(async (ok) => {
    if (!ok) return;
    try {
      const r = await api(`workspaces/${encodeURIComponent(ws.name)}/tasks`, 'POST', { task: target, source });
      toast(r.labels ? `Copied: ${r.labels} annotation file(s) converted.` : 'Copied.');
      state.selected = ws.name; await reloadWorkspaces();
    } catch (err) { toast(err.message); }
  });
}

function workspaceTree() {
  const side = h('div', { class: 'side split' });
  const mine = state.workspaces.filter((w) => (w.tasks || []).includes(state.task));
  const others = state.workspaces.filter((w) => !(w.tasks || []).includes(state.task));
  const top = h('div', { class: 'side-part' }, h('h4', {}, taskTitle(state.task).toUpperCase()));
  const bottom = h('div', { class: 'side-part others' }, h('h4', {}, 'OTHER WORKSPACES'),
    h('p', { class: 'muted hint' }, 'Other tasks, or from an older Jelibox. Copy one here to annotate it for this task: its pictures are shared, not copied.'));
  side.append(top);
  if (state.user.admin || state.user.manager) side.append(bottom);      // copying a workspace to a task is a manager's job
  if (!mine.length) top.append(h('p', { class: 'muted', style: 'margin:10px' }, state.user.admin ? `No workspace in ${taskTitle(state.task)} yet. Use "+ Add Workspace", or copy one from below.`
    : `None of your workspaces has ${taskTitle(state.task)} annotations.`));
  if (!others.length) bottom.append(h('p', { class: 'muted', style: 'margin:10px' }, 'None.'));
  for (const ws of others) {
    bottom.append(h('div', { class: 'ws' }, h('div', { class: 'ws-row other' },
      h('span', { class: 'name' }, ws.name),
      h('span', { class: 'chips' }, (ws.tasks || []).length ? ws.tasks.map((t) => h('i', { class: 'chip', style: `--task:${(taskOf(t) || {}).color || '#888'}`, title: taskTitle(t) }, taskTitle(t).replace('Object ', '').replace('Image ', '')))
        : h('i', { class: 'chip none' }, 'no task')),
      can(ws, 'manage') ? h('button', { class: 'btn small', title: `Annotate ${ws.name} for ${taskTitle(state.task)} too`, onclick: () => copyToTask(ws) }, 'Copy here') : null)));
  }
  const stop = (fn) => (e) => { e.stopPropagation(); fn(); };
  for (const ws of mine) {
    const open = state.open.has(ws.name);
    top.append(h('div', { class: 'ws' },
      h('div', {
        class: 'ws-row' + (state.selected === ws.name ? ' sel' : ''),
        onclick: () => {
          state.selected = ws.name;
          if (state.open.has(ws.name)) state.open.delete(ws.name); else state.open.add(ws.name);
          render();
        },
      }, h('span', { class: 'caret' }, open ? '▾' : '▸'), h('span', { class: 'name' }, ws.name),
        can(ws, 'manage') ? h('button', { class: 'icon', title: 'Add a dataset to this workspace', onclick: stop(() => addWorkspace(ws.name)) }, '+') : null,
        state.user.admin ? h('button', { class: 'icon danger', title: 'Delete this workspace', onclick: stop(() => confirmDelete(ws.name)) }, '🗑') : null,
        h('span', { class: 'count' }, ws.counted ? ws.images : '')),
      open ? ws.instances.map((i) => h('div', { class: 'inst-row', title: 'Open in the annotation editor', onclick: () => { location.hash = `#/${state.task}/ws/` + encodeURIComponent(i.name); } },
        h('span', { class: 'name' }, i.name),
        can(ws, 'manage') ? h('button', { class: 'icon danger', title: 'Delete this dataset', onclick: stop(() => confirmDelete(ws.name, i.name)) }, '🗑') : null,
        h('span', { class: 'count' }, i.images == null ? 'not counted' : i.images))) : null));
  }
  return side;
}

// ------------------------------------------------------------------ jobs (progress window)
async function reloadWorkspaces() { state.workspaces = (await api('workspaces')).workspaces; render(); }

async function confirmDelete(name, instance) {
  let info;
  try { info = await api('workspaces/' + encodeURIComponent(name) + '/stats'); } catch (err) { toast(err.message); return; }
  const what = instance ? `the dataset "${instance}"` : `the whole workspace "${name}"`;
  const detail = instance
    ? 'Its pictures and the annotations that belong only to them are deleted.'
    : `${info.instances.length} dataset folder(s), ${info.image_count} picture(s), ${info.label_count} annotation file(s) and the class lists are deleted. Trained models and exports are kept.`;
  const box = h('div', {}, h('p', {}, `Delete ${what}?`), h('p', { class: 'muted' }, detail),
    h('div', { class: 'note' }, 'This cannot be undone. Make a copy first if you may need it again.'));
  const overlay = dialog('Delete', box);
  box.append(h('div', { class: 'row' },
    h('button', { class: 'btn', onclick: () => overlay.remove() }, 'Cancel'),
    h('button', { class: 'btn danger solid', onclick: async () => {
      overlay.remove();
      try {
        const path = 'workspaces/' + encodeURIComponent(name) + (instance ? '/instances/' + encodeURIComponent(instance) : '');
        const job = await watchJob('Deleting', await api(path, 'DELETE'));
        if (job.state === 'error') toast(job.error);
        await reloadWorkspaces();
      } catch (err) { toast(err.message); }
    } }, 'Delete')));
}

const pickServerFolder = (start) => pickServer({ start });

// ------------------------------------------------------------------ Add Workspace
const UPLOAD_TYPES = /\.(jpe?g|png|bmp|tiff?|webp|mp4|avi|mov|mkv|webm|m4v|wmv|flv|mpe?g|xml|txt|json|ya?ml|zip|rar|7z|r\d\d|\d{3})$/i;

async function uploadFiles(files, progress) {
  const { id } = await api('uploads', 'POST', {});
  const total = files.reduce((n, f) => n + f.file.size, 0);
  let done = 0, bytes = 0;
  const queue = files.slice();
  async function worker() {
    while (queue.length) {
      const f = queue.shift();
      const res = await fetch(`/api/uploads/${id}/file?path=${encodeURIComponent(f.path)}`, {
        method: 'PUT', credentials: 'same-origin', body: f.file,
        headers: { 'X-Jelibox': '1', 'Content-Type': 'application/octet-stream' },
      });
      if (!res.ok) { let m = res.statusText; try { m = (await res.json()).error || m; } catch (e) { /* not JSON */ } throw new Error(`${f.path}: ${m}`); }
      done += 1; bytes += f.file.size;
      progress(done, files.length, bytes, total);
    }
  }
  try { await Promise.all([worker(), worker(), worker()]); }
  catch (err) { api('uploads/' + id, 'DELETE').catch(() => {}); throw err; }
  return id;
}

function mb(n) { return n > 1e9 ? (n / 1e9).toFixed(1) + ' GB' : (n / 1e6).toFixed(n > 1e7 ? 0 : 1) + ' MB'; }

function addWorkspace(existing) {
  const src = { kind: null, folder: null, upload: null, scan: null };    // what was chosen
  const name = h('input', { type: 'text', placeholder: 'e.g. weapon', value: existing || '', disabled: !!existing, maxlength: 40 });
  const status = h('div', { class: 'note', hidden: true });
  const classes = h('input', { type: 'text', placeholder: 'cat, dog, rabbit  (optional)' });
  const prefix = h('input', { type: 'text', placeholder: 'optional, e.g. test-  (renames the pictures test-1, test-2 ...)' });
  const skip = h('input', { type: 'number', min: 1, max: 10000, value: 10 });
  const skipNote = h('p', { class: 'muted' });
  const videoBox = h('div', { hidden: true }, h('label', {}, 'Skip frames (video files: keep every N-th frame)'), skip, skipNote);
  const classBox = h('div', {}, h('label', {}, 'Classes (separated by commas)'), classes);
  // optional: make the pictures smaller while they are added (for a disk that is too small for them as they are)
  const shrinkOn = h('input', { type: 'checkbox' });
  const shrinkSide = h('select', { disabled: true }, [[0, 'keep the size'], [1920, '1920 px'], [1280, '1280 px'], [1024, '1024 px'], [800, '800 px'], [640, '640 px']]
    .map(([v, t]) => h('option', { value: v, selected: v === 0 }, t)));
  const shrinkQuality = h('input', { type: 'number', min: 30, max: 100, value: 85, disabled: true, style: 'width:80px' });
  shrinkOn.addEventListener('change', () => { shrinkSide.disabled = shrinkQuality.disabled = !shrinkOn.checked; });
  const shrinkBox = h('div', {},
    h('label', { class: 'check' }, shrinkOn, ' Reduce picture size (saves disk space)'),
    h('div', { class: 'row', style: 'margin-top:4px;align-items:center' }, 'Longest side', shrinkSide, 'JPEG quality', shrinkQuality),
    h('p', { class: 'muted', style: 'font-size:12px' }, 'The pictures are saved smaller while they are added; the boxes and polygons are scaled with them. Your original files are not changed. The longest side only shrinks pictures that are bigger than it.'));
  // every picture gets a split (train / valid / test) when it comes in; one that arrives with its own keeps it
  const importSplit = splitBar({ train: 70, valid: 20 });
  const importMix = h('input', { type: 'checkbox' });
  const splitBox = h('div', {},
    h('label', {}, 'Split (train / valid / test)'),
    importSplit.node,
    h('label', { class: 'check' }, importMix, ' Mix the pictures before splitting (random)'),
    h('p', { class: 'muted', style: 'font-size:12px' }, 'Every picture gets its part now, so every training and export of this workspace uses the same split. In order, the first pictures train, then valid, then test (the frames of a video stay together). Pictures that arrive with a split of their own (a Jelibox export, or train / valid / test folders) keep it. You can change it later with Re-split in the Train window.'));
  const folderInput = h('input', { type: 'file', webkitdirectory: true, multiple: true, hidden: true });
  const filesInput = h('input', { type: 'file', multiple: true, hidden: true, accept: '.zip,.rar,.7z,.001,image/*,video/*,.xml,.txt,.json,.yaml,.yml' });
  const create = h('button', { class: 'btn primary', disabled: true }, 'Create');
  const bar = h('div', { class: 'bar', hidden: true }, h('i', {}));
  // while a big folder is being read the check can be skipped: the import reads it anyway (and finds the classes itself)
  const addNow = h('button', { class: 'btn', hidden: true, title: 'Stop reading the folder first and add it right away: the classes are found while it is added' }, 'Skip the check, add now');
  let overlay, reading = null;                          // reading = the id of the scan job in progress

  function say(text, kind) { status.textContent = text; status.className = kind === 'error' ? 'error' : 'note'; status.hidden = !text; }

  function frameNote() {
    const sc = src.scan;
    if (!sc || !sc.videos) return;
    const n = parseInt(skip.value, 10);
    skipNote.textContent = n >= 1 && sc.video_frames ? `About ${Math.ceil(sc.video_frames / n)} pictures from ${sc.videos} video(s).` : '';
  }
  skip.addEventListener('input', frameNote);

  // Unpacking and reading a big dataset can take minutes: the server does it as a job and the page asks how far it is
  async function readFolder(body) {
    if (reading) { api(`jobs/${reading}/cancel`, 'POST', {}).catch(() => {}); reading = null; }   // another folder was chosen meanwhile
    const started = await api('scan/start', 'POST', body);
    reading = started.id; addNow.hidden = false; bar.hidden = false;
    try {
      for (;;) {
        const job = await api('jobs/' + started.id);
        if (reading !== started.id) return null;                // skipped, or another folder was chosen
        if (job.state === 'error') throw new Error(job.error || 'Could not read the folder.');
        if (job.state !== 'running') return job.result;
        const counts = job.total ? `  ${job.done.toLocaleString()} / ${job.total.toLocaleString()}` : '';
        say(`${job.text}${counts}  (${fmtSeconds(job.seconds)})`);
        bar.classList.toggle('busy', !job.total);
        bar.firstChild.style.width = job.total ? Math.min(100, 100 * job.done / job.total) + '%' : '';
        await new Promise((resolve) => setTimeout(resolve, 700));
      }
    } finally {
      if (reading === started.id) reading = null;
      addNow.hidden = true; bar.hidden = true;
    }
  }

  function fmtSeconds(s) { s = Math.round(s); return s >= 60 ? `${Math.floor(s / 60)} min ${String(s % 60).padStart(2, '0')} s` : `${s} s`; }

  async function scan(body) {
    say('Reading the folder ...');
    create.disabled = true;
    try {
      const sc = await readFolder({ ...body, workspace: existing || name.value.trim() || undefined });
      if (sc === null) return;                                   // the check was skipped
      src.scan = sc;
      if (sc.error) { say(sc.error, 'error'); return; }
      const label = { voc: 'Pascal VOC', yolo: 'YOLO', coco: 'COCO' }[sc.format];
      const found = Object.keys(sc.classes);
      const parts = [];
      if (sc.images && !sc.format && found.length) parts.push(`${sc.images} picture(s), ${found.length} class folder(s): ${found.slice(0, 8).map((c) => `${c} (${sc.classes[c]})`).join(', ')}${found.length > 8 ? ' ...' : ''}`);
      else if (sc.images) parts.push(sc.format ? `${sc.images} picture(s), ${sc.annotation_files} ${label} annotation file(s), ${found.length} class(es): ${found.slice(0, 8).join(', ')}${found.length > 8 ? ' ...' : ''}` : `${sc.images} picture(s), no annotations: they are added unannotated.`);
      if (sc.videos) parts.push(`${sc.videos} video(s): their frames become pictures without annotations.`);
      if (sc.split_tags) parts.push(`✓ The pictures keep their split: ${sc.split_tags.train} train, ${sc.split_tags.valid} valid, ${sc.split_tags.test} test.`);
      if (sc.model) parts.push(`✓ A saved training run was found (epoch ${sc.model.epoch} of ${sc.model.epochs}). It is put in this workspace's models folder, and the Train window offers to go on from there.`);
      if (sc.yolo_unnamed) parts.push('⚠ No class name file (classes.txt / obj.names / data.yaml): the classes import as class_0, class_1 ...');
      if (sc.duplicates) parts.push(`⚠ ${sc.duplicates} picture(s) share a file name with another one: only one of each name is imported.`);
      if (sc.locked_classes) parts.push(`This workspace keeps its classes (${sc.locked_classes.join(', ')}).` + (sc.skipped_classes.length ? ` ⚠ Annotations of ${sc.skipped_classes.join(', ')} are skipped.` : ''));
      say(parts.join('\n'));
      status.style.whiteSpace = 'pre-line';
      classBox.hidden = !!sc.locked_classes;
      if (!sc.locked_classes && found.length && !sc.yolo_unnamed && !classes.value.trim()) classes.value = found.join(', ');
      videoBox.hidden = !sc.videos;
      importSplit.setTotal(sc.images || 0);
      frameNote();
      create.disabled = false;
    } catch (err) { say(err.message, 'error'); }
  }

  async function chooseUpload(fileList) {
    const files = [...fileList].map((file) => ({ file, path: file.webkitRelativePath || file.name })).filter((f) => UPLOAD_TYPES.test(f.file.name));
    if (!files.length) { say('Nothing Jelibox can use in that selection (pictures, videos, annotation files or a zip / rar / 7z archive).', 'error'); return; }
    await discard();
    create.disabled = true;
    try {
      const id = await uploadFiles(files, (n, all, b, total) => say(`Uploading ${n} / ${all} files  (${mb(b)} of ${mb(total)})`));
      src.kind = 'upload'; src.upload = id; src.folder = null;
      await scan({ upload_id: id });
    } catch (err) { say(err.message, 'error'); }
  }

  async function chooseServer() {
    const folder = await pickServerFolder('');
    if (!folder) return;
    await discard();
    src.kind = 'server'; src.folder = folder; src.upload = null;
    await scan({ folder });
  }

  async function discard() {
    if (src.upload) { api('uploads/' + src.upload, 'DELETE').catch(() => {}); src.upload = null; }
  }

  folderInput.addEventListener('change', () => folderInput.files.length && chooseUpload(folderInput.files));
  filesInput.addEventListener('change', () => filesInput.files.length && chooseUpload(filesInput.files));

  async function startImport() {
    const body = {
      name: existing ? undefined : name.value.trim(), workspace: existing || undefined,
      folder: src.folder || undefined, upload_id: src.upload || undefined, prefix: prefix.value.trim(),
      skip_frames: parseInt(skip.value, 10) || 0,
      shrink: shrinkOn.checked ? { max_side: parseInt(shrinkSide.value, 10) || 0, quality: parseInt(shrinkQuality.value, 10) || 85 } : undefined,
      classes: classes.value.split(',').map((c) => c.trim()).filter(Boolean),
      split: { train: importSplit.get().train, valid: importSplit.get().valid, mix: importMix.checked },
    };
    try {
      if (reading) { const id = reading; reading = null; await api(`jobs/${id}/cancel`, 'POST', {}).catch(() => {}); }
      const started = await api('import', 'POST', body);
      src.upload = null;                                  // the server removes the staging folder itself
      overlay.remove();
      const job = await watchJob(started.title, started);
      if (job.state === 'error') { toast(job.error); } else {
        const r = job.result;
        toast((r.instance_name ? `Added ${r.image_count} picture(s) to ${r.instance_name}` + (r.annotated_count ? `, ${r.annotated_count} annotated` : '') + '.' : '')
          + (r.shrink ? ` Pictures ${mb(r.shrink.from_bytes)} → ${mb(r.shrink.to_bytes)}.` : '')
          + (r.split_tags ? ` Split: ${r.split_tags.train} train, ${r.split_tags.valid} valid, ${r.split_tags.test} test.` : '')
          + (r.model ? `${r.instance_name ? ' ' : ''}Saved training run installed (epoch ${r.model.epoch} of ${r.model.epochs}): open Train to resume.` : ''));
      }
      await reloadWorkspaces();
    } catch (err) { say(err.message, 'error'); }
  }
  create.addEventListener('click', startImport);
  addNow.addEventListener('click', () => {
    if (!existing && !name.value.trim()) { say('Type the workspace name first.', 'error'); return; }
    startImport();
  });

  const body = h('div', {},
    h('label', {}, existing ? 'Workspace' : 'Workspace name'), name,
    h('label', {}, 'Dataset'),
    h('div', { class: 'row', style: 'margin-top:0' },
      h('button', { class: 'btn', onclick: () => folderInput.click() }, 'Upload a folder'),
      h('button', { class: 'btn', onclick: () => filesInput.click() }, 'Upload files or an archive (.zip .rar .7z)'),
      h('button', { class: 'btn', onclick: chooseServer }, 'Folder on the server')),
    h('p', { class: 'muted', style: 'font-size:12px' }, 'Upload sends the pictures from this device to the server. "Folder on the server" reads a folder that is already on the computer running Jelibox. ' +
      (state.task === 'classification' ? 'Image Classification takes the class of a picture from the folder it is in (cat/a.jpg, train/dog/b.jpg: the YOLO-cls / ImageNet layout).'
        : state.task === 'pose' ? 'Pose reads YOLO pose labels (with the data.yaml that names kpt_shape) and COCO keypoints; a new workspace takes its skeleton from them.'
          : 'Pascal VOC, YOLO and COCO are detected by themselves.')),
    folderInput, filesInput, status, bar, classBox, videoBox, shrinkBox, splitBox,
    h('label', {}, 'File name prefix'), prefix);
  overlay = dialog(existing ? `Add a dataset to "${existing}"` : 'Add Workspace', body, true);
  overlay.firstChild.append(h('div', { class: 'row' },
    h('button', { class: 'btn', onclick: async () => { if (reading) { api(`jobs/${reading}/cancel`, 'POST', {}).catch(() => {}); reading = null; } await discard(); overlay.remove(); } }, 'Cancel'), addNow, create));
}

function header(small, ...middle) {
  return h('div', { class: 'header' },
    h('div', { class: 'brand' }, h('img', { src: '/static/jelibox.svg', alt: '' }),
      h('div', {}, h('b', {}, 'Jelibox'), h('small', {}, small))),
    ...middle,
    h('div', { class: 'spacer' }),
    accountMenu());
}

// The account's things in one menu: who you are and as what, users and roles (administrator), password, theme, sign out
function accountMenu() {
  const u = state.user;
  const roles = [...new Set(Object.values(u.roles || {}).flat())].map((r) => ROLE_NAMES[r]).join(', ');
  return menuButton(h('span', { class: 'account' }, h('span', { class: 'avatar' }, (u.name || '?')[0]), u.name), () => [
    { head: u.admin ? 'ADMINISTRATOR' : (roles ? roles.toUpperCase() : 'NO ROLE YET') },
    u.admin ? { label: 'Users and roles', onclick: manageUsers } : null,
    { label: 'Change password', onclick: () => passwordDialog() },
    { label: theme() === 'dark' ? 'Light theme' : 'Dark theme', onclick: toggleTheme },
    '-',
    { label: 'Sign out', onclick: signOut },
  ], { cls: 'ghost', title: 'Your account' });
}

// The selected workspace: what it holds and what you may do with it (the buttons follow your role)
function workspaceDetail(ws) {
  const first = ws.instances[0];
  const open = (inst) => { location.hash = `#/${state.task}/ws/` + encodeURIComponent(inst); };
  const roles = Object.keys(ROLE_NAMES).filter((r) => (state.user.roles || {})[ws.name] && state.user.roles[ws.name].includes(r));
  return h('div', { class: 'wsd' },
    h('div', { class: 'wsd-head' },
      h('div', {}, h('h2', {}, ws.name),
        h('div', { class: 'wsd-sub' }, (ws.tasks || []).map((t) => h('i', { class: 'chip', style: `--task:${(taskOf(t) || {}).color || '#888'}` }, taskTitle(t).replace('Object ', '').replace('Image ', ''))),
          h('span', { class: 'muted' }, state.user.admin ? 'administrator' : roles.map((r) => ROLE_NAMES[r]).join(' + ')))),
      h('div', { class: 'wsd-actions' },
        can(ws, 'manage') ? h('button', { class: 'btn', title: `Charts and numbers of "${ws.name}"`, onclick: () => openAnalyze(ws.name) }, 'Analyze') : null,
        can(ws, 'manage') ? h('button', { class: 'btn', title: `Give pictures of "${ws.name}" to annotators, with a deadline`, onclick: () => assignmentsDialog(ws.name) }, 'Assignments') : null,
        first ? h('button', { class: 'btn primary', onclick: () => open(first.name) }, ws.instances.length > 1 ? `Open ${first.name}` : 'Open') : null)),
    h('div', { class: 'wsd-stats' },
      h('div', {}, h('b', {}, ws.counted ? ws.images : '-'), h('span', {}, ws.counted ? 'pictures' : 'pictures (not counted yet)')),
      h('div', {}, h('b', {}, ws.instances.length), h('span', {}, ws.instances.length === 1 ? 'dataset folder' : 'dataset folders')),
      h('div', {}, h('b', {}, (ws.tasks || []).length), h('span', {}, (ws.tasks || []).length === 1 ? 'task' : 'tasks'))),
    h('table', { class: 'users wsd-sets' },
      h('tr', {}, h('th', {}, 'Dataset folder'), h('th', {}, 'Pictures'), h('th', {}, '')),
      ...ws.instances.map((i) => h('tr', {}, h('td', {}, h('b', {}, i.name)), h('td', {}, i.images == null ? 'not counted' : i.images),
        h('td', { style: 'text-align:right' }, h('button', { class: 'btn small', onclick: () => open(i.name) }, 'Open'))))),
    can(ws, 'manage') ? h('div', { class: 'row', style: 'justify-content:flex-start' },
      h('button', { class: 'btn small', onclick: () => addWorkspace(ws.name) }, '+ Add pictures'),
      state.user.admin ? h('button', { class: 'btn small danger', onclick: () => confirmDelete(ws.name) }, 'Delete workspace') : null) : null);
}

function workspacesView() {
  const selected = state.workspaces.find((w) => w.name === state.selected && (w.tasks || []).includes(state.task));
  const annotator = Object.values(state.user.roles || {}).some((r) => r.includes('annotator'));
  return h('div', { style: 'height:100%' },
    header('WORKSPACES',
      h('button', { class: 'task-chip', style: `--task:${(taskOf(state.task) || {}).color}`, title: 'Choose another task', onclick: () => { location.hash = ''; } }, '◂ ' + taskTitle(state.task)),
      state.task === 'classification' || state.task === 'pose' || !state.user.admin ? null : h('button', { class: 'btn', onclick: chooseMode }, 'Mode: ' + modeTitle()),
      state.user.manager || state.user.admin ? h('button', { class: 'btn', onclick: refresh }, 'Refresh') : null,
      state.user.admin ? h('button', { class: 'btn primary', onclick: () => addWorkspace(null) }, '+ Add Workspace') : null),
    h('div', { class: 'shell' }, workspaceTree(),
      h('div', { class: 'stage' },
        annotator ? myAssignments() : null,
        selected ? workspaceDetail(selected) : h('div', { class: 'welcome' },
          h('img', { src: '/static/jelibox.svg', alt: '' }), h('h1', {}, 'Jelibox'),
          h('p', {}, 'Soft to use. Sharp on every object.'),
          h('p', {}, annotator ? 'Open one of your assignments above, or pick a workspace on the left.' : 'Select a workspace on the left to see its datasets.')),
        state.user.admin || state.user.manager ? monitorPanel() : null)));
}

function passwordDialog() {
  const view = passwordView(false);
  const overlay = dialog('Change password', view.querySelector('form'));
  overlay.querySelector('form').classList.remove('card');
}

// ------------------------------------------------------------------ boot
async function start() {
  document.querySelectorAll('.overlay').forEach((o) => o.remove());
  if (state.user && state.user.must_change) { render(); return; }
  if (state.user) {
    try {
      state.workspaces = (await api('workspaces')).workspaces;
      state.tasks = (await api('tasks')).tasks;
    } catch (err) { toast(err.message); }
  }
  render();
}

let leaveEditor = null;

async function loadMode() {
  try { const m = await api('mode'); state.mode = m.mode; state.modes = m.modes; } catch (err) { toast(err.message); return; }
  if (!/\/ws\//.test(location.hash) && state.task) render();
}

function render() {
  if (leaveEditor) { leaveEditor(); leaveEditor = null; }
  if (!state.user || state.user.must_change) {
    app.replaceChildren(!state.user ? loginView() : passwordView(true));
    return;
  }
  const old = /^#\/ws\/([^/]+)$/.exec(location.hash);                // a 2.x link: the first task
  if (old) { location.replace(`#/detection/ws/${old[1]}`); return; }
  const route = /^#\/([a-z]+)(?:\/ws\/([^/]+))?$/.exec(location.hash);
  const task = route && state.tasks.some((t) => t.id === route[1] && t.ready) ? route[1] : null;
  if (task !== state.task) {
    state.task = task; setTask(task);
    if (task) {
      localStorage.setItem('jelibox-task', task);
      document.documentElement.style.setProperty('--task', taskOf(task).color);
      loadMode();                                                     // the Label Assistant mode of this task
    }
  }
  if (!state.user.admin && !Object.keys(state.user.roles || {}).length) { app.replaceChildren(noAccessView()); return; }
  if (!task) { app.replaceChildren(taskPicker()); return; }
  if (route[2]) {
    const instance = decodeURIComponent(route[2]);
    app.replaceChildren();
    leaveEditor = openEditor(app, instance, {
      task, taskTitle: taskTitle(task),
      home: () => { location.hash = '#/' + task; },
      toggleTheme: () => { setTheme(theme() === 'dark' ? 'light' : 'dark'); },
      user: state.user,
    });
    return;
  }
  app.replaceChildren(workspacesView());
}

window.addEventListener('hashchange', () => { if (state.user) render(); });

(async function boot() {
  try { state.user = (await api('me')).user; } catch (e) { state.user = null; }
  await start();
})();
