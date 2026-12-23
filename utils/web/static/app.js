// Jelibox web page: sign in, workspace list, mode menu, users. Plain JavaScript, nothing to build.

const app = document.getElementById('app');
const state = { user: null, workspaces: [], selected: null, open: new Set(), mode: null, modes: [], tasks: [], task: null };

import { h, api, toast, dialog, confirmBox, theme, setTheme, whenSignedOut, watchJob, pickServer, setTask } from './ui.js';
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

// ------------------------------------------------------------------ tasks
const taskOf = (id) => state.tasks.find((t) => t.id === id);
const taskTitle = (id) => (taskOf(id) || { title: id }).title;
const TASK_NOTES = {
  detection: 'Boxes around every object. What most models learn from.',
  segmentation: 'The outline of every object (polygons).',
  pose: 'Points on every object (a skeleton), like joints of a person.',
  classification: 'One class for the whole picture.',
};

function taskPicker() {
  const last = localStorage.getItem('jelibox-task');
  const tiles = state.tasks.map((t) => {
    const n = state.workspaces.filter((w) => (w.tasks || []).includes(t.id)).length;
    return h('button', {
      class: 'task-tile' + (t.id === last ? ' on' : ''), style: `--task:${t.color}`, disabled: !t.ready,
      onclick: () => { location.hash = '#/' + t.id; },
    }, h('b', {}, t.title), h('span', {}, TASK_NOTES[t.id] || ''),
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
  side.append(top, bottom);
  if (!mine.length) top.append(h('p', { class: 'muted', style: 'margin:10px' }, `No workspace in ${taskTitle(state.task)} yet. Use "+ Add Workspace", or copy one from below.`));
  if (!others.length) bottom.append(h('p', { class: 'muted', style: 'margin:10px' }, 'None.'));
  for (const ws of others) {
    bottom.append(h('div', { class: 'ws' }, h('div', { class: 'ws-row other' },
      h('span', { class: 'name' }, ws.name),
      h('span', { class: 'chips' }, (ws.tasks || []).length ? ws.tasks.map((t) => h('i', { class: 'chip', style: `--task:${(taskOf(t) || {}).color || '#888'}`, title: taskTitle(t) }, taskTitle(t).replace('Object ', '').replace('Image ', '')))
        : h('i', { class: 'chip none' }, 'no task')),
      h('button', { class: 'btn small', title: `Annotate ${ws.name} for ${taskTitle(state.task)} too`, onclick: () => copyToTask(ws) }, 'Copy here'))));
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
        h('button', { class: 'icon', title: 'Add a dataset to this workspace', onclick: stop(() => addWorkspace(ws.name)) }, '+'),
        h('button', { class: 'icon danger', title: 'Delete this workspace', onclick: stop(() => confirmDelete(ws.name)) }, '🗑'),
        h('span', { class: 'count' }, ws.counted ? ws.images : '')),
      open ? ws.instances.map((i) => h('div', { class: 'inst-row', title: 'Open in the annotation editor', onclick: () => { location.hash = `#/${state.task}/ws/` + encodeURIComponent(i.name); } },
        h('span', { class: 'name' }, i.name),
        h('button', { class: 'icon danger', title: 'Delete this dataset', onclick: stop(() => confirmDelete(ws.name, i.name)) }, '🗑'),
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
    h('button', { class: 'btn danger', onclick: async () => {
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
    h('span', { class: 'who' }, state.user.name),
    state.user.admin ? h('button', { class: 'btn', onclick: manageUsers }, 'Users') : null,
    h('button', { class: 'btn', onclick: () => passwordDialog() }, 'Password'),
    h('button', { class: 'btn', onclick: toggleTheme }, theme() === 'dark' ? 'Light' : 'Dark'),
    h('button', { class: 'btn ghost', onclick: signOut }, 'Sign out'));
}

function workspacesView() {
  const analyzable = state.workspaces.some((w) => w.name === state.selected && (w.tasks || []).includes(state.task));
  return h('div', { style: 'height:100%' },
    header('WORKSPACES',
      h('button', { class: 'task-chip', style: `--task:${(taskOf(state.task) || {}).color}`, title: 'Choose another task', onclick: () => { location.hash = ''; } }, '◂ ' + taskTitle(state.task)),
      state.task === 'classification' || state.task === 'pose' ? null : h('button', { class: 'btn', onclick: chooseMode }, 'Mode: ' + modeTitle()),
      h('button', { class: 'btn', onclick: refresh }, 'Refresh'),
      h('button', { class: 'btn primary', onclick: () => addWorkspace(null) }, '+ Add Workspace'),
      h('button', {
        class: 'btn', disabled: !analyzable, title: analyzable ? `Charts and numbers of "${state.selected}"` : 'Select a workspace first',
        onclick: () => openAnalyze(state.selected),
      }, 'Analyze')),
    h('div', { class: 'shell' }, workspaceTree(),
      h('div', { class: 'stage' }, monitorPanel(), h('div', { class: 'welcome' },
        h('img', { src: '/static/jelibox.svg', alt: '' }), h('h1', {}, 'Jelibox'),
        h('p', {}, 'Soft to use. Sharp on every object.'),
        h('p', {}, 'Select a workspace on the left, then pick a dataset to start annotating.')))));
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
