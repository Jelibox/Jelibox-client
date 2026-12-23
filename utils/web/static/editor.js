// The annotation editor: the same tools, shortcuts and files as the desktop window, in a browser.
// Coordinates of boxes and polygons are ALWAYS original picture pixels; only drawing converts to the screen.
// Pose: a box carries its keypoints as a 6th item, [[x, y, v], ...] in skeleton order (v 0 missing, 1 hidden, 2 visible).

import { h, api, toast, dialog, confirmBox, menuButton } from './ui.js';
import { runAssist, inferDialog, settingsDialog } from './assistant.js';
import { openExportDataset, openExportModel } from './export.js';
import { openTrain } from './train.js';
import { openStream } from './stream.js';
import { agentDialog } from './agents.js';
import { openChat } from './chat.js';

const PICK = '#FFFFFF', HALO = 'rgba(15, 12, 8, .65)', MULTI = '#FFC53D', ACTIVE = '#6B7BFF';   // chosen, its halo, several, the active point
const MIN_BOX = 8;                 // pixels of the original picture (smaller boxes are ignored, like the desktop)
const HISTORY_LIMIT = 200;
const AUTOSAVE_MS = 2500;
const enc = encodeURIComponent;

export function openEditor(root, instance, env) {
  const S = {
    instance, images: [], annotated: new Set(), classes: [], idx: 0, name: null, img: null, imgVersion: 1,
    w: 0, h: 0, version: '0', bboxes: [], polygons: [], masks: [], label: null,   // label: Image Classification's class
    curClass: null, mode: env.task === 'segmentation' ? 'polygon' : 'bbox', force: false, maskMode: false,
    selBox: null, selBoxes: new Set(), selPoly: null, selPt: null, preview: [], maskPts: [],
    hidden: new Set(), showText: true, undo: [], redo: [], prev: null, unreviewed: new Set(),
    view: { scale: 1, ox: 0, oy: 0 }, mouse: null, drag: null, space: false,
    dirty: false, saveState: 'idle', timer: null, busy: false, closed: false, filter: '', gen: 0,
    agent: {},                                  // pictures an AI agent wrote that nobody reviewed yet: name -> run id
    tag: null, tagCounts: null,                 // the picture's split tag (train / valid / test) and the counts of this dataset
    skeleton: null, placing: null,              // Pose: the workspace's skeleton; placing = {box, k}: the next click puts point k
    rights: null,                               // what this account may do here (access.py); null = everything
    assigned: null, readOnly: false,            // an annotator: {picture: {status, note}}; a submitted picture is read-only
    queue: null, reviewing: false,              // a reviewer: the submitted pictures ({picture: row}); reviewing = list only those
  };
  const can = (right) => !S.rights || S.rights.includes(right);
  const isPose = env.task === 'pose';
  let saveChain = Promise.resolve(true);
  let frame = 0;

  // ================================================================== layout
  const canvas = h('canvas', { class: 'ed-canvas', tabindex: 0 });
  const ctx = canvas.getContext('2d');
  const stage = h('div', { class: 'ed-stage' }, canvas,
    h('div', { class: 'ed-zoom' },
      h('button', { class: 'btn small', title: 'Zoom out', onclick: () => zoomBy(1 / 1.25) }, '−'),
      h('button', { class: 'btn small', title: 'Fit the picture (F)', onclick: fit }, 'Fit'),
      h('button', { class: 'btn small', title: 'Zoom in', onclick: () => zoomBy(1.25) }, '+')));

  function hb(label, onclick, opts = {}) {
    const b = h('button', { class: 'btn' + (opts.cls ? ' ' + opts.cls : ''), title: opts.title || '', onclick }, label);
    return b;
  }
  const bUndo = hb('↶', () => undo(), { title: 'Undo (Ctrl+Z)' });
  const bRedo = hb('↷', () => redo(), { title: 'Redo (Ctrl+Y or Ctrl+Shift+Z)' });
  const bMode = hb('Mode', () => toggleMode(), { title: 'Switch between box and polygon (M)' });
  bMode.hidden = env.task !== 'segmentation';                 // polygons belong to Object Segmentation only
  const bSubmit = hb('Submit for review', () => submitWork(), { cls: 'primary', title: 'Send the pictures you saved to the reviewer' });
  bSubmit.hidden = true;
  const bQueue = hb('To review', () => toggleReview(), { title: 'Only the pictures annotators submitted: approve or reject them (Y approves)' });
  bQueue.hidden = true;
  // locked while Claude Code is not installed / not signed in on the server
  let claudeLock = '';
  api('claude').then((c) => {
    if (c.installed && c.logged_in) return;
    claudeLock = c.installed ? 'Locked: Claude Code is installed on the server but not signed in (run `claude` there once).'
      : 'Locked: Claude Code is not installed on the server (install it there and run `claude` once to sign in).';
  }).catch(() => {});
  // the header in groups: where you are | moving | editing | (the role's work) ... | the assistant | Claude | the model
  const bEdit = menuButton('Edit', () => [
    { label: 'Repeat previous picture', hint: 'E', onclick: () => repeat() },
    can('manage') ? { label: `ZeroFill: ${S.maskMode ? 'on' : 'off'}`, title: 'Black out regions of the picture (written to the file when you leave it)', onclick: () => toggleMask() } : null,
    can('manage') ? '-' : null,
    can('manage') ? { label: 'Delete this picture', hint: 'Del', onclick: () => deleteImage() } : null,
  ], { title: 'Repeat, ZeroFill, delete the picture' });
  const bClaude = menuButton('Claude', () => [
    can('manage') && { label: 'Chat with Claude', disabled: !!claudeLock, title: claudeLock || 'Ask Claude to annotate or check this dataset (runs the Claude Code that is signed in on the server)', onclick: () => openChat(ed) },
    { label: "Claude's runs", hint: S.agentN ? String(S.agentN) : '', title: 'What Claude wrote here: check it, accept it or put it back', onclick: () => agentDialog(ed) },
  ], { title: 'Claude: chat and what it wrote' });
  const bModel = menuButton('Model', () => [
    { label: 'Train', hint: 'T', onclick: () => openTrain(ed) },
    { label: 'Export dataset', title: 'Export the dataset (YOLO, Pascal VOC, COCO ...)', onclick: () => openExportDataset(ed) },
    { label: 'Export model', title: 'Export the trained model (ONNX, TensorRT ...)', onclick: () => openExportModel(ed) },
    '-',
    { label: 'Stream', title: 'Run the trained model on a video file or a YouTube link', onclick: () => openStream(ed) },
  ], { title: 'Train, export, stream' });
  const bAssist = hb('Label Assistant', () => settingsDialog(ed), { title: 'Settings of the Label Assistant mode chosen on the workspace page' });
  const bTheme = hb(document.documentElement.dataset.theme === 'dark' ? '☀' : '☾', (e) => {
    env.toggleTheme(); bTheme.textContent = document.documentElement.dataset.theme === 'dark' ? '☀' : '☾'; redraw();
  }, { cls: 'ghost', title: 'Light / dark' });
  const sep = () => h('span', { class: 'tb-sep' });
  const header = h('div', { class: 'header ed-header' },
    h('button', { class: 'btn ghost', title: 'Back to the workspaces (Esc)', onclick: () => leave() }, '⌂'),
    h('div', { class: 'brand' }, h('img', { src: '/static/jelibox.svg', alt: '' }),
      h('div', {}, h('b', {}, 'Jelibox'), h('small', { class: 'ed-title' }, instance))),
    env.taskTitle ? h('span', { class: 'task-chip', title: 'The task you are annotating for' }, env.taskTitle) : null,
    sep(), hb('◀ Prev', () => step(-1), { title: 'A or ←' }), hb('Next ▶', () => step(1), { title: 'D or →' }),
    sep(), bUndo, bRedo, bEdit, bMode,
    bSubmit, bQueue,
    h('div', { class: 'spacer' }),
    hb('Infer', () => inferDialog(ed), { cls: 'primary', title: 'Label this picture or the whole dataset with the Label Assistant (G)' }),
    bAssist, sep(), bClaude, bModel, bTheme);

  const classList = h('div', { class: 'ed-classes' });
  const visList = h('div', { class: 'ed-vis' });
  const textBtn = h('button', { class: 'btn small', onclick: () => { S.showText = !S.showText; textBtn.textContent = S.showText ? 'Hide label text' : 'Show label text'; redraw(); } }, 'Hide label text');
  // the split tag of the picture: which part (train / valid / test) it goes to in every training and export
  const TAGS = [['train', 'Train'], ['valid', 'Valid'], ['test', 'Test']];
  const tagButtons = TAGS.map(([key, label]) => h('button', { class: 'btn small tagbtn', 'data-tag': key, onclick: () => setTag(key),
    title: `Tag this picture ${key}. Click it again to take the tag off.` }, label));
  const tagNote = h('div', { class: 'ed-tagnote' });
  const agentBox = h('div', { class: 'ed-agent', hidden: true });
  const assignBox = h('div', { class: 'ed-agent ed-assign', hidden: true });
  const reviewBox = h('div', { class: 'ed-agent ed-assign', hidden: true });
  const kptList = h('div', { class: 'ed-kpts' });
  const kptSec = h('div', { hidden: !isPose },
    h('div', { class: 'ed-sec' }, h('span', {}, 'KEYPOINTS'), h('span', { class: 'spacer' }),
      h('button', { class: 'btn small', title: 'Names of the points, the lines between them and the mirror pairs', onclick: () => skeletonDialog() }, 'Skeleton')),
    kptList);
  const left = h('div', { class: 'ed-left' },
    assignBox, reviewBox, agentBox,
    h('div', { class: 'ed-sec' }, h('span', {}, 'SPLIT TAG')),
    h('div', { class: 'ed-tags' }, ...tagButtons), tagNote,
    h('div', { class: 'ed-sec' }, h('span', {}, 'CLASSES'), h('span', { class: 'spacer' }),
      h('button', { class: 'btn small primary', title: 'Add a class', onclick: () => addClassDialog() }, '+'),
      h('button', { class: 'btn small danger', title: 'Delete the selected class', onclick: () => deleteClassDialog() }, '−')),
    classList, kptSec,
    h('div', { class: 'ed-sec' }, h('span', {}, 'VISIBILITY'), h('span', { class: 'spacer' }), textBtn),
    visList);

  const info = h('div', { class: 'ed-info' });
  const search = h('input', { type: 'text', placeholder: 'Search pictures', class: 'ed-search', oninput: () => { S.filter = search.value.toLowerCase(); renderImages(); } });
  const classFilter = h('select', { class: 'ed-search', title: 'Only pictures that contain this class', onchange: () => pickClassFilter() },
    h('option', { value: '' }, 'All classes'));
  const imageList = h('div', { class: 'ed-images' });
  const right = h('div', { class: 'ed-right' },
    h('div', { class: 'ed-sec' }, h('span', {}, 'INFORMATION')), info,
    h('div', { class: 'ed-sec' }, h('span', {}, 'IMAGES')), search, classFilter, imageList);

  const modeBadge = h('span', { class: 'ed-badge' });
  const forceLabel = h('span', { class: 'ed-force' });
  const progressLabel = h('span', { class: 'ed-progress' });
  const saveLabel = h('span', { class: 'ed-save' });
  const status = h('div', { class: 'ed-status' }, modeBadge, forceLabel, progressLabel, saveLabel, h('span', { class: 'spacer' }),
    h('span', { class: 'ed-hints' }, isPose ? 'A/D: Navigate · K: Place points · N: Skip point · Right-click point: hidden / remove · E: Repeat · R: Remove · S: Change class · Esc: Exit'
      : 'A/D: Navigate · B: BBox · M: Mode · E: Repeat · R: Remove · S: Change class · Del: Remove img · Esc: Exit'));

  root.append(h('div', { class: 'ed' }, header, h('div', { class: 'ed-body' }, left, stage, right), status));

  // buttons of what this account's role may not do are taken away (the server refuses them anyway)
  function applyRights() {
    const manage = can('manage');
    bAssist.hidden = !manage; bModel.hidden = !manage; bClaude.hidden = !can('review');
    for (const b of left.querySelectorAll('.ed-sec .btn')) if (b !== textBtn) b.hidden = !manage;    // classes + / -, Skeleton
    for (const b of tagButtons) b.disabled = !manage;
    bSubmit.hidden = !S.assigned;
    bQueue.hidden = !can('review');
  }

  // ---- review: the submitted pictures of this dataset, approve or reject with a note
  async function loadQueue() {
    if (!can('review')) return;
    try {
      const { queue } = await api(`ws/${enc(S.instance)}/review`);
      S.queue = Object.fromEntries(queue.map((r) => [r.picture, r]));
    } catch (err) { S.queue = {}; }
    const n = Object.keys(S.queue).length;
    bQueue.textContent = S.reviewing ? `Reviewing (${n} left) - show all` : `To review (${n})`;
    bQueue.classList.toggle('primary', n > 0 || S.reviewing);
    renderImages(); renderAssign(); renderReview();
  }
  function toggleReview() {
    S.reviewing = !S.reviewing;
    loadQueue().then(() => { if (S.reviewing) nextInQueue(true); });
  }
  function nextInQueue(includeCurrent) {
    const names = S.images.filter((n) => S.queue && S.queue[n]);
    if (!names.length) { say('Nothing waits for review.'); S.reviewing = false; loadQueue(); return; }
    const i = S.images.indexOf(names.find((n) => (includeCurrent ? S.images.indexOf(n) >= S.idx : S.images.indexOf(n) > S.idx)) || names[0]);
    if (i !== S.idx || !includeCurrent) go(i);
  }
  function renderReview() {
    const row = S.queue && S.name ? S.queue[S.name] : null;
    reviewBox.hidden = !row;
    if (!row) return;
    reviewBox.replaceChildren(h('div', { class: 'ed-agent-title' }, `Submitted by ${row.annotator}`),
      h('div', { class: 'ed-tagnote' }, (row.saved_by && row.saved_by !== row.annotator ? `Last saved by ${row.saved_by}. ` : '')
        + 'Fix small things yourself, then approve; or reject it with a note and it goes back.'),
      h('div', { class: 'ed-tags' },
        h('button', { class: 'btn small primary', title: 'Y', onclick: () => decide('approve') }, 'Approve'),
        h('button', { class: 'btn small danger', onclick: () => rejectDialog() }, 'Reject')));
  }
  async function decide(decision, note = '') {
    if (!S.queue || !S.queue[S.name]) return;
    if (S.dirty && !(await saveNow())) return;                 // your corrections first
    try {
      await api(`ws/${enc(S.instance)}/review/${enc(S.name)}`, 'POST', { decision, note });
      say(decision === 'approve' ? 'Approved.' : 'Rejected: it went back to the annotator.');
      await loadQueue();
      if (S.reviewing) nextInQueue(false);
    } catch (err) { say(err.message); }
  }
  function rejectDialog() {
    const note = h('textarea', { rows: 3, maxlength: 500, placeholder: 'What to fix, e.g. the box misses the tail', style: 'width:100%' });
    const body = h('div', {}, h('label', {}, 'Note for the annotator'), note);
    const overlay = dialog('Reject', body);
    body.append(h('div', { class: 'row' }, h('button', { class: 'btn', onclick: () => overlay.remove() }, 'Cancel'),
      h('button', { class: 'btn danger', onclick: () => { if (!note.value.trim()) { note.focus(); return; } overlay.remove(); decide('reject', note.value); } }, 'Reject')));
    note.focus();
  }

  // ---- an annotator's assignment: the status of the open picture, and Submit
  const STATUS_TEXT = { todo: 'To do', submitted: 'Submitted: waiting for review (read-only)', approved: 'Approved (read-only)', rejected: 'Rejected: fix it and submit again' };
  function renderAssign() {
    const a = S.assigned && S.name ? S.assigned[S.name] : null;
    assignBox.hidden = !a;
    const mine = !!a && ['todo', 'rejected'].includes(a.status), inQueue = !!(S.queue && S.queue[S.name]);
    S.readOnly = !!S.name && !can('manage') && !mine && !(can('review') && inQueue);
    if (!a) return;
    const left = Object.values(S.assigned).filter((p) => p.status === 'todo' || p.status === 'rejected').length;
    assignBox.replaceChildren(h('div', { class: 'ed-agent-title' }, STATUS_TEXT[a.status] || a.status),
      ...(a.note ? [h('div', {}, `Reviewer: ${a.note}`)] : []),
      h('div', { class: 'ed-tagnote' }, `${left} of ${Object.keys(S.assigned).length} picture(s) still to do. Save them, then press Submit for review.`));
  }
  const readOnlyText = () => (S.assigned && S.assigned[S.name] ? 'This picture waits for review (or is approved): it cannot be changed now.'
    : 'Your role cannot change this picture.');
  async function submitWork() {
    if (S.name && !(await saveNow())) return;                 // only real edits: an untouched picture is not sent empty
    try {
      const res = await api(`ws/${enc(S.instance)}/submit`, 'POST', {});
      S.assigned = res.assigned;
      say(res.submitted ? `${res.submitted} picture(s) sent for review.` : 'Nothing to send: save a picture first (pictures already sent wait for review).');
      renderImages(); renderAssign();
    } catch (err) { say(err.message); }
  }

  // ================================================================== small helpers
  const clone = (o) => JSON.parse(JSON.stringify(o));
  const colorOf = (cls) => (S.classes.find((c) => c.name === cls) || S.classes[0] || { color: '#e5566d' }).color;
  const snap = () => JSON.stringify({ b: S.bboxes, p: S.polygons, m: S.masks, l: S.label });
  const inField = (e) => /^(INPUT|TEXTAREA|SELECT)$/.test((e.target || {}).tagName || '');
  const modalOpen = () => !!document.querySelector('.overlay');
  const clamp = (v, lo, hi) => Math.min(Math.max(v, lo), hi);

  function say(text) { toast(text); }

  function clearSelection() { S.selBox = null; S.selBoxes = new Set(); S.selPoly = null; S.selPt = null; S.placing = null; }
  function hasSelection() { return S.selBox !== null || S.selBoxes.size > 0 || S.selPoly !== null; }

  // ================================================================== history and saving
  function pushUndo() {
    S.unreviewed.delete(S.name);                           // you are editing: it is yours now, SAM 2 may learn from it
    S.undo.push(snap());
    if (S.undo.length > HISTORY_LIMIT) S.undo.shift();
    S.redo = [];
  }
  function restore(text) {
    const o = JSON.parse(text);
    S.bboxes = o.b; S.polygons = o.p; S.masks = o.m; S.label = o.l || null;
    clearSelection(); S.preview = []; S.maskPts = [];
    touch(false);
  }
  function undo() { if (S.readOnly) return; if (S.undo.length) { S.redo.push(snap()); restore(S.undo.pop()); } }
  function redo() { if (S.readOnly) return; if (S.redo.length) { S.undo.push(snap()); restore(S.redo.pop()); } }

  // An edit was made: save soon, redraw, refresh the panels.
  function touch(markDirty = true) {
    if (markDirty) { S.dirty = true; S.saveState = 'unsaved'; scheduleSave(); }
    redraw(); updatePanels();
  }
  function scheduleSave() {
    clearTimeout(S.timer);
    S.timer = setTimeout(() => { if (!S.drag && !S.closed) saveNow(); }, AUTOSAVE_MS);
  }

  function payload(force = false) {
    return { bboxes: S.bboxes, polygons: S.polygons, masks: S.masks, label: S.label, version: S.version, force, reviewed: !S.unreviewed.has(S.name) };
  }

  // Saves the open picture. `always` writes even when nothing changed and the picture was already saved once
  // (leaving a picture marks it as done, like the desktop window). Resolves true when it is safe to go on.
  function saveNow(always = false) {
    saveChain = saveChain.then(() => doSave(always)).catch(() => false);
    return saveChain;
  }

  async function doSave(always) {
    if (!S.name || S.closed || S.readOnly) return true;
    if (!S.dirty && !always) return true;
    if (!S.dirty && env.task === 'classification') return true;   // leaving a picture without a class does not mark it
    if (!S.dirty && S.noMark === S.name) return true;      // an agent's annotations were reverted: leaving must not mark it as done
    if (!S.dirty && S.annotated.has(S.name) && !S.masks.length) return true;
    clearTimeout(S.timer);
    const name = S.name;
    S.saveState = 'saving'; updateStatus();
    try {
      let res;
      try {
        res = await api(`ws/${enc(S.instance)}/annotations/${enc(name)}`, 'PUT', payload());
      } catch (err) {
        if (!err.data || !err.data.conflict) throw err;
        const mine = await conflictChoice();
        if (mine === 'cancel') { S.saveState = 'unsaved'; updateStatus(); return false; }
        if (mine === 'theirs') { await reloadAnnotations(); S.dirty = false; S.saveState = 'saved'; updateStatus(); return true; }
        res = await api(`ws/${enc(S.instance)}/annotations/${enc(name)}`, 'PUT', payload(true));
      }
      if (name !== S.name) return true;                     // moved on while saving (cannot happen: navigation waits)
      S.version = res.version; S.dirty = false; S.saveState = 'saved';
      S.annotated.add(name);
      if (res.masks) {                                      // ZeroFill is in the file now: show the real pixels
        S.masks = []; S.undo = []; S.redo = []; S.imgVersion += 1;
        S.img = await loadImg(imageUrl(name));
      }
      renderImages(); updatePanels(); redraw();
      return true;
    } catch (err) {
      S.saveState = 'error'; updateStatus();
      say('Could not save: ' + err.message);
      return false;
    }
  }

  function conflictChoice() {
    return new Promise((resolve) => {
      const body = h('div', {}, h('p', {}, 'Someone else saved this picture while you were editing it.'),
        h('p', { class: 'muted' }, 'Keep your version (theirs is overwritten), take theirs (your changes are dropped), or decide later.'));
      const overlay = dialog('This picture was changed', body, true);
      const done = (v) => { overlay.remove(); resolve(v); };
      body.append(h('div', { class: 'row' },
        h('button', { class: 'btn', onclick: () => done('cancel') }, 'Decide later'),
        h('button', { class: 'btn', onclick: () => done('theirs') }, 'Take theirs'),
        h('button', { class: 'btn danger', onclick: () => done('mine') }, 'Keep mine')));
    });
  }

  // Last chance when the tab closes: a keepalive request outlives the page.
  function flush() {
    if (S.dirty && S.name && !S.closed) {
      api(`ws/${enc(S.instance)}/annotations/${enc(S.name)}`, 'PUT', payload(), { keepalive: true }).catch(() => {});
    }
  }

  // ================================================================== pictures
  const imageUrl = (name) => `/api/ws/${enc(S.instance)}/image/${enc(name)}?v=${S.imgVersion}`;
  function loadImg(url) {
    return new Promise((resolve, reject) => {
      const im = new Image();
      im.onload = () => resolve(im);
      im.onerror = () => reject(new Error('The picture could not be loaded.'));
      im.src = url;
    });
  }

  async function reloadAnnotations() {
    const a = await api(`ws/${enc(S.instance)}/annotations/${enc(S.name)}`);
    S.bboxes = a.bboxes; S.polygons = a.polygons; S.version = a.version; S.masks = []; S.label = a.label || null;
    S.undo = []; S.redo = []; clearSelection(); S.preview = []; S.maskPts = [];
    redraw(); updatePanels();
  }

  async function show(i) {
    const gen = ++S.gen;
    const name = S.images[i];
    S.busy = true;
    try {
      const [a, im] = await Promise.all([api(`ws/${enc(S.instance)}/annotations/${enc(name)}`), loadImg(imageUrl(name))]);
      if (gen !== S.gen) return;
      S.idx = i; S.name = name; S.img = im; S.w = a.width; S.h = a.height;
      S.bboxes = a.bboxes; S.polygons = a.polygons; S.version = a.version; S.masks = []; S.tag = a.tag || null; S.label = a.label || null;
      S.undo = []; S.redo = []; clearSelection(); S.preview = []; S.maskPts = []; S.dirty = false; S.saveState = 'idle'; S.noMark = null;
      try { localStorage.setItem('jelibox-last-' + S.instance, name); } catch (e) { /* private mode */ }
      fit(); renderImages(); renderTags(); renderAgent(); renderAssign(); renderReview(); updatePanels();
    } catch (err) {
      say(err.message);
    } finally { S.busy = false; }
  }

  function renderTags() {
    for (const b of tagButtons) b.classList.toggle('on', b.dataset.tag === S.tag);
    const c = S.tagCounts;
    tagNote.textContent = c ? `This dataset: ${c.train} train · ${c.valid} valid · ${c.test} test` + (c.untagged ? ` · ${c.untagged} without a tag` : '') : '';
  }

  async function setTag(key) {
    if (!S.name || S.busy) return;
    try {
      const res = await api(`ws/${enc(S.instance)}/tag/${enc(S.name)}`, 'PUT', { tag: S.tag === key ? null : key });
      S.tag = res.tag || null; S.tagCounts = res.counts;
      renderTags(); updateInfo();
    } catch (err) { say(err.message); }
  }

  // ---- what Claude wrote: the person checks it picture by picture (or under Claude > Claude's runs, run by run)
  async function loadAgent() {
    try {
      const got = await api(`ws/${enc(S.instance)}/agent/pending`);
      S.agent = got.pending || {}; S.deleting = new Set(got.deleting || []);
    } catch (err) { S.agent = {}; S.deleting = new Set(); }
    const n = Object.keys(S.agent).length;
    S.agentN = n;
    bClaude.firstChild.textContent = n ? `Claude (${n})` : 'Claude';
    bClaude.classList.toggle('primary', n > 0);
    renderAgent(); renderImages();
  }

  function renderAgent() {
    const run = S.name && S.agent[S.name] && can('review');
    agentBox.hidden = !run;
    if (!run) return;
    const n = Object.keys(S.agent).length, drop = S.deleting && S.deleting.has(S.name);
    agentBox.replaceChildren(
      h('div', { class: 'ed-agent-title' }, drop ? 'Claude proposes deleting this picture' : 'Claude wrote this picture'),
      h('div', { class: 'ed-tagnote' }, drop
        ? `${n} picture(s) wait for your check. Delete removes the picture and its annotations for good; Keep it drops the proposal.`
        : `${n} picture(s) wait for your check. Accept keeps it, Revert puts the old annotations back.`),
      h('div', { class: 'ed-tags' },
        h('button', { class: drop ? 'btn small danger' : 'btn small primary', onclick: () => decideHere('accept') }, drop ? 'Delete' : 'Accept'),
        h('button', { class: drop ? 'btn small primary' : 'btn small danger', onclick: () => decideHere('revert') }, drop ? 'Keep it' : 'Revert'),
        h('button', { class: 'btn small', title: 'Skip to the next picture to check', onclick: () => reviewNext() }, 'Next ▶')));
  }

  async function decideHere(action) {
    const run = S.name && S.agent[S.name];
    if (!run || S.busy) return;
    if (S.dirty && !(await saveNow(true))) return;                  // your own edits first: they make the picture yours
    try {
      const out = await api(`ws/${enc(S.instance)}/agent/runs/${run}/${action}`, 'POST', { names: [S.name] });
      if (action === 'revert') {
        say(out.reverted ? 'Put back the previous annotations.' : 'Left as it is: you edited it after Claude.');
        const fresh = await api(`ws/${enc(S.instance)}`);
        S.annotated = new Set(fresh.annotated);
        if (!S.annotated.has(S.name)) S.noMark = S.name;
        await reloadAnnotations(); renderImages();
      } else if (out.deleted) {
        await env_refreshList();
        return;
      } else say('Accepted.');
      await loadAgent();
      if (Object.keys(S.agent).length) reviewNext();
    } catch (err) { say(err.message); }
  }

  // pictures were deleted by an accepted proposal: read the list again and open a picture that still exists
  async function env_refreshList() {
    const fresh = await api(`ws/${enc(S.instance)}`);
    S.images = fresh.images; S.annotated = new Set(fresh.annotated); S.dirty = false;
    const keep = Math.min(S.idx, S.images.length - 1);
    S.name = null;
    await loadAgent();
    if (!S.images.length) { say('All pictures were deleted.'); env.home(); return; }
    say('Deleted.');
    await show(keep);
  }

  function reviewNext(includeCurrent = false) {
    const waiting = S.images.map((name, i) => [name, i]).filter(([name]) => S.agent[name]);
    if (!waiting.length) { say('Nothing is waiting for your check.'); return; }
    const next = waiting.find(([, i]) => (includeCurrent ? i >= S.idx : i > S.idx)) || waiting[0];
    go(next[1]);
  }

  async function go(i) {
    if (S.nav || S.busy || !S.images.length) return;
    S.nav = true;                                           // one move at a time: a held key must not race itself
    try {
      if (S.name && !(await saveNow(true))) return;
      // Repeat copies the picture you just LEFT, saved or not (the desktop does the same). It used to be set only when
      // a save really happened, so leaving an untouched picture kept the older one.
      if (S.name) S.prev = clone({ bboxes: S.bboxes, polygons: S.polygons });
      await show(((i % S.images.length) + S.images.length) % S.images.length);
    } finally { S.nav = false; }
  }
  const step = (d) => go(S.idx + d);

  async function deleteImage() {
    if (!S.name || S.busy) return;
    if (!(await confirmBox('Delete picture', `Delete the picture "${S.name}" and all its annotations?\n\nThis cannot be undone!`, 'Delete', true))) return;
    try {
      const res = await api(`ws/${enc(S.instance)}/images/${enc(S.name)}`, 'DELETE');
      S.images = res.images; S.annotated = new Set(res.annotated); S.dirty = false; S.name = null;
      if (!S.images.length) { say('All pictures were deleted.'); env.home(); return; }
      await show(Math.min(S.idx, S.images.length - 1));
    } catch (err) { say(err.message); }
  }

  function repeat() {
    if (!S.prev || (!S.prev.bboxes.length && !S.prev.polygons.length)) { say('No previous annotations to repeat.'); return; }
    pushUndo();
    S.bboxes = clone(S.prev.bboxes); S.polygons = clone(S.prev.polygons);
    clearSelection(); touch();
  }

  // ================================================================== view
  function resize() {
    const r = stage.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.max(1, Math.round(r.width * dpr));
    canvas.height = Math.max(1, Math.round(r.height * dpr));
    canvas.style.width = r.width + 'px'; canvas.style.height = r.height + 'px';
    if (S.fitted && S.img) fit(); else redraw();             // a window that changed size: keep the picture centred
  }
  function cssSize() { const r = stage.getBoundingClientRect(); return { w: r.width, h: r.height }; }
  // the size of a picture that fits the window: zooming out never goes below it (as when you press Next / Previous)
  function fitScale() {
    const { w, h: hh } = cssSize();
    return Math.min((w - 40) / S.w, (hh - 40) / S.h, 3);
  }
  function fit() {
    const { w, h: hh } = cssSize();
    if (!S.w || !S.h || w < 50 || hh < 50) { redraw(); return; }
    const scale = fitScale();
    S.view = { scale, ox: (w - S.w * scale) / 2, oy: (hh - S.h * scale) / 2 };
    S.fitted = true;
    redraw(); updateInfo();
  }
  function zoomAt(factor, sx, sy) {
    const v = S.view, low = S.w && S.h ? fitScale() : 0.05;
    if (v.scale * factor <= low * 1.0001) { fit(); return; }          // zoomed out as far as it goes: centred, like a fresh picture
    const next = clamp(v.scale * factor, low, 30);
    const k = next / v.scale;
    S.view = { scale: next, ox: sx - (sx - v.ox) * k, oy: sy - (sy - v.oy) * k };
    S.fitted = false;
    redraw(); updateInfo();
  }
  function zoomBy(f) { const { w, h: hh } = cssSize(); zoomAt(f, w / 2, hh / 2); }

  function point(e) {
    const r = canvas.getBoundingClientRect();
    const sx = e.clientX - r.left, sy = e.clientY - r.top, v = S.view;
    return { sx, sy, x: (sx - v.ox) / v.scale, y: (sy - v.oy) / v.scale };
  }
  const inside = (p) => ({ x: clamp(p.x, 0, S.w), y: clamp(p.y, 0, S.h) });
  const toScreen = (x, y) => [S.view.ox + x * S.view.scale, S.view.oy + y * S.view.scale];

  // ================================================================== drawing
  function redraw() { if (!frame) frame = requestAnimationFrame(() => { frame = 0; draw(); }); }

  function draw() {
    if (S.closed) return;
    const dpr = window.devicePixelRatio || 1;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const { w, h: hh } = cssSize();
    ctx.clearRect(0, 0, w, hh);
    if (!S.img) return;
    const v = S.view;
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(S.img, v.ox, v.oy, S.w * v.scale, S.h * v.scale);

    ctx.fillStyle = '#000';                                // ZeroFill regions waiting to be written
    for (const region of S.masks) { path(region); ctx.fill(); }
    if (env.task === 'classification') {                                           // Image Classification: the picture's class as a banner
      const text = S.label || 'No class yet - press 1-9 or click a class';
      ctx.font = 'bold 20px system-ui, sans-serif';
      const tw = ctx.measureText(text).width;
      ctx.fillStyle = S.label ? colorOf(S.label) : 'rgba(0,0,0,.6)';
      ctx.fillRect(v.ox + 10, v.oy + 10, tw + 28, 40);
      ctx.fillStyle = '#fff'; ctx.fillText(text, v.ox + 24, v.oy + 37);
    }

    S.polygons.forEach((poly, i) => {
      if (S.hidden.has(poly[1])) return;
      const color = colorOf(poly[1]), sel = i === S.selPoly;
      path(poly[0]);
      ctx.fillStyle = hexA(color, sel ? 0.28 : 0.14); ctx.fill();
      if (sel) { ctx.lineWidth = 6; ctx.strokeStyle = HALO; ctx.stroke(); }
      ctx.lineWidth = sel ? 3 : 2; ctx.strokeStyle = sel ? PICK : color; ctx.stroke();
      if (sel) for (let k = 0; k < poly[0].length; k++) handle(poly[0][k], k === S.selPt);
      if (S.showText && poly[0].length) {
        const [px, py] = toScreen(poly[0][0][0], poly[0][0][1]);
        ctx.font = '12px "Segoe UI", sans-serif'; ctx.fillStyle = color; ctx.fillText(poly[1], px + 5, py - 6);
      }
    });

    S.bboxes.forEach((b, i) => {
      if (S.hidden.has(b[4])) return;
      const single = i === S.selBox, multi = S.selBoxes.has(i);
      // the class colour stays on the label; a chosen box gets a white line on a dark halo, which reads on any picture
      // and never looks like a class (several chosen with Shift: amber)
      const color = colorOf(b[4]);
      const [x1, y1] = toScreen(b[0], b[1]), [x2, y2] = toScreen(b[2], b[3]);
      if (single || multi) { ctx.lineWidth = 6; ctx.strokeStyle = HALO; ctx.strokeRect(x1, y1, x2 - x1, y2 - y1); }
      ctx.lineWidth = single || multi ? 3 : 2; ctx.strokeStyle = single ? PICK : multi ? MULTI : color; ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
      if (single) for (const [hx, hy] of handleSpots(x1, y1, x2, y2)) square(hx, hy);
      if (S.showText) {
        ctx.font = '12px "Segoe UI", sans-serif';
        const tw = ctx.measureText(b[4]).width;
        ctx.fillStyle = color; ctx.fillRect(x1, y1 - 18, tw + 8, 18);
        ctx.fillStyle = '#fff'; ctx.fillText(b[4], x1 + 4, y1 - 5);
      }
    });

    if (isPose) S.bboxes.forEach((b, i) => { if (!S.hidden.has(b[4]) && b[5]) drawKeypoints(b, i); });

    if (S.preview.length) drawPreview(S.preview, S.mode === 'polygon' && !S.maskMode ? colorOf(S.curClass) : '#ff6464');
    if (S.maskPts.length) drawPreview(S.maskPts, '#ff6464');

    if (S.drag && S.drag.type === 'draw') {                // the box being drawn
      const a = S.drag.start, m = S.drag.now || a;
      const [x1, y1] = toScreen(Math.min(a.x, m.x), Math.min(a.y, m.y)), [x2, y2] = toScreen(Math.max(a.x, m.x), Math.max(a.y, m.y));
      ctx.lineWidth = 2; ctx.strokeStyle = '#00c8ff'; ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    }
    if (S.drag && S.drag.type === 'select') {              // shift + drag selection rectangle
      const a = S.drag.start, m = S.drag.now || a;
      const [x1, y1] = toScreen(Math.min(a.x, m.x), Math.min(a.y, m.y)), [x2, y2] = toScreen(Math.max(a.x, m.x), Math.max(a.y, m.y));
      ctx.setLineDash([6, 4]); ctx.lineWidth = 1.5; ctx.strokeStyle = MULTI; ctx.strokeRect(x1, y1, x2 - x1, y2 - y1); ctx.setLineDash([]);
    }

    if (S.force) { ctx.lineWidth = 3; ctx.strokeStyle = '#c83c3c'; ctx.strokeRect(v.ox + 3, v.oy + 3, S.w * v.scale - 6, S.h * v.scale - 6); }

    if (S.mouse && !(S.drag && S.drag.type === 'pan') && (S.maskMode || S.mode === 'bbox' || S.preview.length)) crosshair(S.mouse);
  }

  // the skeleton's lines between points that are there, then the points: filled = visible, hollow = hidden
  function drawKeypoints(b, i) {
    const color = colorOf(b[4]), pts = b[5], names = S.skeleton ? S.skeleton.keypoints : [];
    ctx.lineWidth = 2; ctx.strokeStyle = color;
    for (const [a, c] of (S.skeleton ? S.skeleton.edges : [])) {
      if (!pts[a] || !pts[c] || !pts[a][2] || !pts[c][2]) continue;
      const [x1, y1] = toScreen(pts[a][0], pts[a][1]), [x2, y2] = toScreen(pts[c][0], pts[c][1]);
      ctx.setLineDash(pts[a][2] === 1 || pts[c][2] === 1 ? [4, 3] : []);
      ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
    }
    ctx.setLineDash([]);
    pts.forEach((pt, k) => {
      const next = S.placing && S.placing.box === i && S.placing.k === k;
      if (!pt[2]) return;
      const [x, y] = toScreen(pt[0], pt[1]);
      ctx.beginPath(); ctx.arc(x, y, next ? 6 : 4.5, 0, 7);
      ctx.fillStyle = pt[2] === 2 ? color : '#fff'; ctx.fill();
      ctx.lineWidth = 1.5; ctx.strokeStyle = pt[2] === 2 ? '#fff' : color; ctx.stroke();
      if (S.showText && i === S.selBox && names[k]) {
        ctx.font = '11px "Segoe UI", sans-serif'; ctx.fillStyle = '#fff'; ctx.strokeStyle = 'rgba(0,0,0,.7)'; ctx.lineWidth = 3;
        ctx.strokeText(names[k], x + 7, y - 6); ctx.fillText(names[k], x + 7, y - 6);
      }
    });
  }

  function path(points) {
    ctx.beginPath();
    points.forEach(([x, y], i) => { const [sx, sy] = toScreen(x, y); if (i) ctx.lineTo(sx, sy); else ctx.moveTo(sx, sy); });
    ctx.closePath();
  }
  function hexA(hex, a) {
    const n = parseInt(hex.slice(1), 16);
    return `rgba(${n >> 16 & 255},${n >> 8 & 255},${n & 255},${a})`;
  }
  function handleSpots(x1, y1, x2, y2) {
    const mx = (x1 + x2) / 2, my = (y1 + y2) / 2;
    return [[x1, y1], [mx, y1], [x2, y1], [x2, my], [x2, y2], [mx, y2], [x1, y2], [x1, my]];
  }
  function square(x, y) {
    ctx.fillStyle = '#fff'; ctx.strokeStyle = HALO; ctx.lineWidth = 1.5;
    ctx.fillRect(x - 4, y - 4, 8, 8); ctx.strokeRect(x - 4, y - 4, 8, 8);
  }
  function handle(p, active) {
    const [x, y] = toScreen(p[0], p[1]);
    ctx.beginPath(); ctx.arc(x, y, active ? 6 : 4.5, 0, 7);
    ctx.fillStyle = active ? ACTIVE : '#fff'; ctx.fill(); ctx.lineWidth = 1.5; ctx.strokeStyle = HALO; ctx.stroke();
  }
  function drawPreview(points, color) {
    ctx.lineWidth = 2; ctx.strokeStyle = color; ctx.beginPath();
    points.forEach(([x, y], i) => { const [sx, sy] = toScreen(x, y); if (i) ctx.lineTo(sx, sy); else ctx.moveTo(sx, sy); });
    if (S.mouse) ctx.lineTo(S.mouse.sx, S.mouse.sy);
    ctx.stroke();
    points.forEach((p, i) => {
      const [sx, sy] = toScreen(p[0], p[1]);
      ctx.beginPath(); ctx.arc(sx, sy, i === 0 && points.length >= 3 ? 7 : 3.5, 0, 7);
      ctx.fillStyle = i === 0 ? '#fff' : color; ctx.fill(); ctx.stroke();
    });
  }
  function crosshair(m) {
    const { w, h: hh } = cssSize();
    for (const [width, style, dash] of [[3, 'rgba(0,0,0,.35)', []], [1, 'rgba(255,255,255,.95)', [5, 3]]]) {
      ctx.lineWidth = width; ctx.strokeStyle = style; ctx.setLineDash(dash);
      ctx.beginPath(); ctx.moveTo(m.sx, 0); ctx.lineTo(m.sx, hh); ctx.moveTo(0, m.sy); ctx.lineTo(w, m.sy); ctx.stroke();
    }
    ctx.setLineDash([]);
  }

  // ================================================================== mouse
  const dist = (sx, sy, [x, y]) => { const [px, py] = toScreen(x, y); return Math.hypot(sx - px, sy - py); };

  function boxAt(p) {
    let best = null, area = Infinity;
    S.bboxes.forEach((b, i) => {
      if (S.hidden.has(b[4])) return;
      if (p.x >= b[0] && p.x <= b[2] && p.y >= b[1] && p.y <= b[3]) {
        const a = (b[2] - b[0]) * (b[3] - b[1]);
        if (a < area) { area = a; best = i; }
      }
    });
    return best;
  }
  function handleAt(b, sx, sy) {
    const [x1, y1] = toScreen(b[0], b[1]), [x2, y2] = toScreen(b[2], b[3]);
    const modes = ['tl', 't', 'tr', 'r', 'br', 'b', 'bl', 'l'];
    const size = Math.max(12, 12 * Math.max(S.view.scale, 0.5));
    const spots = handleSpots(x1, y1, x2, y2);
    for (let i = 0; i < 8; i++) if (Math.abs(sx - spots[i][0]) < size && Math.abs(sy - spots[i][1]) < size) return modes[i];
    return null;
  }
  function polygonVertexAt(p) {
    for (let i = 0; i < S.polygons.length; i++) {
      if (S.hidden.has(S.polygons[i][1])) continue;
      const pts = S.polygons[i][0];
      for (let k = 0; k < pts.length; k++) if (dist(p.sx, p.sy, pts[k]) <= 8) return [i, k];
    }
    return null;
  }
  function inPolygon(x, y, pts) {
    let c = false;
    for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) {
      const [xi, yi] = pts[i], [xj, yj] = pts[j];
      if ((yi > y) !== (yj > y) && x < (xj - xi) * (y - yi) / (yj - yi) + xi) c = !c;
    }
    return c;
  }

  function keypointAt(p) {
    for (let i = S.bboxes.length - 1; i >= 0; i--) {
      const b = S.bboxes[i];
      if (S.hidden.has(b[4]) || !b[5]) continue;
      for (let k = 0; k < b[5].length; k++) if (b[5][k][2] && dist(p.sx, p.sy, b[5][k]) <= 8) return [i, k];
    }
    return null;
  }
  const emptyPoints = () => (S.skeleton ? S.skeleton.keypoints : []).map(() => [0, 0, 0]);
  // the next point to put after k: the first missing one further on (skipped points stay missing)
  function nextMissing(i, from) {
    const pts = (S.bboxes[i] || [])[5] || [];
    for (let k = from; k < pts.length; k++) if (!pts[k][2]) return k;
    return null;
  }
  function startPlacing(i, k = null) {
    const at = k === null ? nextMissing(i, 0) : k;
    S.placing = at === null ? null : { box: i, k: at };
    S.selBox = i; S.selBoxes = new Set();
    if (k === null && at === null) say('Every point of this box is placed. Drag a point to move it, right-click it to hide or remove it.');
    updatePanels(); redraw();
  }
  function advancePlacing() {
    const pl = S.placing;
    if (!pl) return;
    const k = nextMissing(pl.box, pl.k + 1);
    S.placing = k === null ? null : { box: pl.box, k };
  }
  function poseDown(e, p) {
    const hit = keypointAt(p);
    if (hit) {
      if (S.selBox !== hit[0]) S.placing = null;
      S.selBox = hit[0]; S.selBoxes = new Set();
      S.drag = { type: 'kpt', box: hit[0], k: hit[1], pushed: false }; updatePanels(); redraw(); return true;
    }
    const pl = S.placing;                                   // placing: every click is the next point (Esc first to resize the box)
    if (pl && S.bboxes[pl.box]) {
      const q = inside(p);
      pushUndo(); S.selBox = pl.box;
      S.bboxes[pl.box][5][pl.k] = [Math.round(q.x * 100) / 100, Math.round(q.y * 100) / 100, e.shiftKey ? 1 : 2];
      advancePlacing(); touch(); return true;
    }
    return false;
  }

  function onDown(e) {
    if (!S.img || S.busy) return;
    canvas.focus();
    const p = point(e);
    if (e.button === 1 || (e.button === 0 && S.space)) {
      S.drag = { type: 'pan', sx: p.sx, sy: p.sy, ox: S.view.ox, oy: S.view.oy };
      canvas.setPointerCapture(e.pointerId); e.preventDefault(); return;
    }
    if (S.readOnly) { if (e.button === 0) say(readOnlyText()); return; }
    if (e.button === 2) { rightClick(p); return; }
    if (e.button !== 0) return;
    canvas.setPointerCapture(e.pointerId);

    if (S.maskMode) { addPoint(S.maskPts, p, finishMask); return; }
    if (env.task === 'classification') return;                                     // one class for the whole picture: nothing to draw
    if (S.mode === 'polygon') { polygonDown(p); return; }
    if (isPose && poseDown(e, p)) return;

    // box mode
    if (e.shiftKey) { S.selBox = null; S.selBoxes = new Set(); S.drag = { type: 'select', start: inside(p), now: inside(p) }; redraw(); return; }
    S.selBoxes = new Set(); S.selBox = null; S.selPoly = null;
    if (S.force) { S.drag = { type: 'draw', start: inside(p), now: inside(p) }; redraw(); return; }
    const i = boxAt(p);
    if (i !== null) {
      S.selBox = i;
      const mode = handleAt(S.bboxes[i], p.sx, p.sy);
      S.drag = mode ? { type: 'resize', mode, pushed: false } : { type: 'move', last: inside(p), pushed: false };
      updatePanels(); redraw(); return;
    }
    S.drag = { type: 'draw', start: inside(p), now: inside(p) };
    updatePanels(); redraw();
  }

  function onMove(e) {
    const p = point(e);
    S.mouse = p;
    const d = S.drag;
    if (!d) { if (S.img && (S.maskMode || S.mode === 'bbox' || S.preview.length)) redraw(); return; }
    const q = inside(p);
    if (d.type === 'pan') { S.view.ox = d.ox + p.sx - d.sx; S.view.oy = d.oy + p.sy - d.sy; S.fitted = false; redraw(); return; }
    if (d.type === 'draw' || d.type === 'select') { d.now = q; redraw(); return; }
    if (d.type === 'kpt') {
      if (!d.pushed) { pushUndo(); d.pushed = true; }
      const pt = S.bboxes[d.box][5][d.k];
      S.bboxes[d.box][5][d.k] = [q.x, q.y, pt[2] || 2];
      S.dirty = true; redraw(); return;
    }
    if (d.type === 'move' && S.selBox !== null) {
      const b = S.bboxes[S.selBox];
      let dx = q.x - d.last.x, dy = q.y - d.last.y;
      dx = clamp(dx, -b[0], S.w - b[2]); dy = clamp(dy, -b[1], S.h - b[3]);
      if (dx || dy) {
        if (!d.pushed) { pushUndo(); d.pushed = true; }
        b[0] += dx; b[2] += dx; b[1] += dy; b[3] += dy; d.last = { x: d.last.x + dx, y: d.last.y + dy };
        if (b[5]) for (const pt of b[5]) if (pt[2]) { pt[0] = clamp(pt[0] + dx, 0, S.w); pt[1] = clamp(pt[1] + dy, 0, S.h); }
        S.dirty = true; redraw();
      }
      return;
    }
    if (d.type === 'resize' && S.selBox !== null) {
      if (!d.pushed) { pushUndo(); d.pushed = true; }
      const b = S.bboxes[S.selBox], min = 5 / S.view.scale, m = d.mode;
      if (m.includes('l')) b[0] = Math.min(q.x, b[2] - min);
      if (m.includes('r')) b[2] = Math.max(q.x, b[0] + min);
      if (m.includes('t')) b[1] = Math.min(q.y, b[3] - min);
      if (m.includes('b')) b[3] = Math.max(q.y, b[1] + min);
      S.dirty = true; redraw(); return;
    }
    if (d.type === 'vertex') {
      if (!d.pushed) { pushUndo(); d.pushed = true; }
      S.polygons[S.selPoly][0][S.selPt] = [q.x, q.y];
      S.dirty = true; redraw();
    }
  }

  function onUp(e) {
    const d = S.drag;
    if (!d) return;
    S.drag = null;
    try { canvas.releasePointerCapture(e.pointerId); } catch (err) { /* not captured */ }
    if (d.type === 'draw') {
      const a = d.start, b = d.now || a;
      let x1 = Math.round(Math.min(a.x, b.x)), y1 = Math.round(Math.min(a.y, b.y));
      let x2 = Math.round(Math.max(a.x, b.x)), y2 = Math.round(Math.max(a.y, b.y));
      x1 = clamp(x1, 0, S.w - 2); y1 = clamp(y1, 0, S.h - 2);
      x2 = Math.max(x1 + 2, Math.min(x2, S.w)); y2 = Math.max(y1 + 2, Math.min(y2, S.h));
      if (x2 - x1 >= MIN_BOX && y2 - y1 >= MIN_BOX && S.curClass) {
        pushUndo(); S.bboxes.push(isPose ? [x1, y1, x2, y2, S.curClass, emptyPoints()] : [x1, y1, x2, y2, S.curClass]); clearSelection(); d.created = true;
        if (isPose) { S.selBox = S.bboxes.length - 1; startPlacing(S.selBox); }   // a new box: click its points in order
      }
      S.force = false;                                      // "Force" is for one box, like the desktop
    } else if (d.type === 'select') {
      const a = d.start, b = d.now || a;
      const sx1 = Math.min(a.x, b.x), sx2 = Math.max(a.x, b.x), sy1 = Math.min(a.y, b.y), sy2 = Math.max(a.y, b.y);
      S.selBoxes = new Set();
      if ((sx2 - sx1) * S.view.scale > 4 && (sy2 - sy1) * S.view.scale > 4) {
        S.bboxes.forEach((bb, i) => { if (!S.hidden.has(bb[4]) && bb[0] < sx2 && bb[2] > sx1 && bb[1] < sy2 && bb[3] > sy1) S.selBoxes.add(i); });
      }
      redraw(); updatePanels(); return;
    }
    if (d.type === 'pan') { redraw(); return; }
    touch(Boolean(d.pushed || d.created));                  // a click that changed nothing is not an edit
  }

  function polygonDown(p) {
    if (!S.curClass) return;
    const hit = polygonVertexAt(p);
    if (hit && !S.preview.length) {
      S.selPoly = hit[0]; S.selPt = hit[1]; S.selBox = null; S.selBoxes = new Set();
      S.drag = { type: 'vertex', pushed: false }; updatePanels(); redraw(); return;
    }
    addPoint(S.preview, p, finishPolygon);
  }

  function addPoint(list, p, finish) {
    const q = inside(p);
    if (list.length >= 3 && dist(p.sx, p.sy, list[0]) < 10) { finish(); return; }
    list.push([q.x, q.y]); redraw();
  }

  function rightClick(p) {
    if (S.maskMode) { S.maskPts = []; redraw(); return; }
    if (isPose) {                                           // a point: visible -> hidden -> removed
      const hit = keypointAt(p);
      if (hit) {
        pushUndo();
        const pt = S.bboxes[hit[0]][5][hit[1]];
        S.bboxes[hit[0]][5][hit[1]] = pt[2] === 2 ? [pt[0], pt[1], 1] : [0, 0, 0];
        touch();
      }
      return;
    }
    if (S.mode !== 'polygon') return;
    const hit = polygonVertexAt(p);
    if (hit) {
      if (S.polygons[hit[0]][0].length > 3) { pushUndo(); S.polygons[hit[0]][0].splice(hit[1], 1); S.selPt = null; touch(); }
      return;
    }
    if (S.preview.length) { S.preview = []; redraw(); }
  }

  function cleanPoints(list) {
    const out = [];
    for (const pt of list) { const last = out[out.length - 1]; if (!last || last[0] !== pt[0] || last[1] !== pt[1]) out.push(pt); }
    return out;
  }
  function finishPolygon() {
    const pts = cleanPoints(S.preview);
    if (pts.length < 3) { say('A polygon needs at least 3 different points.'); return; }
    pushUndo(); S.polygons.push([pts, S.curClass]); S.preview = []; clearSelection(); S.selPoly = S.polygons.length - 1;
    touch();
  }
  function finishMask() {
    const pts = cleanPoints(S.maskPts);
    if (pts.length < 3) { say('A region needs at least 3 different points.'); return; }
    pushUndo(); S.masks.push(pts); S.maskPts = []; touch();
  }

  function onDouble(e) {
    if (!S.img || S.readOnly) return;
    const p = point(e);
    if (S.maskMode) { if (S.maskPts.length) finishMask(); return; }
    if (S.mode === 'polygon' && S.preview.length) { finishPolygon(); return; }
    const i = boxAt(p);
    if (i !== null) { reassign('bbox', i); return; }
    for (let k = 0; k < S.polygons.length; k++) if (!S.hidden.has(S.polygons[k][1]) && inPolygon(p.x, p.y, S.polygons[k][0])) { reassign('polygon', k); return; }
  }

  function onWheel(e) {
    if (!S.img) return;
    e.preventDefault();
    if (S.drag && S.drag.type !== 'pan') return;
    const p = point(e);
    zoomAt(e.deltaY < 0 ? 1.12 : 1 / 1.12, p.sx, p.sy);
  }

  // ================================================================== editing commands
  function deleteSelected() {
    if (!hasSelection()) return;
    pushUndo();
    if (S.selBox !== null) S.bboxes.splice(S.selBox, 1);
    else if (S.selBoxes.size) S.bboxes = S.bboxes.filter((_, i) => !S.selBoxes.has(i));
    else if (S.selPoly !== null) S.polygons.splice(S.selPoly, 1);
    clearSelection(); touch();
  }
  function nextClass(cls) {
    const names = S.classes.map((c) => c.name), i = names.indexOf(cls);
    return names[((i < 0 ? 0 : i) + 1) % names.length];
  }
  function changeClassSelected() {
    if (S.selBox !== null) { pushUndo(); S.bboxes[S.selBox][4] = nextClass(S.bboxes[S.selBox][4]); touch(); }
    else if (S.selPoly !== null) { pushUndo(); S.polygons[S.selPoly][1] = nextClass(S.polygons[S.selPoly][1]); touch(); }
  }
  function reassign(kind, index) {
    const current = kind === 'bbox' ? S.bboxes[index][4] : S.polygons[index][1];
    const body = h('div', {});
    const overlay = dialog('Change class', body);
    for (const c of S.classes) {
      body.append(h('button', { class: 'mode' + (c.name === current ? ' on' : ''), onclick: () => {
        overlay.remove();
        if (c.name === current) return;
        pushUndo();
        if (kind === 'bbox') S.bboxes[index][4] = c.name; else S.polygons[index][1] = c.name;
        touch();
      } }, h('b', {}, c.name)));
    }
  }
  function toggleMode() {
    if (env.task === 'detection') { toast('Object Detection draws boxes. Polygons belong to Object Segmentation.'); return; }
    if (S.maskMode) toggleMask();
    S.mode = S.mode === 'bbox' ? 'polygon' : 'bbox';
    S.preview = []; clearSelection(); S.drag = null;
    toast(S.mode === 'polygon' ? 'Polygon mode: click to add points, double-click or Enter to finish, right-click a point to delete it.'
      : 'Box mode: drag to draw a box. B forces a new box over an existing one.');
    updatePanels(); redraw();
  }
  function toggleMask() {
    S.maskMode = !S.maskMode; S.maskPts = []; S.preview = []; clearSelection();
    bEdit.classList.toggle('primary', S.maskMode);              // ZeroFill is on: the Edit menu says so (and the status bar)
    if (S.maskMode) toast('ZeroFill: click points (3 or more), double-click or Enter to finish. The area is written black into the picture when you leave it. Ctrl+Z undoes.');
    redraw(); updateStatus();
  }
  function toggleForce() { S.force = !S.force; updateStatus(); redraw(); }
  function selectClass(i) {
    if (i < 0 || i >= S.classes.length) return;
    S.curClass = S.classes[i].name;
    if (env.task === 'classification') { setLabel(S.curClass, true); return; }
    renderClasses(); updateInfo();
  }
  // Image Classification: give the open picture its class (null = none), save, and move to the next one when asked.
  function setLabel(cls, advance) {
    if (!S.name) return;
    pushUndo(); S.label = cls; touch();
    renderClasses(); updateInfo();
    if (advance && cls && S.idx < S.images.length - 1) setTimeout(() => step(1), 150);
  }

  // ================================================================== classes
  function addClassDialog() {
    const name = h('input', { type: 'text', maxlength: 32, placeholder: 'letters, digits, _ or -' });
    const error = h('div', { class: 'error', hidden: true });
    const body = h('div', {}, h('label', {}, 'Class name (32 characters at most)'), name, error);
    const overlay = dialog('Add class', body);
    const submit = async () => {
      try {
        if (!(await saveNow())) return;
        const res = await api(`ws/${enc(S.instance)}/classes`, 'POST', { name: name.value.trim() });
        S.classes = res.classes; S.curClass = name.value.trim();
        overlay.remove(); renderClasses(); renderClassFilter(); renderVisibility(); updatePanels();
      } catch (err) { error.textContent = err.message; error.hidden = false; }
    };
    name.addEventListener('keydown', (e) => { if (e.key === 'Enter') submit(); });
    body.append(h('div', { class: 'row' }, h('button', { class: 'btn', onclick: () => overlay.remove() }, 'Cancel'),
      h('button', { class: 'btn primary', onclick: submit }, 'Add')));
    name.focus();
  }

  async function deleteClassDialog() {
    if (!S.curClass) { say('Select a class to delete first.'); return; }
    const cls = S.curClass;
    const here = S.bboxes.filter((b) => b[4] === cls).length + S.polygons.filter((p) => p[1] === cls).length;
    const ok = await confirmBox('Delete class',
      `Deleting the class "${cls}" will:\n\n  • remove it from the dataset\n  • delete ${here} annotation(s) in this picture\n  • update all label files of the workspace\n  • it cannot be undone!\n\nAre you sure?`, 'Delete class', true);
    if (!ok) return;
    try {
      if (!(await saveNow())) return;
      const res = await api(`ws/${enc(S.instance)}/classes/${enc(cls)}`, 'DELETE');
      S.classes = res.classes; S.annotated = new Set(res.annotated);
      S.hidden.delete(cls);
      S.curClass = S.classes.length ? S.classes[0].name : null;
      await reloadAnnotations();
      renderClasses(); renderClassFilter(); renderVisibility(); renderImages();
      say(res.message);
    } catch (err) { say(err.message); }
  }

  // ================================================================== panels
  function renderClasses() {
    classList.replaceChildren(...S.classes.map((c, i) => h('div', {
      class: 'ed-class' + ((env.task === 'classification' ? c.name === S.label : c.name === S.curClass) ? ' on' : ''), onclick: () => selectClass(i), title: `Press ${i + 1}`,
    }, h('i', { style: `background:${c.color}` }), h('span', {}, `${i + 1}. ${c.name}`))));
  }
  function renderVisibility() {
    visList.replaceChildren(...S.classes.map((c) => {
      const box = h('input', { type: 'checkbox', onchange: () => { if (box.checked) S.hidden.delete(c.name); else S.hidden.add(c.name); updatePanels(); redraw(); } });
      box.checked = !S.hidden.has(c.name);
      return h('label', { class: 'ed-visrow' }, box, h('span', {}, c.name), h('b', { 'data-count': c.name }, '0'));
    }));
  }
  // Picture list limited to a class: the server answers from the saved label files, and the open picture is kept
  // up to date from the screen (it may hold edits that are not saved yet).
  async function pickClassFilter() {
    S.classFilter = classFilter.value;
    S.byClass = null;
    if (S.classFilter) {
      try { S.byClass = (await api(`ws/${enc(S.instance)}/by-class`)).classes; } catch (err) { say(err.message); S.classFilter = ''; classFilter.value = ''; }
    }
    renderImages();
  }
  function hasClass(name) {
    if (name === S.name) return S.bboxes.some((b) => b[4] === S.classFilter) || S.polygons.some((p) => p[1] === S.classFilter);
    return ((S.byClass || {})[S.classFilter] || []).includes(name);
  }
  function renderClassFilter() {
    const keep = S.classFilter || '';
    classFilter.replaceChildren(h('option', { value: '' }, 'All classes'), ...S.classes.map((c) => h('option', { value: c.name }, c.name)));
    classFilter.value = S.classes.some((c) => c.name === keep) ? keep : '';
    S.classFilter = classFilter.value;
  }
  function renderImages() {
    const rows = [];
    S.images.forEach((name, i) => {
      if (S.filter && !name.toLowerCase().includes(S.filter)) return;
      if (S.classFilter && !hasClass(name)) return;
      if (S.reviewing && !(S.queue && S.queue[name])) return;
      const st = S.assigned && S.assigned[name] ? ' st-' + S.assigned[name].status : '';
      rows.push(h('div', { class: 'ed-img' + (i === S.idx ? ' on' : '') + (S.annotated.has(name) ? ' done' : '') + (S.agent[name] ? ' agent' : '') + st, 'data-i': i, title: S.agent[name] ? name + ' (written by Claude: check it)' : name,
        onclick: () => go(i) }, name));
    });
    imageList.replaceChildren(...rows);
    const on = imageList.querySelector('.on');
    if (on) on.scrollIntoView({ block: 'nearest' });
  }
  function updateStatus() {
    const pl = S.placing, names = S.skeleton ? S.skeleton.keypoints : [];
    modeBadge.textContent = S.maskMode ? '⬛ ZEROFILL' : env.task === 'classification' ? '▣ CLASS: 1-9 GIVE IT, 0 TAKES IT OFF'
      : pl ? `● CLICK ${names[pl.k] || pl.k + 1} (${pl.k + 1}/${names.length}) · SHIFT+CLICK: HIDDEN · N: SKIP · ESC: STOP`
        : isPose ? '▭ BOX + KEYPOINTS' : S.mode === 'polygon' ? '◆ POLYGON MODE' : '▭ BBOX MODE';
    modeBadge.className = 'ed-badge' + (S.mode === 'polygon' || S.maskMode || pl ? ' amber' : '');
    forceLabel.textContent = S.force ? 'Force: ON' : 'Force: OFF';
    forceLabel.className = 'ed-force' + (S.force ? ' on' : '');
    const n = S.annotated.size, total = S.images.length;
    progressLabel.textContent = `Annotated: ${n} / ${total}  (${total ? Math.round(100 * n / total) : 0}%)`;
    saveLabel.textContent = { idle: '', unsaved: 'Unsaved changes', saving: 'Saving ...', saved: 'Saved', error: 'Not saved!' }[S.saveState];
    saveLabel.className = 'ed-save ' + S.saveState;
    bMode.textContent = S.mode === 'polygon' ? 'Mode: Polygon' : 'Mode: Box';
    bUndo.disabled = !S.undo.length; bRedo.disabled = !S.redo.length;
  }
  // INFORMATION: the picture, the dataset's progress, this picture's annotations and the size of every object
  function updateInfo() {
    if (!S.name) { info.replaceChildren(); return; }
    const done = S.annotated.size, total = S.images.length, pct = total ? (100 * done / total) : 0;
    let visible = 0, hidden = 0;
    for (const b of S.bboxes) (S.hidden.has(b[4]) ? hidden++ : visible++);
    for (const p of S.polygons) (S.hidden.has(p[1]) ? hidden++ : visible++);
    const kv = (pairs) => h('dl', { class: 'kv' }, ...pairs.filter(Boolean).flatMap(([k, v]) => [h('dt', {}, k), h('dd', { title: String(v) }, v)]));
    const nodes = [
      h('h5', {}, 'Picture'),
      kv([['Name', S.name], ['Position', `${S.idx + 1} / ${total}`], ['Size', `${S.w} × ${S.h} px`], ['Zoom', `${S.view.scale.toFixed(2)}×`],
        ['Split', S.tag || 'no tag']]),
      h('h5', {}, 'Dataset'),
      h('div', { class: 'pbar' }, h('i', { style: `width:${pct}%` })),
      kv([['Annotated', `${done} / ${total} (${pct.toFixed(0)}%)`], ['Remaining', total - done]]),
      h('h5', {}, 'Annotations'),
      kv([[env.task === 'classification' ? 'Class' : 'Drawing as', (env.task === 'classification' ? S.label : S.curClass) || '-'],
        env.task === 'classification' ? null : ['Boxes', S.bboxes.length],
        env.task === 'segmentation' ? ['Polygons', S.polygons.length] : null,
        hidden ? ['Visible / hidden', `${visible} / ${hidden}`] : null,
        isPose ? ['Keypoints', `${S.bboxes.reduce((n, b) => n + (b[5] || []).filter((pt) => pt[2]).length, 0)} placed (${(S.skeleton || { keypoints: [] }).keypoints.length} per box)`] : null]),
    ];
    // the size of every object in this picture, in original pixels (a polygon through its bounding box)
    const sizes = [];
    for (const b of S.bboxes) sizes.push([b[4], Math.abs(b[2] - b[0]), Math.abs(b[3] - b[1]), S.hidden.has(b[4])]);
    for (const p of S.polygons) {
      const xs = p[0].map((q) => q[0]), ys = p[0].map((q) => q[1]);
      if (xs.length) sizes.push([p[1], Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys), S.hidden.has(p[1])]);
    }
    if (sizes.length) {
      nodes.push(h('h5', {}, 'Object sizes (px, original)'), h('div', { class: 'sizes' },
        ...sizes.slice(0, 40).flatMap(([cls, w, hh, off], i) => [h('span', { class: off ? 'off' : '' }, `${i + 1}. ${cls}`), h('span', { class: off ? 'off' : '' }, `${Math.round(w)} × ${Math.round(hh)}`)]),
        ...(sizes.length > 40 ? [h('span', {}, `... ${sizes.length - 40} more`), h('span')] : [])),
      kv([['Smallest side', `${Math.round(Math.min(...sizes.map((x) => Math.min(x[1], x[2]))))} px`]]));
    }
    info.replaceChildren(...nodes);
  }
  function updatePanels() {
    const counts = {};
    for (const b of S.bboxes) counts[b[4]] = (counts[b[4]] || 0) + 1;
    for (const p of S.polygons) counts[p[1]] = (counts[p[1]] || 0) + 1;
    if (S.label) counts[S.label] = 1;
    if (env.task === 'classification') renderClasses();          // the picture's class is the highlighted one
    if (isPose) renderKeypoints();
    visList.querySelectorAll('[data-count]').forEach((el) => { el.textContent = counts[el.dataset.count] || 0; });
    updateStatus(); updateInfo();
  }

  // Pose: the points of the selected box; a click on a name puts that point next
  function renderKeypoints() {
    const names = S.skeleton ? S.skeleton.keypoints : [], b = S.selBox !== null ? S.bboxes[S.selBox] : null;
    if (!b) { kptList.replaceChildren(h('div', { class: 'ed-tagnote' }, 'Draw a box, then click its points in order. Select a box to see its points.')); return; }
    kptList.replaceChildren(...names.map((name, k) => {
      const v = (b[5] && b[5][k] || [0, 0, 0])[2], next = S.placing && S.placing.box === S.selBox && S.placing.k === k;
      return h('div', { class: 'ed-kpt' + (next ? ' on' : ''), title: 'Click to put this point next', onclick: () => startPlacing(S.selBox, k) },
        h('span', { class: 'ed-kpt-v' }, v === 2 ? '●' : v === 1 ? '○' : '·'), h('span', {}, `${k + 1}. ${name}`));
    }));
  }

  // Pose: names of the points, lines and mirror pairs of the workspace (one skeleton for every class)
  async function skeletonDialog() {
    let form;
    try { form = (await api(`ws/${enc(S.instance)}/skeleton`)).form; } catch (err) { say(err.message); return; }
    const area = (value, rows) => h('textarea', { rows, spellcheck: 'false', style: 'width:100%;font-family:monospace' }, value);
    const names = area(form.keypoints, 8), edges = area(form.edges, 6), mirror = area(form.mirror, 4);
    const error = h('div', { class: 'error', hidden: true });
    const body = h('div', { class: 'sk-form' },
      h('p', { class: 'muted' }, 'One skeleton for every class of this workspace. Points can be renamed or added at the end at any time; ' +
        'fewer points only while no object is saved.'),
      h('label', {}, 'Keypoints, in order (one name per line, no spaces)'), names,
      h('label', {}, 'Lines drawn between points (one "a - b" per line)'), edges,
      h('label', {}, 'Mirror pairs: what a left-right flip swaps (one "left - right" per line)'), mirror, error);
    const overlay = dialog('Skeleton', body);
    const coco = () => {
      names.value = 'nose\nleft_eye\nright_eye\nleft_ear\nright_ear\nleft_shoulder\nright_shoulder\nleft_elbow\nright_elbow\nleft_wrist\nright_wrist\nleft_hip\nright_hip\nleft_knee\nright_knee\nleft_ankle\nright_ankle';
      edges.value = ['left_ankle - left_knee', 'left_knee - left_hip', 'right_ankle - right_knee', 'right_knee - right_hip', 'left_hip - right_hip',
        'left_shoulder - left_hip', 'right_shoulder - right_hip', 'left_shoulder - right_shoulder', 'left_shoulder - left_elbow', 'right_shoulder - right_elbow',
        'left_elbow - left_wrist', 'right_elbow - right_wrist', 'left_eye - right_eye', 'nose - left_eye', 'nose - right_eye', 'left_eye - left_ear',
        'right_eye - right_ear', 'left_ear - left_shoulder', 'right_ear - right_shoulder'].join('\n');
      mirror.value = ['left_eye - right_eye', 'left_ear - right_ear', 'left_shoulder - right_shoulder', 'left_elbow - right_elbow',
        'left_wrist - right_wrist', 'left_hip - right_hip', 'left_knee - right_knee', 'left_ankle - right_ankle'].join('\n');
    };
    const submit = async () => {
      try {
        if (!(await saveNow())) return;
        const res = await api(`ws/${enc(S.instance)}/skeleton`, 'PUT', { keypoints: names.value, edges: edges.value, mirror: mirror.value });
        S.skeleton = res.skeleton;
        const k = S.skeleton.keypoints.length;
        for (const b of S.bboxes) b[5] = ((b[5] || []).concat(emptyPoints())).slice(0, k);
        S.placing = null;
        overlay.remove(); updatePanels(); redraw(); say('Skeleton saved.');
      } catch (err) { error.textContent = err.message; error.hidden = false; }
    };
    body.append(h('div', { class: 'row' },
      h('button', { class: 'btn', title: 'The 17 points of a person, as in the COCO dataset and the Ultralytics pose models', onclick: coco }, 'COCO person template'),
      h('span', { class: 'spacer' }),
      h('button', { class: 'btn', onclick: () => overlay.remove() }, 'Cancel'),
      h('button', { class: 'btn primary', onclick: submit }, 'Save')));
  }

  // ================================================================== keyboard
  function onKey(e) {
    if (S.closed) return;
    if (e.code === 'Space' && !inField(e) && !modalOpen()) { S.space = e.type === 'keydown'; if (e.type === 'keydown') e.preventDefault(); return; }
    if (e.type !== 'keydown' || inField(e) || modalOpen()) return;
    const key = e.key, low = key.toLowerCase(), ctrl = e.ctrlKey || e.metaKey;
    if (ctrl && low === 'z') { e.preventDefault(); e.shiftKey ? redo() : undo(); return; }
    if (ctrl && low === 'y') { e.preventDefault(); redo(); return; }
    if (ctrl || e.altKey) return;
    if (S.readOnly && (/^[0-9rsekbn]$/.test(low) || key === 'Delete')) { say(readOnlyText()); return; }
    if (key === 'ArrowLeft' || low === 'a') { e.preventDefault(); step(-1); }
    else if (key === 'ArrowRight' || low === 'd') { e.preventDefault(); step(1); }
    else if (low === 'r') deleteSelected();
    else if (low === 's') changeClassSelected();
    else if (low === 'e') repeat();
    else if (low === 'b') toggleForce();
    else if (low === 'y' && S.queue && S.queue[S.name]) decide('approve');
    else if (low === 'k' && isPose) { if (S.selBox !== null) startPlacing(S.selBox); else say('Select a box first (click it).'); }
    else if (low === 'n' && isPose && S.placing) { advancePlacing(); updatePanels(); redraw(); }
    else if (low === 'm') toggleMode();
    else if (low === 'f') fit();
    else if (low === 'g') runAssist(ed);
    else if (low === 't') { if (can('manage')) openTrain(ed); }
    else if (key === 'Delete') { if (can('manage')) deleteImage(); }
    else if (key === 'Enter') { if (S.maskMode) { if (S.maskPts.length) finishMask(); } else if (S.mode === 'polygon' && S.preview.length) finishPolygon(); }
    else if (key === 'Escape') escape();
    else if (/^[1-9]$/.test(key)) selectClass(Number(key) - 1);
    else if (key === '0' && env.task === 'classification') setLabel(null, false);
  }
  function escape() {
    if (S.maskMode) { if (S.maskPts.length) { S.maskPts = []; redraw(); } else toggleMask(); return; }
    if (S.placing) { S.placing = null; updatePanels(); redraw(); return; }
    if (S.preview.length) { S.preview = []; redraw(); return; }
    leave();
  }

  async function leave() {
    if (S.name && !(await saveNow(true))) return;
    env.home();
  }

  // ================================================================== what the Label Assistant needs from the editor
  const ed = {
    instance,
    name: () => S.name,
    annotations: () => ({ bboxes: S.bboxes, polygons: S.polygons }),
    polygon: () => S.mode === 'polygon',
    can: (right) => can(right),
    setLabel: (cls, advance) => setLabel(cls, advance),
    saveNow: () => saveNow(),
    apply(result) {                                        // new annotations from Infer: undoable, not yet reviewed
      if (S.readOnly) return;
      toast(result.message);
      if (!result.added) return;
      pushUndo();
      S.bboxes.push(...result.bboxes); S.polygons.push(...result.polygons);
      S.unreviewed.add(S.name);
      clearSelection(); touch();
    },
    async agentChanged(deleted) {                          // a run was accepted / reverted in Claude's runs
      if (deleted) { try { await env_refreshList(); } catch (err) { say(err.message); } return; }
      try {
        const fresh = await api(`ws/${enc(S.instance)}`);
        S.annotated = new Set(fresh.annotated);
        if (S.name && !S.annotated.has(S.name)) S.noMark = S.name;
        await reloadAnnotations();
      } catch (err) { say(err.message); }
      await loadAgent();
    },
    async refreshTags() {                                  // the Train window changed the split tags (Refresh, Reset, Mix)
      try {
        const fresh = await api(`ws/${enc(S.instance)}`);
        S.tagCounts = fresh.tag_counts || null;
        if (S.name) S.tag = (await api(`ws/${enc(S.instance)}/annotations/${enc(S.name)}`)).tag || null;
        updatePanels();
      } catch (err) { /* the numbers come back with the next picture */ }
    },
    reviewNext: () => reviewNext(true),
    async reloadAll() {                                    // Auto-annotate wrote files: show what is on disk now
      try {
        const fresh = await api(`ws/${enc(S.instance)}`);
        S.annotated = new Set(fresh.annotated);
        await reloadAnnotations(); renderImages(); updatePanels();
      } catch (err) { say(err.message); }
    },
  };

  // ================================================================== start and stop
  const onPageHide = () => flush();
  const onVisibility = () => { if (document.visibilityState === 'hidden') flush(); };
  const onResize = () => resize();
  canvas.addEventListener('pointerdown', onDown);
  canvas.addEventListener('pointermove', onMove);
  canvas.addEventListener('pointerup', onUp);
  canvas.addEventListener('pointercancel', onUp);
  canvas.addEventListener('pointerleave', () => { if (!S.drag) { S.mouse = null; redraw(); } });
  canvas.addEventListener('dblclick', onDouble);
  canvas.addEventListener('wheel', onWheel, { passive: false });
  canvas.addEventListener('contextmenu', (e) => e.preventDefault());
  window.addEventListener('keydown', onKey);
  window.addEventListener('keyup', onKey);
  window.addEventListener('resize', onResize);
  window.addEventListener('pagehide', onPageHide);
  document.addEventListener('visibilitychange', onVisibility);

  (async function start() {
    try {
      const info0 = await api(`ws/${enc(instance)}`);
      S.images = info0.images; S.annotated = new Set(info0.annotated); S.classes = info0.classes; S.tagCounts = info0.tag_counts || null;
      S.skeleton = info0.skeleton || null; S.rights = info0.rights || null; S.assigned = info0.assigned || null; applyRights();
      await loadQueue();
      S.curClass = S.classes.length ? S.classes[0].name : null;
      if (!S.images.length) { say(can('manage') ? 'This dataset has no pictures.' : 'No picture of this dataset is assigned to you yet.'); env.home(); return; }
      renderClasses(); renderClassFilter(); renderVisibility(); resize();
      await loadAgent();
      let first = 0;
      try { first = Math.max(0, S.images.indexOf(localStorage.getItem('jelibox-last-' + instance))); } catch (e) { /* private mode */ }
      await show(first);
    } catch (err) {
      say(err.message);
      env.home();
    }
  })();

  return function cleanup() {
    flush();
    S.closed = true;
    clearTimeout(S.timer);
    window.removeEventListener('keydown', onKey);
    window.removeEventListener('keyup', onKey);
    window.removeEventListener('resize', onResize);
    window.removeEventListener('pagehide', onPageHide);
    document.removeEventListener('visibilitychange', onVisibility);
  };
}
