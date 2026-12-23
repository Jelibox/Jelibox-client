// The Train window: setup (the same fields in every mode, plus the head choice in Custom Model mode) and the progress
// view. The training runs on the server and goes on when this page is closed; opening the window again shows it.

import { h, api, toast, dialog, confirmBox, notice, watchJob, pickServer, taskQuery } from './ui.js';
import { splitBar, augPicker } from './export.js';

const enc = encodeURIComponent;

const YOLO_COLUMNS = [['epoch', 'Epoch'], ['box_loss', 'Box'], ['cls_loss', 'Cls'], ['dfl_loss', 'DFL'], ['precision', 'Precision'],
  ['recall', 'Recall'], ['map50', 'mAP50'], ['map5095', 'mAP50-95'], ['seconds', 'Time']];
// Image Classification: the job sends top-1 / top-5 accuracy in map50 / map5095 and the loss in cls_loss
const CLS_COLUMNS = [['epoch', 'Epoch'], ['cls_loss', 'Loss'], ['map50', 'Top-1'], ['map5095', 'Top-5'], ['seconds', 'Time']];
// Pose: box mAP plus the mAP of the keypoints (OKS) and the keypoint loss
const POSE_COLUMNS = [['epoch', 'Epoch'], ['box_loss', 'Box'], ['pose_loss', 'Pose'], ['map50', 'Box mAP50'],
  ['pose_map50', 'Pose mAP50'], ['pose_map5095', 'Pose mAP50-95'], ['seconds', 'Time']];
const HEAD_COLUMNS = [['epoch', 'Epoch'], ['loss', 'Loss'], ['acc', 'Accuracy'], ['f1', 'Macro-F1'], ['seconds', 'Time']];

function fmtTime(seconds) {
  seconds = Math.max(0, Math.round(seconds));
  const m = Math.floor(seconds / 60), s = String(seconds % 60).padStart(2, '0');
  return seconds >= 3600 ? `${Math.floor(seconds / 3600)}:${String(m % 60).padStart(2, '0')}:${s}` : `${m}:${s}`;
}

function cell(key, value) {
  if (key === 'epoch') return value;
  if (key === 'seconds') return fmtTime(value);
  if (key === 'acc') return `${(value * 100).toFixed(1)}%`;
  return Number(value).toFixed(3);
}

export async function openTrain(ed) {
  if (ed.name()) await ed.saveNow();                       // the labels on screen must be on disk before they are counted
  const base = `ws/${enc(ed.instance)}`;
  let info, mode;
  try { [info, mode] = await Promise.all([api(`${base}/train?polygon=${ed.polygon() ? 1 : 0}`), api('mode')]); }
  catch (err) { toast(err.message); return; }
  const body = h('div', { class: 'form' });
  const overlay = dialog('Train model', body, true);
  overlay.firstChild.classList.add('xwide');
  let timer = null;
  const close = () => { clearTimeout(timer); overlay.remove(); };
  if (info.run) showProgress(info.run); else showSetup();

  // ================================================================== setup
  function showSetup() {
    const classify = info.task === 'classify';                       // Image Classification: a -cls model, no head
    const headChoice = mode.mode === 'custom_head' && !classify;
    let kind = headChoice ? 'head' : 'yolo';
    const c = info.counts, classes = info.classes;
    const labelled = () => c.labelled || 0, background = () => c.background || 0;
    const error = h('div', { class: 'error', hidden: true });

    // --- type
    const typeBox = h('div', { class: 'xcard' });
    const radios = [];
    if (headChoice) {
      typeBox.append(h('div', { class: 'xhead' }, h('b', {}, 'TRAINING TYPE')));
      for (const [value, title, note] of [
        ['head', 'Head only (fast)', 'Fits a small head on a frozen detector. Minutes on a CPU. Used by the Custom Model mode.'],
        ['yolo', 'Full YOLO training (every layer)', 'Trains all the weights, with Ultralytics\' own augmentation and loss. Much slower: a GPU is strongly recommended. The model is used by YOLO-World mode as My trained model.']]) {
        const r = h('input', { type: 'radio', name: 'kind', onchange: () => { kind = value; applyKind(); } });
        r.checked = value === kind; radios.push(r);
        typeBox.append(h('label', { class: 'check big' }, r, ' ', h('b', {}, title)), h('p', { class: 'muted', style: 'margin:0 0 6px 26px;font-size:12px' }, note));
      }
    }

    // --- data
    const dataInfo = h('div', {}), counted = h('span', { class: 'muted', style: 'font-size:12px' }), notes = h('div', { style: 'color:var(--amber);font-size:12px' });
    const refresh = h('button', { class: 'btn small', onclick: recount, title: 'Count the pictures again' }, '⟳ Refresh');
    const resplitBtn = h('button', { class: 'btn small', onclick: openResplit, title: 'Give every picture of this workspace a new split (train / valid / test). The training follows the split the pictures have now.' }, 'Re-split');
    const tagInfo = h('div', { class: 'muted', style: 'font-size:12px;margin:2px 0 6px;white-space:pre-line' });
    const valShare = h('input', { type: 'number', min: 5, max: 50, value: 20, onchange: () => drawData() });
    const bg = h('input', { type: 'checkbox', onchange: () => drawData() }); bg.checked = !!background();
    const bgLabel = h('label', { class: 'check' }, bg, h('span', {}));
    const headVal = h('div', { class: 'inline' }, h('span', { class: 'muted' }, 'Validation share (last images)'), valShare, '%');
    const yoloSplit = h('div', {}, bgLabel);
    const dataCard = h('div', { class: 'xcard' }, h('div', { class: 'xhead' }, h('b', {}, 'DATA')), dataInfo,
      h('div', { class: 'inline', style: 'margin:6px 0' }, refresh, resplitBtn, counted), tagInfo, headVal, yoloSplit, notes);

    function drawData() {
      const n = labelled();
      counted.textContent = c.counted ? `Counted ${new Date(c.counted * 1000).toLocaleString()}. Press Refresh after you add, delete or label pictures; the training itself always uses the files as they are when it starts.`
        : 'Not counted yet. Press Refresh to count the pictures (the training counts them itself when it starts).';
      bgLabel.lastChild.textContent = ` Use the ${background()} pictures with nothing in them as background (they teach the model what is NOT there)`;
      bgLabel.style.display = kind === 'yolo' && background() && !classify ? '' : 'none';
      resplitBtn.style.display = kind === 'yolo' ? '' : 'none';
      if (!c.counted) { dataInfo.textContent = 'The pictures of this workspace were not counted yet.'; notes.textContent = ''; tagInfo.textContent = ''; return; }
      let text = `${n} labelled images`;
      const now = splitNow();
      tagInfo.hidden = kind !== 'yolo';
      tagInfo.textContent = now.untagged
        ? `${now.untagged} picture(s) have no split yet (they come from an older version) and train. Re-split gives every picture one.`
        : 'The training follows the split the pictures have. Re-split changes it.';
      if (n >= 2) {
        let tr, va, te;
        if (kind === 'yolo') {
          [tr, va, te] = [now.train, now.valid, now.test];
          if (bg.checked && background()) text += ` + ${background()} with nothing in them (background)`;
        } else {
          const share = Math.max(5, Math.min(50, parseInt(valShare.value, 10) || 20));
          va = Math.max(1, Math.round(n * share / 100)); tr = n - va; te = 0;
        }
        text += `: ${tr} to train, ${va} to validate` + (te ? `, ${te} to test.` : '.');
      } else text += '.';
      const per = classes.map((k, i) => [k, (c.boxes || [])[i] || 0]);
      const used = per.filter(([, k]) => k).map(([name, k]) => `${k} ${name}`);
      dataInfo.textContent = text + (used.length ? '\nBoxes per class: ' + used.join(', ') : '');
      dataInfo.style.whiteSpace = 'pre-line';
      const ns = [];
      if (n < info.min_labelled) ns.push(`At least ${info.min_labelled} labelled images are needed.`);
      const unused = per.filter(([, k]) => !k).map(([name]) => name);
      if (unused.length && used.length) ns.push('No examples yet for: ' + unused.join(', ') + ' (it will not learn them).');
      if (kind === 'yolo' && n >= 2 && !now.valid) ns.push('No picture is in the valid part: the training has nothing to score itself on. Press Re-split.');
      notes.textContent = ns.join('  ');
    }
    // the split the labelled pictures (and the background ones, when ticked) have now; a picture without a split trains
    function splitNow() {
      const a = c.tags || {}, b = bg.checked && background() ? (c.tags_background || {}) : {};
      const sum = (k) => (a[k] || 0) + (b[k] || 0);
      return { train: sum('train') + sum('untagged'), valid: sum('valid'), test: sum('test'), untagged: sum('untagged') };
    }
    function openResplit() {
      const total = c.images || 0, now = splitNow(), seen = now.train + now.valid + now.test || 1;
      const none = !now.valid && !now.test;               // nothing is split yet (an older workspace): start from the usual 70 / 20 / 10
      const bar = splitBar({ train: none ? 70 : Math.round(100 * now.train / seen), valid: none ? 20 : Math.round(100 * now.valid / seen), total });
      const mix = h('input', { type: 'checkbox' });
      const go = h('button', { class: 'btn primary' }, 'Re-split');
      const box = h('div', {},
        h('p', { class: 'muted', style: 'white-space:pre-line' }, `Every picture of this workspace (${total}, labelled or not) gets a new split at the shares below. The split they have now is replaced, also the tags you set by hand.\nIn order, the first pictures train, then valid, then test: the near-duplicate frames of a video stay together. Mix makes it random.`),
        bar.node, h('label', { class: 'check' }, mix, ' Mix the pictures first (random)'),
        h('div', { class: 'row' }, h('button', { class: 'btn', onclick: () => overlay.remove() }, 'Cancel'), go));
      const overlay = dialog('Re-split', box, true);
      go.onclick = async () => {
        const g = bar.get();
        go.disabled = true;
        try {
          const started = await api(`${base}/train/resplit`, 'POST', { train_pct: g.train, valid_pct: g.valid, mix: mix.checked });
          overlay.remove();
          await watchJob('Splitting the pictures', started);
          const fresh = await api(`${base}/train?polygon=${ed.polygon() ? 1 : 0}`);
          Object.assign(info, fresh); Object.assign(c, fresh.counts);
          toast('Split done.');
          if (ed.refreshTags) ed.refreshTags();
          drawData();
        } catch (err) { go.disabled = false; toast(err.message); }
      };
    }
    async function recount() {
      refresh.disabled = true; refresh.textContent = 'Counting ...';
      try {
        const started = await api(`${base}/train/recount`, 'POST', {});
        await watchJob('Counting the pictures', started);
        const fresh = await api(`${base}/train?polygon=${ed.polygon() ? 1 : 0}`);
        Object.assign(info, fresh); Object.assign(c, fresh.counts);
        bg.checked = !!background();
        if (ed.refreshTags) ed.refreshTags();
      } catch (err) { toast(err.message); }
      refresh.disabled = false; refresh.textContent = '⟳ Refresh';
      drawData();
    }

    // --- model
    const modelTitle = h('div', { class: 'xhead' }, h('b', {}));
    // A real list (a text box with a datalist only offers what matches what is already typed, so it looked empty).
    // A file picked with Browse is added to the list as "(custom)".
    const modelList = (models, value, onchange) => {
      const sel = h('select', { style: 'flex:1', onchange }, models.map((m) => h('option', { value: m }, m)));
      choose(sel, value);
      return sel;
    };
    function choose(sel, value) {
      if (![...sel.options].some((o) => o.value === value)) {
        const name = value.split(/[\\/]/).pop();
        sel.append(h('option', { value }, `${name}  (custom file)`));
      }
      sel.value = value;
    }
    const baseIn = modelList(info.stock.yolo, info.defaults.base);
    const detIn = modelList(info.stock.detector, info.defaults.detector, () => updateTaps());
    const taps = h('input', { type: 'text', value: '15, 18, 21', style: 'width:130px' }), tapsHint = h('span', { class: 'muted', style: 'font-size:12px' });
    const cont = h('input', { type: 'checkbox' }); cont.checked = info.has_model; cont.disabled = !info.has_model;
    const browse = h('button', { class: 'btn small', onclick: async () => { const p = await pickServer({ ext: '.pt' }); if (p) { choose(kind === 'yolo' ? baseIn : detIn, p); updateTaps(); } } }, 'Browse custom model ...');
    const modelNote = h('p', { class: 'muted', style: 'font-size:12px' });
    const yoloModel = h('div', { class: 'inline' }, baseIn), headModel = h('div', { class: 'inline' }, detIn);
    const tapsRow = h('div', { class: 'inline' }, h('span', { class: 'muted' }, 'Taps (neck layers)'), taps, tapsHint);
    const contRow = h('label', { class: 'check' }, cont, ' Continue from the model trained here before (keeps what it learned)');
    function updateTaps() {
      const known = info.taps[detIn.value.trim()];
      if (known) { taps.value = known.join(', '); tapsHint.textContent = ''; } else tapsHint.textContent = 'model family not recognised - check these';
    }
    const modelCard = h('div', { class: 'xcard' }, modelTitle, yoloModel, headModel, h('div', { style: 'margin:6px 0' }, browse), modelNote, tapsRow, contRow);

    // --- numbers
    const num = (value, min, max, step = 1, width = '90px') => h('input', { type: 'number', value, min, max, step, style: `width:${width}` });
    const sq = num(info.defaults.imgsz, 32, 2048, 32), hh = num(info.defaults.head_size[0], 32, 2048, 32), ww = num(info.defaults.head_size[1], 32, 2048, 32);
    const epochs = num(info.defaults.epochs, 1, 1000), batch = num(info.defaults.batch, 1, 128);
    const lr = h('input', { type: 'text', value: String(info.defaults.lr), style: 'width:90px' });
    const freeze = num(0, 0, 100), wd = h('input', { type: 'text', value: '0.0005', style: 'width:90px' });
    const cw = h('input', { type: 'checkbox' }); cw.checked = true;
    const flip = h('input', { type: 'checkbox' }); flip.checked = true;
    const row = (label, node, extra) => h('div', { class: 'inline', style: 'margin:5px 0' }, h('span', { class: 'muted', style: 'width:210px;display:inline-block' }, label), node, extra || null);
    const hoursIn = h('input', { type: 'text', placeholder: 'none', style: 'width:70px' });
    const yoloRows = h('div', {}, row('Image size (square)', sq, h('span', { class: 'muted', style: 'font-size:12px' }, 'multiple of 32')),
      row('Pause after (hours)', hoursIn, h('span', { class: 'muted', style: 'font-size:12px' }, 'e.g. 11.5 for a 12 h Kaggle session: it pauses after the last epoch that fits, and can be resumed')),
      row('Freeze first layers', freeze, h('span', { class: 'muted', style: 'font-size:12px' }, '0 = train every layer, 10 = keep the backbone')), row('Weight decay', wd));
    const headRows = h('div', {}, row('Image size (height × width)', h('span', {}, hh, ' × ', ww), h('span', { class: 'muted', style: 'font-size:12px' }, 'multiples of 32')),
      h('label', { class: 'check' }, cw, ' Class weights (rare classes count more)'),
      h('label', { class: 'check' }, flip, ' Flip images horizontally (turn off when logos or text matter)'));
    const gpu = h('p', { style: 'color:var(--amber);font-size:12px' });
    const numbers = h('div', { class: 'xcard' }, h('div', { class: 'xhead' }, h('b', {}, 'TRAINING')), yoloRows, headRows,
      row('Epochs', epochs), row('Batch size', batch), row('Learning rate', lr), gpu);
    function showGpu() {
      gpu.textContent = info.gpu === false ? 'No NVIDIA GPU is available to PyTorch on the server, so training runs on the CPU: expect minutes per epoch for the head, and much longer for a full model. Try fewer epochs first.' : '';
    }
    if (info.gpu === null) {
      const t = setInterval(async () => { try { const g = (await api(`${base}/train?polygon=${ed.polygon() ? 1 : 0}`)).gpu; if (g !== null) { info.gpu = g; showGpu(); clearInterval(t); } } catch (e) { clearInterval(t); } }, 1500);
    }
    showGpu();

    // --- augmentation (full training only)
    const augSlot = h('div', { class: 'muted' }, 'Loading ...');
    const augCard = h('div', { class: 'xcard' }, h('div', { class: 'xhead' }, h('b', {}, 'AUGMENTATION')),
      h('p', { class: 'muted', style: 'font-size:12px' }, 'Add augmented copies of the training pictures (the validation and test ones only if you tick them in the picker). The ones Ultralytics already does while it trains are greyed out in the picker.'),
      augSlot);
    let picker = null;
    augPicker(ed, { training: true }).then((p) => { picker = p; augSlot.replaceWith(p.node); }).catch((e) => { augSlot.textContent = e.message; });

    // --- a saved run of this workspace (paused, cut off or failed) is offered first, and chosen by default
    const rs = info.resume, saved = info.checkpoint;
    const resumeBox = h('input', { type: 'checkbox', onchange: () => { applyResume(); } });
    resumeBox.checked = !!rs && !rs.blocked;
    const resumeBatch = h('input', { type: 'number', value: (rs && rs.batch) || info.defaults.batch, min: 1, max: 128, style: 'width:90px' });
    const resumeHours = h('input', { type: 'text', placeholder: 'none', style: 'width:70px' });
    const resumeFields = h('div', {}, row('Batch size', resumeBatch, h('span', { class: 'muted', style: 'font-size:12px' }, 'lower it if the GPU has less memory now')),
      row('Pause after (hours)', resumeHours, h('span', { class: 'muted', style: 'font-size:12px' }, 'this session\'s time limit')));
    const resumeCard = !rs && !saved ? null : h('div', { class: 'xcard' }, h('div', { class: 'xhead' }, h('b', {}, rs ? 'RESUME' : 'SAVED RUN')),
      rs ? h('p', { style: 'margin:0 0 6px' }, rs.text) : h('p', { class: 'muted', style: 'margin:0 0 6px' }, `The last full training ended (${saved.status}); it cannot be continued, but its checkpoint can be downloaded.`),
      rs && rs.blocked ? h('p', { style: 'color:var(--danger-fg);margin:0 0 6px' }, rs.blocked) : null,
      rs && !rs.blocked ? h('label', { class: 'check' }, resumeBox, ' Go on with this run (same settings, same pictures)') : null,
      rs && !rs.blocked ? resumeFields : null,
      saved ? h('div', { class: 'inline', style: 'margin-top:6px' }, h('a', { class: 'btn small', href: `/api/${base}/train/checkpoint${taskQuery()}`, download: '', style: 'text-decoration:none' }, '⬇ Download checkpoint'),
        h('span', { class: 'muted', style: 'font-size:12px' }, `epoch ${saved.epoch} of ${saved.epochs}. To go on in a new session (another server), upload this .zip with Add Workspace, together with the dataset.`)) : null);
    const resumeOn = () => kind === 'yolo' && !!rs && !rs.blocked && resumeBox.checked;
    const startBtn = h('button', { class: 'btn primary', onclick: () => start(false) }, 'Start training');
    function applyResume() {
      const on = resumeOn();
      if (resumeCard) resumeCard.style.display = kind === 'yolo' ? '' : 'none';
      resumeFields.style.display = on ? '' : 'none';
      dataCard.style.display = modelCard.style.display = numbers.style.display = on ? 'none' : '';
      augCard.style.display = kind === 'yolo' && !on && !classify ? '' : 'none';   // Ultralytics augments a classifier itself
      startBtn.textContent = on ? 'Resume training' : 'Start training';
    }

    function applyKind() {
      const yolo = kind === 'yolo';
      modelTitle.firstChild.textContent = yolo ? 'BASE MODEL' : 'DETECTOR';
      yoloModel.style.display = yolo ? '' : 'none'; headModel.style.display = yolo ? 'none' : '';
      tapsRow.style.display = yolo ? 'none' : ''; contRow.style.display = yolo ? '' : 'none';
      yoloRows.style.display = yolo ? '' : 'none'; headRows.style.display = yolo ? 'none' : '';
      headVal.style.display = yolo ? 'none' : ''; yoloSplit.style.display = yolo ? '' : 'none';
      augCard.style.display = yolo ? '' : 'none';
      modelNote.textContent = yolo
        ? `A stock name is downloaded the first time. Training starts from these pretrained weights and changes all of them; pick a -seg model for polygons (this workspace is in ${info.task === 'seg' ? 'polygon' : 'box'} mode).`
        : 'A stock name is downloaded the first time. A model you choose must be the detector you will annotate with: the head reads its features.';
      drawData();
      applyResume();
    }
    updateTaps(); applyKind();

    async function start(confirm = false) {
      error.hidden = true;
      const req = resumeOn()
        ? { kind, resume: true, batch: resumeBatch.value, pause_after_hours: resumeHours.value, polygon: ed.polygon(), confirm }
        : kind === 'yolo'
        ? { kind, pause_after_hours: hoursIn.value, base: baseIn.value.trim(), imgsz: sq.value, epochs: epochs.value, batch: batch.value, lr: lr.value, freeze: freeze.value,
          weight_decay: wd.value, background: bg.checked && !!background(),
          'continue': cont.checked && info.has_model, augment: picker ? picker.get() : null, polygon: ed.polygon(), confirm }
        : { kind, detector: detIn.value.trim(), taps: taps.value, height: hh.value, width: ww.value, epochs: epochs.value, batch: batch.value,
          lr: lr.value, val_share: valShare.value, class_weights: cw.checked, hflip: flip.checked, polygon: ed.polygon(), confirm };
      try {
        const res = await api(`${base}/train`, 'POST', req);
        showProgress(res);
      } catch (err) {
        if (err.status === 409 && err.data && err.data.needs_confirm) {
          const p = err.data.needs_confirm;
          if (await confirmBox(p.title, p.message, 'Yes, continue')) start(true);
          return;
        }
        error.textContent = err.message; error.hidden = false; error.scrollIntoView({ block: 'nearest' });
      }
    }

    body.replaceChildren(h('p', { class: 'muted' }, kind === 'yolo' ? 'Trains a whole YOLO model on this workspace\'s labels with Ultralytics. Every layer learns your classes and boxes, and the result is a normal YOLO model.'
      : 'Trains a head on this workspace\'s labels: the box is what the detector finds and its class is what the head learns. The detector itself is never changed.'),
    ...(headChoice ? [typeBox] : []), ...(resumeCard ? [resumeCard] : []), dataCard, modelCard, numbers, augCard, error,
    h('div', { class: 'row' }, h('button', { class: 'btn', onclick: close }, 'Close'), startBtn));
  }

  // ================================================================== progress
  function showProgress(first) {
    let run = first;
    const title = h('h3', { class: 'runtitle', style: 'margin:0 0 4px' }), status = h('p', { class: 'muted', style: 'white-space:pre-line' });
    const bar = h('div', { class: 'bar' }, h('i', {})), stats = h('pre', { class: 'status' });
    const head = h('thead', {}), tbody = h('tbody', {});
    const table = h('table', { class: 'trainrows' }, head, tbody);
    const log = h('pre', { class: 'status log' });
    const finish = h('button', { class: 'btn primary', onclick: async () => { try { await api('train/finish-early', 'POST', {}); } catch (e) { toast(e.message); } } }, 'Finish early');
    const pause = h('button', { class: 'btn', title: 'Finish the epoch in progress, save a checkpoint and stop, so the run can go on later (also on another server)',
      onclick: async () => { try { await api('train/pause', 'POST', {}); } catch (e) { toast(e.message); } } }, 'Pause (continue later)');
    const save = { handle: null, rows: -1, busy: false };
    const saveNote = h('span', { class: 'muted', style: 'font-size:12px' });
    const keep = h('button', { class: 'btn small', onclick: keepCopy }, 'Keep a copy on this computer');
    const saveRow = h('div', { class: 'inline', style: 'margin:6px 0' },
      h('a', { class: 'btn small', href: `/api/${base}/train/checkpoint${taskQuery()}`, download: '', style: 'text-decoration:none' }, '⬇ Download checkpoint'), keep, saveNote);
    async function writeCopy() {
      if (!save.handle || save.busy) return;
      save.busy = true;
      try {
        const res = await fetch(`/api/${base}/train/checkpoint${taskQuery()}`, { credentials: 'same-origin', headers: { 'X-Jelibox': '1' } });
        if (!res.ok) throw new Error(((await res.json().catch(() => ({}))).error) || res.statusText);
        await res.body.pipeTo(await save.handle.createWritable());
        saveNote.textContent = `Saved ${new Date().toLocaleTimeString()} to ${save.handle.name}; it is rewritten after every epoch while this page stays open.`;
      } catch (err) { saveNote.textContent = 'Could not save the copy: ' + err.message; }
      save.busy = false;
    }
    async function keepCopy() {
      if (!window.showSaveFilePicker) { toast('This browser cannot keep a file up to date. Use Chrome or Edge, or press Download checkpoint now and then.'); return; }
      try { save.handle = await window.showSaveFilePicker({ suggestedName: `${run.workspace}-checkpoint.zip`, types: [{ description: 'Jelibox checkpoint', accept: { 'application/zip': ['.zip'] } }] }); }
      catch (err) { return; }                                // cancelled
      save.rows = -1; keep.textContent = 'Copy kept on this computer'; await writeCopy();
    }
    const stop = h('button', { class: 'btn danger', onclick: async () => {
      if (!(await confirmBox('Train model', `Stop the training now?\n\nThe best ${run.kind === 'yolo' ? 'model' : 'head'} so far is kept.`, 'Stop now', true))) return;
      try { await api('train/stop', 'POST', {}); } catch (e) { toast(e.message); }
    } }, 'Stop now');
    const closeBtn = h('button', { class: 'btn', onclick: async () => {
      if (run.state === 'ended') { try { await api('train/dismiss', 'POST', {}); } catch (e) { /* gone */ } close(); return; }
      close(); toast('The training goes on on the server. Press Train to see it again.');
    } }, 'Close');
    let columns = null, shown = 0;
    body.replaceChildren(
      h('p', { class: 'muted', style: 'font-size:12px' }, `Workspace ${run.workspace}  ·  started by ${run.user}`),
      title, status, bar, stats, h('div', { class: 'tablebox' }, table), log, run.kind === 'yolo' ? saveRow : null,
      h('div', { class: 'row' }, closeBtn, stop, finish, ...(run.kind === 'yolo' ? [pause] : [])));

    function render() {
      const cols = run.kind !== 'yolo' ? HEAD_COLUMNS : run.task === 'classify' ? CLS_COLUMNS : run.task === 'pose' ? POSE_COLUMNS : YOLO_COLUMNS;
      if (columns !== cols) { columns = cols; head.replaceChildren(h('tr', {}, cols.map(([, t]) => h('th', {}, t)))); tbody.replaceChildren(); shown = 0; }
      title.textContent = run.title;
      title.style.color = run.final ? (run.final.kind === 'ok' ? 'var(--green)' : run.final.kind === 'warn' ? 'var(--amber)' : 'var(--danger-fg)') : '';
      status.textContent = run.status;
      const b = run.bar || { done: 0, total: 0 };
      bar.classList.toggle('busy', b.phase === 'download' || (!b.total && run.state !== 'ended'));
      bar.firstChild.style.width = b.total ? Math.min(100, 100 * b.done / b.total) + '%' : '';
      if (run.rows_total) {
        const last = run.rows_all ? run.rows_all[run.rows_all.length - 1] : null;
        const secs = (run.rows_all || []).map((r) => r.seconds);
        const avg = secs.length ? secs.reduce((a, c) => a + c, 0) / secs.length : 0;
        const left = avg && run.state !== 'ended' ? ` (about ${fmtTime(avg * Math.max(0, run.total_epochs - run.rows_total))} left)` : '';
        if (last) {
          stats.textContent = run.kind === 'yolo' && run.task === 'classify'
            ? `Epoch ${last.epoch} / ${last.epochs}      loss ${last.cls_loss.toFixed(3)}\nTop-1 accuracy ${(last.map50 * 100).toFixed(1)}%   Top-5 ${(last.map5095 * 100).toFixed(1)}%      best epoch so far ${run.best_epoch}\n${fmtTime(run.seconds)} elapsed${left}`
            : run.kind === 'yolo' && run.task === 'pose'
            ? `Epoch ${last.epoch} / ${last.epochs}      box ${last.box_loss.toFixed(3)}  pose ${(last.pose_loss || 0).toFixed(3)}\nBox mAP50 ${last.map50.toFixed(3)}   Pose mAP50 ${(last.pose_map50 || 0).toFixed(3)}   Pose mAP50-95 ${(last.pose_map5095 || 0).toFixed(3)}   best epoch so far ${run.best_epoch}\n${fmtTime(run.seconds)} elapsed${left}`
            : run.kind === 'yolo'
            ? `Epoch ${last.epoch} / ${last.epochs}      box ${last.box_loss.toFixed(3)}  cls ${last.cls_loss.toFixed(3)}  dfl ${last.dfl_loss.toFixed(3)}\nPrecision ${last.precision.toFixed(3)}   Recall ${last.recall.toFixed(3)}   mAP50 ${last.map50.toFixed(3)}   mAP50-95 ${last.map5095.toFixed(3)}   best epoch so far ${run.best_epoch}\n${fmtTime(run.seconds)} elapsed${left}`
            : `Epoch ${last.epoch} / ${last.epochs}      training loss ${last.loss.toFixed(3)}\nValidation: accuracy ${(last.acc * 100).toFixed(1)}%      macro-F1 ${last.f1.toFixed(3)}      best epoch so far ${run.best_epoch}\n${fmtTime(run.seconds)} elapsed${left}`;
        }
      } else {
        stats.textContent = run.state === 'ended' ? '' : `${fmtTime(run.seconds)} elapsed`;
      }
      log.textContent = run.log.join('\n'); log.scrollTop = log.scrollHeight;
      const live = run.state === 'running';
      finish.disabled = !live || run.finishing || run.stopping; finish.textContent = run.finishing ? 'Finishing ...' : 'Finish early';
      pause.disabled = !live || run.pausing || run.finishing || run.stopping; pause.textContent = run.pausing ? 'Pausing ...' : 'Pause (continue later)';
      stop.disabled = !live || run.stopping; stop.textContent = run.stopping ? 'Stopping ...' : 'Stop now';
      closeBtn.textContent = run.state === 'ended' ? 'Done' : 'Close';
    }
    const allRows = [];
    run.rows_all = allRows;
    function addRows(rows) {
      for (const r of rows) {
        allRows.push(r);
        const best = r.best;
        tbody.append(h('tr', { class: best ? 'best' : '' }, columns.map(([k]) => h('td', {}, cell(k, r[k])))));
      }
      tbody.parentElement.parentElement.scrollTop = 1e9;
    }
    render(); addRows(run.rows); render();
    async function poll() {
      if (!document.body.contains(overlay)) return;
      try {
        const data = await api(`train?rows=${allRows.length}`);
        if (data.run) {
          run = data.run; run.rows_all = allRows;
          addRows(run.rows); render();
          if (save.handle && (allRows.length !== save.rows || run.state === 'ended')) { save.rows = allRows.length; await writeCopy(); }
          if (run.state === 'ended') return;
        } else { close(); return; }
      } catch (err) { /* a hiccup: try again */ }
      timer = setTimeout(poll, 1000);
    }
    if (run.state !== 'ended') timer = setTimeout(poll, 1000);
  }
}
