// Claude Code in the page: a chat that annotates through Jelibox's own tools (everything it writes to the annotations sits
// in a run you review under Claude > Claude's runs). It runs the Claude Code that is installed and signed in on the SERVER; no API key.
// Slash commands (/compact, /clear, /model, /artifacts, /help), the context size, saved chats and the pages Claude makes live here.

import { h, api, toast, dialog } from './ui.js';

const enc = encodeURIComponent;

const SETUP = 'On the computer where Jelibox runs, install Claude Code (https://claude.com/claude-code) and run `claude` there once to sign in with your Claude account. Nothing else is needed, and you never need a terminal on the computer you browse from.';

const COMMANDS = [
  ['/compact', 'Summarize the conversation to free context (you can add what to keep, e.g. /compact keep the class names)'],
  ['/clear', 'Start a new chat'],
  ['/model', 'Model of this chat: /model sonnet, opus, haiku or default'],
  ['/artifacts', 'The pages Claude made for you'],
  ['/usage', 'How much of the Claude plan\'s limit is used (as of Claude\'s last answer)'],
  ['/help', 'List these commands'],
];

// ------------------------------------------------------------------ status, model and code (administrator)
export async function claudeSettings(done) {
  const box = h('div', {});
  const overlay = dialog('Claude Code', box, true);
  const close = () => { overlay.remove(); if (done) done(); };

  async function draw(recheck) {
    const s = await api('claude' + (recheck ? '?recheck=1' : ''));
    const model = h('select', {}, Object.entries(s.models).map(([id, name]) => h('option', { value: id, selected: id === s.model }, name)));
    const code = h('input', { type: 'checkbox', checked: s.code });
    const auto = h('input', { type: 'number', min: 0, max: 48, step: 0.5, value: s.auto_hours, style: 'width:90px' });
    const ready = s.installed && s.logged_in;
    box.replaceChildren(
      h('p', {}, ready ? `Claude Code is ready on this server${s.account ? ' (' + s.account + ')' : ''}.`
        : !s.installed ? 'Claude Code is not installed on this server.' : 'Claude Code is installed but not signed in on this server.'),
      ...(ready ? [] : [h('p', { class: 'muted' }, SETUP)]),
      h('p', { class: 'muted' }, 'The chat uses the Claude account that is signed in to Claude Code on the server, so it counts against that subscription. Everyone who is signed in to this Jelibox can use it. What you type and the pictures Claude looks at are sent to Anthropic by Claude Code.'),
      h('p', {}, planLine(s.plan)),
      h('label', {}, 'Model'), model,
      h('label', {}, 'Keep working on its own (hours)'), auto,
      h('p', { class: 'muted' }, 'One message is cut into rounds of 60 steps. After each round Claude goes on by itself until the work is done, you press Stop, or this many hours have passed since your message, so a long job can run while you are away. 0 = stop after every 60 steps and wait for "continue". Every round counts against the subscription.'),
      h('label', { class: 'check' }, code, ' Let Claude write and run code (Bash, files) in the folder temp/claude-work, and make pages to show you'),
      h('p', { class: 'muted' }, 'With this on, anyone signed in to Jelibox can have commands run on this server as the user that runs Jelibox: the folder is where Claude works, not a wall. Annotations still change only through reviewable runs because Claude is told so. Switch it off and Claude has only Jelibox\'s annotation tools.'),
      h('div', { class: 'row' },
        h('button', { class: 'btn primary', onclick: async () => {
          try { await api('claude', 'PUT', { model: model.value, code: code.checked, auto_hours: Number(auto.value) }); toast('Saved.'); close(); } catch (e) { toast(e.message); }
        } }, 'Save'),
        h('button', { class: 'btn', onclick: () => draw(true).catch((e) => toast(e.message)) }, 'Check again'),
        h('button', { class: 'btn', onclick: close }, 'Close')));
  }
  draw().catch((e) => { box.textContent = e.message; });
}

// ------------------------------------------------------------------ pages Claude made (sandboxed)
function openArtifact(name) {
  const url = '/api/claude/artifacts/' + enc(name);
  const frame = h('iframe', { class: 'chat-artifact', sandbox: 'allow-scripts', src: url, title: name });
  const overlay = dialog(name, h('div', {}, frame, h('div', { class: 'row' },
    h('a', { class: 'btn', href: url, target: '_blank', rel: 'noopener' }, 'Open in a new tab'),
    h('button', { class: 'btn', onclick: () => overlay.remove() }, 'Close'))));
  overlay.firstChild.classList.add('xwide');
}

async function artifactList() {
  const { artifacts } = await api('claude/artifacts');
  const box = h('div', {}, artifacts.length ? artifacts.map((a) => h('div', { class: 'chat-art-row' },
    h('button', { class: 'btn small', onclick: () => openArtifact(a.name) }, 'Open'), ' ', a.name, ' ',
    h('span', { class: 'muted' }, new Date(a.time * 1000).toLocaleString())))
    : h('p', { class: 'muted' }, 'Claude has not made a page yet. Ask for one: "show me a chart of the objects per class".'));
  const overlay = dialog('Pages Claude made', box);
  box.append(h('div', { class: 'row' }, h('button', { class: 'btn', onclick: () => overlay.remove() }, 'Close')));
}

// the plan's limit as Claude Code last reported it (only while it works, so never live)
export function planLine(p) {
  if (!p) return 'No plan usage seen yet: it shows after Claude\'s next answer.';
  const used = p.used != null ? `${Math.round(p.used * 100)}% of the limit used` : p.status === 'allowed' ? 'within the limit' : 'near the limit';
  const at = (s) => new Date(s * 1000).toLocaleString([], { weekday: 'short', hour: '2-digit', minute: '2-digit' });
  return `Claude plan: ${p.status === 'rejected' ? 'limit reached' : used}` + (p.resets_at ? `, resets ${at(p.resets_at)}` : '') + ` (as of ${at(p.seen)})`;
}
function planShort(p) {
  if (!p || (p.used == null && p.status === 'allowed')) return '';
  return 'plan ' + (p.status === 'rejected' ? 'limit reached' : p.used != null ? Math.round(p.used * 100) + '%' : 'near limit');
}

const k = (n) => n >= 10000 ? Math.round(n / 1000) + 'k' : n.toLocaleString();

// ------------------------------------------------------------------ the chat (in the editor)
export async function openChat(ed) {
  const me = (await api('me')).user;
  const status = await api('claude');
  if (!status.installed || !status.logged_in) {
    const msg = status.installed ? 'Claude Code is installed on the server but not signed in.' : 'Claude Code is not installed on the server.';
    dialog('Claude Code', h('div', {}, h('p', {}, msg), h('p', { class: 'muted' }, SETUP),
      h('div', { class: 'row' }, h('button', { class: 'btn', onclick: (e) => e.target.closest('.overlay').remove() }, 'Close'))));
    return;
  }

  const base = `ws/${enc(ed.instance)}/chat`;
  const log = h('div', { class: 'chat-log' });
  const input = h('textarea', { rows: 2, placeholder: 'Ask Claude, e.g. "Annotate every motorcycle in this dataset. Try 20 pictures first."   Type / for commands.' });
  const send = h('button', { class: 'btn primary', onclick: () => go() }, 'Send');
  const stop = h('button', { class: 'btn danger', hidden: true, onclick: () => api(base + '/stop', 'POST').catch((e) => toast(e.message)) }, 'Stop');
  const usage = h('span', { class: 'muted' });
  const slash = h('div', { class: 'chat-slash', hidden: true });
  const overlay = dialog('Claude Code', h('div', { class: 'chat' }, log,
    h('div', { class: 'chat-input' }, slash, input, h('div', { class: 'row' }, send, stop, usage, h('div', { class: 'spacer' }),
      h('button', { class: 'btn small', title: 'Summarize the conversation to free context', onclick: () => run('/compact') }, 'Compact'),
      h('button', { class: 'btn small', onclick: () => artifactList().catch((e) => toast(e.message)) }, 'Pages'),
      h('button', { class: 'btn small', onclick: () => run('/clear') }, 'New chat'),
      me.admin ? h('button', { class: 'btn small', onclick: () => claudeSettings() }, 'Settings') : null,
      h('button', { class: 'btn small', onclick: () => close() }, 'Close'))),
    h('p', { class: 'muted chat-note' }, 'Annotations change only through a run: check it under Claude > Claude\'s runs, accept it or put it back. Text and pictures go to Anthropic through Claude Code. Chats are kept; Claude Code compacts long ones by itself.')), true);
  overlay.firstChild.classList.add('wide');
  let next = 0, timer = null, closed = false, lastTool = 0, running = false, plan = null;

  function close() { closed = true; clearTimeout(timer); overlay.remove(); ed.agentChanged(); }
  const note = (text) => { log.append(h('div', { class: 'chat-msg note' }, text)); log.scrollTop = log.scrollHeight; };

  function line(e) {
    if (e.kind === 'user') return h('div', { class: 'chat-msg user' }, e.text);
    if (e.kind === 'claude') return h('div', { class: 'chat-msg claude' }, e.text);
    if (e.kind === 'tool') {
      const args = Object.entries(e.args || {}).filter(([key]) => key !== 'dataset').map(([key, v]) => `${key}: ${typeof v === 'string' ? v : JSON.stringify(v)}`).join(', ');
      return h('div', { class: 'chat-tool' }, '› ' + e.name + (args ? ` (${args.length > 140 ? args.slice(0, 140) + '…' : args})` : ''));
    }
    if (e.kind === 'tool_error') return h('div', { class: 'chat-tool err' }, `› failed: ${e.text}`);
    if (e.kind === 'artifact') return h('div', { class: 'chat-tool' }, h('button', { class: 'btn small primary', onclick: () => openArtifact(e.name) }, 'Open page'), ' ' + e.name);
    if (e.kind === 'reset') return h('div', { class: 'chat-tool' }, '— new chat —');
    return h('div', { class: 'chat-msg ' + (e.kind === 'error' ? 'error' : 'note') }, e.text);
  }

  function show(view) {
    const stick = log.scrollTop + log.clientHeight >= log.scrollHeight - 40;
    for (const e of view.events) { log.append(line(e)); if (e.kind === 'tool') lastTool = Date.now(); }
    next = view.next;
    if (stick) log.scrollTop = log.scrollHeight;
    running = view.running;
    stop.hidden = !view.running; send.disabled = view.running;
    const u = view.usage, model = view.model ? ` · ${view.model}` : '';
    usage.textContent = [view.context ? `context ${k(view.context)} tokens${model}` : (u.input || u.output) ? `${k(u.input + u.cache_read)} in / ${k(u.output)} out${model}` : '', planShort(view.plan)].filter(Boolean).join(' · ');
    usage.title = planLine(view.plan);
    plan = view.plan;
    return view.running;
  }

  async function poll() {
    if (closed) return;
    try {
      const busy = show(await api(`${base}?since=${next}`));
      if (lastTool && Date.now() - lastTool < 4000) ed.agentChanged();
      if (busy) { timer = setTimeout(poll, 1200); } else { ed.agentChanged(); }
    } catch (e) { timer = setTimeout(poll, 3000); }
  }

  // ---- slash commands
  async function run(text) {
    const [cmd, ...rest] = text.trim().split(/\s+/), arg = rest.join(' ');
    try {
      if (cmd === '/help') { note(COMMANDS.map(([c, d]) => `${c}  ${d}`).join('\n')); return; }
      if (cmd === '/artifacts') { await artifactList(); return; }
      if (cmd === '/usage') { note(planLine(plan)); return; }
      if (cmd === '/clear') { await api(base + '/reset', 'POST'); log.replaceChildren(); next = 0; poll(); return; }
      if (cmd === '/model') { await api(base + '/model', 'POST', { model: arg }); poll(); return; }
      if (cmd === '/compact') { await api(base + '/send', 'POST', { text: arg ? `/compact ${arg}` : '/compact' }); clearTimeout(timer); poll(); return; }
      toast('Unknown command ' + cmd + '. Type /help.');
    } catch (e) { toast(e.message); }
  }

  function menu() {
    const t = input.value;
    const hits = t.startsWith('/') && !/\s/.test(t) ? COMMANDS.filter(([c]) => c.startsWith(t.toLowerCase())) : [];
    slash.hidden = !hits.length;
    slash.replaceChildren(...hits.map(([c, d]) => h('div', { class: 'chat-slash-row', onmousedown: (ev) => { ev.preventDefault(); input.value = c + ' '; slash.hidden = true; input.focus(); } },
      h('b', {}, c), ' ', h('span', { class: 'muted' }, d))));
    return hits;
  }

  async function go() {
    const text = input.value.trim();
    if (!text || running) return;
    if (text.startsWith('/')) { input.value = ''; slash.hidden = true; await run(text); return; }
    try {
      send.disabled = true;
      await api(base + '/send', 'POST', { text });
      input.value = '';
      clearTimeout(timer); poll();
    } catch (e) { toast(e.message); send.disabled = false; if (e.data && e.data.not_ready) close(); }
  }
  input.addEventListener('input', menu);
  input.addEventListener('keydown', (e) => {
    if (e.key === 'Tab' && !slash.hidden) { e.preventDefault(); const hits = menu(); if (hits.length) { input.value = hits[0][0] + ' '; slash.hidden = true; } return; }
    if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); go(); }                     // Enter sends, Shift+Enter is a new line
  });
  poll();
  input.focus();
}
