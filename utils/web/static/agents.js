// The review of what Claude wrote (every change sits in a run that can be accepted or taken back).

import { h, api, toast, dialog, confirmBox } from './ui.js';

const enc = encodeURIComponent;
const when = (t) => new Date(t * 1000).toLocaleString();
const label = { pending: 'to review', accepted: 'accepted', reverted: 'reverted', changed: 'edited by you since' };

// ------------------------------------------------------------------ the review dialog (in the editor)
export async function agentDialog(ed) {
  const box = h('div', { class: 'agent-runs' });
  const overlay = dialog('What Claude wrote', box);
  const close = () => overlay.remove();

  async function decide(run, action, names) {
    const out = await api(`ws/${enc(ed.instance)}/agent/runs/${run.id}/${action}`, 'POST', names ? { names } : {});
    toast(action === 'accept' ? `Accepted ${out.accepted} picture(s)` + (out.deleted ? `; ${out.deleted} deleted.` : '.')
      : `Put back ${out.reverted} picture(s)` + (out.skipped_changed ? `; ${out.skipped_changed} left alone because you edited them.` : '.'));
    await ed.agentChanged(out.deleted);
  }

  async function draw() {
    const { runs } = await api(`ws/${enc(ed.instance)}/agent/runs`);
    const rows = runs.map((run) => {
      const c = run.counts, waiting = c.pending, drops = run.deleting || 0;
      const parts = Object.keys(label).filter((k) => c[k]).map((k) => `${c[k]} ${label[k]}`);
      return h('div', { class: 'agent-run' },
        h('div', { class: 'agent-run-head' }, h('b', {}, run.agent.replace(/^agent:/, '')), ' · ', when(run.created),
          run.finished ? '' : h('span', { class: 'badge' }, 'still running')),
        h('div', { class: 'agent-run-note' }, run.note || '(no note)'),
        run.summary ? h('div', { class: 'agent-run-summary' }, run.summary) : null,
        h('div', { class: 'muted' }, parts.join(' · ') || 'no pictures'),
        drops ? h('div', { class: 'agent-run-note' }, `${drops} picture(s) proposed for deletion`) : null,
        h('div', { class: 'row' },
          h('button', { class: 'btn small primary', disabled: !waiting, onclick: () => { close(); ed.reviewNext(); } }, 'Review one by one'),
          h('button', { class: 'btn small', disabled: !waiting, onclick: async () => {
            if (!(await confirmBox('Accept', `Accept all ${waiting} picture(s) of this run?\n\nThey count as checked by you from now on.` + (drops ? `\n\n${drops} of them are proposed for DELETION: accepting deletes those pictures and their annotations for good.` : ''), 'Accept all'))) return;
            try { await decide(run, 'accept'); draw(); } catch (e) { toast(e.message); }
          } }, `Accept all (${waiting})`),
          h('button', { class: 'btn small danger', disabled: !waiting, onclick: async () => {
            if (!(await confirmBox('Revert', `Put the ${waiting} picture(s) of this run back to how they were before it?\n\nPictures you edited since are left alone.`, 'Revert all', true))) return;
            try { await decide(run, 'revert'); draw(); } catch (e) { toast(e.message); }
          } }, `Revert all (${waiting})`)));
    });
    box.replaceChildren(
      runs.length ? h('div', {}, ...rows)
        : h('p', { class: 'muted' }, 'Claude has not written to this workspace yet. Ask it with the Claude button; everything it writes shows up here to be checked.'),
      h('div', { class: 'row' }, h('button', { class: 'btn', onclick: close }, 'Close')));
  }
  draw().catch((e) => { box.textContent = e.message; });
}
