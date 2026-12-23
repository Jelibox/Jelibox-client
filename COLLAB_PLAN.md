# Collaboration plan (roles per workspace, assignments, review)

Decisions made by the maintainer (2026-12-23). Steps 1 to 4 are done; not released yet (4.0.0).

Choices made while building step 1: the Label Assistant mode (app-wide per task) is changed by the super admin only; a
new workspace is made by the super admin only (a manager adds pictures to theirs); ZeroFill (it changes the picture
file) and Analyze are a manager's; a workspace without access answers 404, as if it did not exist; Stream sessions are
open to any manager (their ids are random). Step 2: an assignment is per task; Submit sends only pictures that have a
saved label (leaving a picture still saves it as background, as before), and saves the open one only when it was edited.
Step 3: a rejection needs a note; the save route needs only "view" and the picture decides (own assigned, or submitted
for a reviewer); "To review (N)" in the editor lists only the submitted pictures, Y approves; the team numbers count work
time between saves with pauses over 10 minutes left out (activity.IDLE_GAP).

## Decisions

- **Roles are attributes, like Discord roles, given PER WORKSPACE** (for every task of that workspace). An account can
  hold several roles in one workspace (reviewer + manager, say); its rights are the union.
- **Only the super admin gives roles**, and only the super admin makes accounts. Super admin = today's `admin` flag;
  it can do everything everywhere and needs no role.
- **An account without a role in a workspace does not see that workspace.** With no role anywhere it can sign in and
  sees "You have no access yet. Ask an administrator."
- **Three roles:** annotator, reviewer, manager (table below).
- **An annotator sees only the pictures assigned to them.**
- **Existing accounts get no role on update** (non-admin users lose access until the super admin gives them roles).
  That changes what existing users can do, so the release is **4.0.0**.
- The word "task" stays Detection / Segmentation / Pose / Classification; what a manager hands out is an **assignment**.

## Rights

| | annotator | reviewer | manager | super admin |
|---|---|---|---|---|
| See the workspace | yes | yes | yes | yes |
| Pictures shown in the editor | own assigned | all (read) | all | all |
| Annotate | own assigned, while to do / rejected | while reviewing (corrections) | any picture | any |
| Infer (G) on the open picture | yes | yes | yes | yes |
| Submit own pictures for review | yes | - | - | - |
| Approve / reject submitted pictures | - | yes | yes | yes |
| Create / change / cancel assignments, deadlines | - | - | yes | yes |
| Classes, skeleton, split tags, import pictures, delete pictures | - | - | yes | yes |
| Auto-annotate all, Train, Export, Analyze, Stream, Claude | - | - | yes | yes |
| Delete the workspace, accounts, roles | - | - | - | yes |

Every rule is checked on the SERVER for every call (the page only hides buttons). Claude's agent tokens are made only
for managers and only for their workspaces.

## Assignments

- A manager creates one: workspace + task, annotator (accounts with the annotator role there), number of pictures,
  deadline (date and time), optional note. Pictures are taken in order from those of that task that have no label
  and are in no open assignment (later: pick by split / class / a list).
- Every picture of an assignment has a status: **to do -> submitted -> approved**, or **rejected** (with the
  reviewer's note) and back to the annotator. A submitted picture is read-only for the annotator.
- The annotator's page after sign in: **My assignments** (workspace, task, done / total, time left, rejected ones
  first). The editor opens with only those pictures; **Submit for review** sends the saved ones.
- **Deadline:** passing it only marks the assignment late (red) for both sides; nothing is locked. The manager can
  extend it, move the pictures not done yet to another annotator, or cancel the assignment (its pictures become free).
- The reviewer's queue: the submitted pictures of a workspace + task, oldest first; Approve (key) / Reject with a note.

## Records

- Every save, submit, approve and reject is appended to a log: time, account, picture, action, objects. The reviewer
  sees who made a picture; the manager sees per annotator: pictures done, per hour, share rejected.

## Storage

```
configs/_access.json                    {"grants": [{"user", "workspace", "roles": [...]}]}  (removed with the workspace / the account)
annotations/assignments/<ws>.json       assignments of a workspace: task, annotator, deadline, note, {picture: status, note}
annotations/log/<ws>/<task>.jsonl       one line per save / submit / approve / reject
```

## Steps (one release, 4.0.0: roles alone would leave annotators with nothing to open)

1. (built, not released) `utils/web/access.py` (grants, `can(user, workspace, right, picture)`), checks in every route, the "no access" page,
   the workspace list filtered, the super admin's Roles window (workspaces x roles per account).
2. (built, not released) Assignments: storage, manager window (create, extend, move, cancel), My assignments, the editor limited to them,
   Submit.
3. (built, not released) Review queue, approve / reject with notes, the log and the per-annotator numbers.
4. (done, not released) Docs (README, CHANGELOG, CLAUDE.md), tests for every row of the rights table, a real-browser run with three accounts.
