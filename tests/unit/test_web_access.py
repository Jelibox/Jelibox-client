"""Roles per workspace (COLLAB_PLAN.md step 1): every route is in the rights table and every role gets what it should."""
import os
import unittest

from tests.unit.test_web_app import H
from tests.unit.test_web_editor import INSTANCE, EditorBase

try:
    from starlette.routing import Mount, Route
    from starlette.testclient import TestClient
except ImportError:                                         # the whole module is skipped with test_web_editor's imports
    pass


class AccessBase(EditorBase):
    def person(self, name, roles=None, workspace="pets"):
        """A signed-in client of a new account with `roles` in `workspace` (none = no role at all)."""
        self.assertEqual(self.client.post("/api/users", json={"username": name, "password": "secret1"}, headers=H).status_code, 201)
        if roles:
            res = self.client.put(f"/api/users/{name}/roles", json={"workspace": workspace, "roles": roles}, headers=H)
            self.assertEqual(res.status_code, 200, res.text)
        client = TestClient(self.app, base_url="http://testserver")
        self.assertEqual(client.post("/api/login", json={"username": name, "password": "secret1"}, headers=H).status_code, 200)
        return client


class RuleTableTests(AccessBase):
    def test_every_route_of_the_server_is_in_the_rights_table(self):
        from utils.web.access import OPEN, RULES
        missing = []
        for route in self.app.routes:
            if isinstance(route, Mount):
                continue
            for method in sorted(route.methods - {"HEAD"}):
                if (route.path, method) not in RULES and (route.path, method) not in OPEN:
                    missing.append(f"{method} {route.path}")
        self.assertEqual(missing, [], "add these to access.RULES")


class RoleTests(AccessBase):
    def test_an_account_without_a_role_sees_no_workspace(self):
        nobody = self.person("nobody")
        self.assertEqual(nobody.get("/api/workspaces").json()["workspaces"], [])
        self.assertEqual(nobody.get("/api/me").json()["user"]["roles"], {})
        self.assertEqual(nobody.get(self.base).status_code, 404)
        self.assertEqual(nobody.get(f"{self.base}/annotations/a.png").status_code, 404)
        self.assertEqual(nobody.post("/api/uploads", json={}, headers=H).status_code, 403)

    def test_an_annotator_sees_only_assigned_pictures_and_cannot_manage(self):
        ann = self.person("ana", ["annotator"])
        rows = ann.get("/api/workspaces").json()["workspaces"]
        self.assertEqual([(r["name"], r["roles"]) for r in rows], [("pets", ["annotate", "view"])])
        self.assertEqual(ann.get(self.base).json()["images"], [], "nothing is assigned yet")
        self.assertEqual(ann.get(f"{self.base}/annotations/a.png").status_code, 404)
        self.assertEqual(ann.put(f"{self.base}/annotations/a.png", json={"bboxes": [], "polygons": []}, headers=H).status_code, 404)
        for method, path in (("post", f"{self.base}/classes"), ("delete", f"{self.base}/classes/cat"),
                             ("get", f"{self.base}/train"), ("get", f"{self.base}/export/dataset"),
                             ("post", f"{self.base}/autoannotate"), ("post", "/api/workspaces/pets/analysis")):
            res = getattr(ann, method)(path, **({"json": {}} if method == "post" else {}), headers=H)
            self.assertEqual(res.status_code, 403, f"{method} {path}")

    def test_a_reviewer_sees_every_picture_but_does_not_save_yet(self):
        rev = self.person("rita", ["reviewer"])
        self.assertEqual(rev.get(self.base).json()["images"], ["a.png", "b.png", "c.jpg"])
        self.assertEqual(rev.get(f"{self.base}/annotations/a.png").status_code, 200)
        self.assertEqual(rev.put(f"{self.base}/annotations/a.png", json={"bboxes": [], "polygons": []}, headers=H).status_code, 403)

    def test_a_manager_runs_the_workspace_but_not_the_server(self):
        man = self.person("mona", ["manager"])
        self.assertEqual(man.put(f"{self.base}/annotations/a.png", json={"bboxes": [[1, 1, 20, 20, "cat"]], "polygons": []},
                                 headers=H).status_code, 200)
        self.assertEqual(man.post(f"{self.base}/classes", json={"name": "bird"}, headers=H).status_code, 200)
        self.assertEqual(man.get(f"{self.base}/train").status_code, 200)
        self.assertEqual(man.delete("/api/workspaces/pets", headers=H).status_code, 403)
        self.assertEqual(man.get("/api/users", headers=H).status_code, 403)
        self.assertEqual(man.put("/api/users/mona/roles", json={"workspace": "pets", "roles": ["manager"]}, headers=H).status_code, 403)
        made = man.post("/api/import", json={"name": "brand-new", "folder": self.tmp}, headers=H)
        self.assertEqual(made.status_code, 400)
        self.assertIn("administrator", made.json()["error"])

    def test_roles_add_up_and_a_role_in_one_workspace_is_not_one_in_another(self):
        from utils import workspace_config
        os.makedirs(os.path.join(self.datasets, "zoo-1"))
        workspace_config.set_classes("zoo", ["lion"])
        both = self.person("budi", ["reviewer", "manager"])
        self.assertEqual([r["name"] for r in both.get("/api/workspaces").json()["workspaces"]], ["pets"])
        self.assertEqual(both.get("/api/ws/zoo-1").status_code, 404)
        self.assertEqual(both.get("/api/me").json()["user"]["roles"], {"pets": ["reviewer", "manager"]})


class SuperAdminTests(AccessBase):
    def test_roles_are_shown_changed_and_forgotten_with_the_account_or_the_workspace(self):
        self.person("ana", ["annotator"])
        got = self.client.get("/api/users/ana/roles").json()
        self.assertEqual((got["roles"], got["workspaces"]), ({"pets": ["annotator"]}, ["pets"]))
        self.assertEqual(self.client.put("/api/users/ana/roles", json={"workspace": "ghost", "roles": ["manager"]},
                                         headers=H).status_code, 400)
        self.client.put("/api/users/ana/roles", json={"workspace": "pets", "roles": []}, headers=H)
        self.assertEqual(self.client.get("/api/users/ana/roles").json()["roles"], {})
        self.client.put("/api/users/ana/roles", json={"workspace": "pets", "roles": ["manager", "bogus"]}, headers=H)
        self.assertEqual(self.app.state.access.of_user("ana"), {"pets": ["manager"]})
        self.client.delete("/api/users/ana", headers=H)
        self.assertEqual(self.app.state.access.of_user("ana"), {})
        self.app.state.access.set_roles("someone", "pets", ["annotator"])
        self.app.state.access.forget_workspace("pets")
        self.assertEqual(self.app.state.access.of_user("someone"), {})

    def test_someone_elses_job_and_training_are_not_shown(self):
        man = self.person("mona", ["manager"])
        job = self.client.post(f"{self.base}/train/recount", json={}, headers=H).json()
        self.assertEqual(man.get(f"/api/jobs/{job['id']}").status_code, 404)
        self.assertEqual(self.client.get(f"/api/jobs/{job['id']}").status_code, 200)


class AssignmentTests(AccessBase):
    def setUp(self):
        super().setUp()
        import time
        self.soon = time.time() + 3600
        self.ana = self.person("ana", ["annotator"])
        self.bob = self.person("bob", ["annotator"])
        self.man = self.person("mona", ["manager"])

    def assign(self, who="ana", count=2, client=None, **extra):
        return (client or self.man).post("/api/workspaces/pets/assignments", headers=H,
                                         json={"annotator": who, "count": count, "deadline": self.soon, "note": "boxes", **extra})

    def test_an_annotator_works_on_their_pictures_and_submits_the_saved_ones(self):
        res = self.assign()
        self.assertEqual(res.status_code, 200, res.text)
        row = res.json()["assignments"][0]
        self.assertEqual((row["annotator"], row["total"], row["counts"]["todo"], res.json()["free"]), ("ana", 2, 2, 1))
        opened = self.ana.get(self.base).json()
        self.assertEqual(opened["images"], ["a.png", "b.png"])
        self.assertEqual(opened["assigned"]["a.png"]["status"], "todo")
        self.assertEqual(self.ana.get(f"{self.base}/annotations/c.jpg").status_code, 404)
        box = {"bboxes": [[1, 1, 20, 20, "cat"]], "polygons": []}
        self.assertEqual(self.ana.put(f"{self.base}/annotations/a.png", json=box, headers=H).status_code, 200)
        mine = self.ana.get("/api/assignments/mine").json()["assignments"][0]
        self.assertEqual((mine["workspace"], mine["instance"], mine["saved"]), ("pets", INSTANCE, 1))
        sub = self.ana.post(f"{self.base}/submit", json={}, headers=H).json()
        self.assertEqual((sub["submitted"], sub["assigned"]["a.png"]["status"], sub["assigned"]["b.png"]["status"]),
                         (1, "submitted", "todo"))
        self.assertEqual(self.ana.put(f"{self.base}/annotations/a.png", json=box, headers=H).status_code, 403,
                         "a submitted picture waits for review")
        self.assertEqual(self.ana.put(f"{self.base}/annotations/b.png", json=box, headers=H).status_code, 200)
        self.assertEqual(self.bob.get(self.base).json()["images"], [])

    def test_only_annotators_get_assignments_and_the_deadline_must_be_ahead(self):
        self.assertEqual(self.assign("mona").status_code, 400)
        self.assertEqual(self.assign(deadline=1).status_code, 400)
        self.assertEqual(self.assign(client=self.ana).status_code, 403)
        self.assign(count=3)
        self.assertIn("labelled or assigned", self.assign("bob").json()["error"])

    def test_extend_move_and_cancel(self):
        aid = self.assign().json()["assignments"][0]["id"]
        self.assertEqual(self.man.put(f"/api/workspaces/pets/assignments/{aid}", json={"deadline": 10}, headers=H).status_code, 200)
        self.assertTrue(self.ana.get("/api/assignments/mine").json()["assignments"][0]["late"])
        self.ana.put(f"{self.base}/annotations/a.png", json={"bboxes": [], "polygons": []}, headers=H)
        self.ana.post(f"{self.base}/submit", json={}, headers=H)
        moved = self.man.put(f"/api/workspaces/pets/assignments/{aid}", json={"move_to": "bob"}, headers=H).json()
        self.assertEqual(moved["moved"], 1)
        self.assertEqual(self.bob.get(self.base).json()["images"], ["b.png"])
        self.assertEqual(self.ana.get(self.base).json()["images"], ["a.png"], "the submitted one stays with ana")
        rows = self.man.get("/api/workspaces/pets/assignments").json()["assignments"]
        for row in rows:
            self.assertEqual(self.man.delete(f"/api/workspaces/pets/assignments/{row['id']}", headers=H).status_code, 200)
        self.assertEqual(self.man.get("/api/workspaces/pets/assignments").json()["free"], 2, "a.png is labelled now")

    def test_an_assignment_belongs_to_one_task_and_deleted_pictures_leave_it(self):
        from utils import workspace_config
        self.assign()
        workspace_config.add_task("pets", "segmentation", ["cat", "dog"])
        seg = {**H, "X-Jelibox-Task": "segmentation"}
        self.assertEqual(self.ana.get(self.base, headers=seg).json()["images"], [])
        self.assertEqual(self.man.delete(f"{self.base}/images/a.png", headers=H).status_code, 200)
        self.assertEqual(self.ana.get(self.base).json()["images"], ["b.png"])


class ReviewTests(AssignmentTests):
    def submitted(self):
        self.assign()
        box = {"bboxes": [[1, 1, 20, 20, "cat"]], "polygons": []}
        for name in ("a.png", "b.png"):
            self.ana.put(f"{self.base}/annotations/{name}", json=box, headers=H)
        self.assertEqual(self.ana.post(f"{self.base}/submit", json={}, headers=H).json()["submitted"], 2)

    def test_the_queue_approve_and_reject_with_a_note(self):
        self.submitted()
        rev = self.person("rita", ["reviewer"])
        queue = rev.get(f"{self.base}/review").json()["queue"]
        self.assertEqual([(q["picture"], q["annotator"], q["saved_by"]) for q in queue], [("a.png", "ana", "ana"), ("b.png", "ana", "ana")])
        fix = {"bboxes": [[2, 2, 30, 30, "dog"]], "polygons": []}
        self.assertEqual(rev.put(f"{self.base}/annotations/a.png", json=fix, headers=H).status_code, 200, "a correction")
        self.assertEqual(rev.post(f"{self.base}/review/a.png", json={"decision": "approve"}, headers=H).status_code, 200)
        self.assertEqual(rev.put(f"{self.base}/annotations/a.png", json=fix, headers=H).status_code, 403, "approved: done")
        self.assertEqual(rev.post(f"{self.base}/review/b.png", json={"decision": "reject"}, headers=H).status_code, 400,
                         "a rejection needs a note")
        self.assertEqual(rev.post(f"{self.base}/review/b.png", json={"decision": "reject", "note": "box too loose"},
                                  headers=H).status_code, 200)
        self.assertEqual(rev.post(f"{self.base}/review/b.png", json={"decision": "approve"}, headers=H).status_code, 400)
        mine = self.ana.get(self.base).json()["assigned"]
        self.assertEqual((mine["a.png"]["status"], mine["b.png"]["status"], mine["b.png"]["note"]),
                         ("approved", "rejected", "box too loose"))
        self.assertEqual(self.ana.put(f"{self.base}/annotations/b.png", json=fix, headers=H).status_code, 200, "fix and resend")
        self.assertEqual(self.ana.post(f"{self.base}/submit", json={}, headers=H).json()["submitted"], 1)
        self.assertEqual(self.ana.post(f"{self.base}/review/b.png", json={"decision": "approve"}, headers=H).status_code, 403)
        self.assertEqual(rev.get(f"{self.base}/review").json()["queue"][0]["picture"], "b.png")

    def test_the_manager_sees_numbers_per_annotator(self):
        self.submitted()
        self.man.post(f"{self.base}/review/a.png", json={"decision": "approve"}, headers=H)
        self.man.post(f"{self.base}/review/b.png", json={"decision": "reject", "note": "x"}, headers=H)
        people = {p["user"]: p for p in self.man.get("/api/workspaces/pets/activity").json()["people"]}
        self.assertEqual({k: people["ana"][k] for k in ("saved", "submitted", "approved", "rejected", "rejected_share")},
                         {"saved": 2, "submitted": 2, "approved": 1, "rejected": 1, "rejected_share": 0.5})
        self.assertEqual(self.ana.get("/api/workspaces/pets/activity").status_code, 403)
        from utils.web import activity
        lines = [{"t": t, "user": "z", "picture": f"p{i}", "action": "save"} for i, t in enumerate((0, 60, 120, 5000, 5060))]
        z = activity.team_stats(lines)[0]
        self.assertEqual((z["saved"], round(z["hours"] * 3600)), (5, 180), "the long pause is not work")


if __name__ == "__main__":
    unittest.main()
