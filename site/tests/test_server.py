"""HTTP side of the app with a fake engine: routes, uploads, errors, job files, pages, and the guards added after the
audit of journal 447 (host and origin, sizes, field codes, cancelling, deleting uploads, queue).  No models needed."""
import json
import os
import threading
import time

import pytest
from fastapi.testclient import TestClient

from server import app as app_mod
from server.inference import AppError, Engine

PNG = (b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00"
       b"\x0cIDATx\x9cc\xf8\xcf\xc0\x00\x00\x03\x01\x01\x00\xc9\xfe\x92\xef\x00\x00\x00\x00IEND\xaeB`\x82")


class FakeEngine:
    new_job = Engine.new_job

    def __init__(self, jobs_dir, fail=None, gate=None, hold=None):
        self.jobs_dir = jobs_dir
        self.calls = []
        self.fail = fail          # exception raised by the run methods
        self.gate = gate          # threading.Event the series waits for (to test queue and cancel)
        self.hold = hold          # threading.Event waited for before the first step (a job still queued for the model)

    def health(self):
        return {"app": "treeheight-site", "ready": True, "device": "cpu", "gpu": None}

    def _finish(self, job, job_dir, mode):
        (job_dir / "crowns.csv").write_text("id,height_m\n1,12.5\n", encoding="utf-8")
        (job_dir / "preview.jpg").write_bytes(b"\xff\xd8\xff\xd9")
        result = {"job": job, "mode": mode, "crowns": [{"id": 1, "height_m": 12.5}], "files": ["crowns.csv"]}
        (job_dir / "result.json").write_text(json.dumps(result), encoding="utf-8")
        return result

    def run_ortho(self, path, job, job_dir, gsd_m=None, min_score=0.5):
        self.calls.append(("ortho", path, gsd_m, min_score, path.read_bytes()))
        if self.fail:
            raise self.fail
        if gsd_m is None:
            raise AppError("pixel_size_missing", "The pixel size is unknown.")
        return self._finish(job, job_dir, "ortho")

    def run_series(self, paths, names, job, job_dir, altitude_m=None, focal_px=None, camera=None, min_score=0.5,
                   model=None, progress=None):
        self.calls.append(("series", [p.name for p in paths], names, altitude_m, camera and camera.name, model))
        if self.hold is not None:
            self.hold.wait(5)
        progress(stage="detect", done=0, total=3, photo=1, photos=len(paths))
        if self.gate is not None:
            while not self.gate.wait(0.01):
                progress(stage="detect", done=0, total=3, photo=1, photos=len(paths))
        if self.fail:
            raise self.fail
        if altitude_m is None:
            raise AppError("altitude_missing", "Enter the flight height.")
        (job_dir / "preview_0.jpg").write_bytes(b"\xff\xd8\xff\xd9")
        (job_dir / "trees.csv").write_text("tree,height_m\n1,15.0\n", encoding="utf-8")
        result = {"job": job, "mode": "series", "trees": [{"tree": 1, "height_m": 15.0}], "files": ["trees.csv"]}
        (job_dir / "result.json").write_text(json.dumps(result), encoding="utf-8")
        return result


def make(tmp_path, **kw):
    eng = FakeEngine(tmp_path / "jobs", **kw)
    eng.jobs_dir.mkdir()
    return eng, TestClient(app_mod.create_app(eng), raise_server_exceptions=False)


@pytest.fixture
def env(tmp_path):
    return make(tmp_path)


def jobs(eng):
    return sorted(p.name for p in eng.jobs_dir.iterdir())


def photos(names):
    return [("photos", (n, PNG, "image/jpeg")) for n in names]


def wait_done(c, job):
    for _ in range(500):
        st = c.get(f"/api/jobs/{job}/status").json()
        if st["state"] in ("done", "error"):
            return st
        time.sleep(0.01)
    raise AssertionError("the job did not finish")


# ------------------------------------------------------------------ basics
def test_health(env):
    eng, c = env
    r = c.get("/api/health")
    assert r.status_code == 200 and r.json()["ready"] is True


def test_ortho_ok_files_downloadable_and_upload_removed(env):
    eng, c = env
    r = c.post("/api/ortho", files={"file": ("plot.png", PNG, "image/png")}, data={"gsd_m": "0.05", "min_score": "0.4"})
    assert r.status_code == 200, r.text
    res = r.json()
    assert app_mod.JOB_RE.fullmatch(res["job"]) and len(res["job"].rsplit("-", 1)[1]) == 12 and jobs(eng) == [res["job"]]
    kind, path, gsd, score, content = eng.calls[0]
    assert (kind, path.name, gsd, score, content) == ("ortho", "upload.png", 0.05, 0.4, PNG)
    assert not path.exists()  # the uploaded original is deleted once the job is done
    csv = c.get(f"/api/jobs/{res['job']}/crowns.csv")
    assert csv.status_code == 200 and csv.text.startswith("id,height_m")
    assert f'{res["job"]}-crowns.csv' in csv.headers["content-disposition"]
    assert c.get(f"/api/jobs/{res['job']}/result.json").json()["mode"] == "ortho"
    assert c.get(f"/api/jobs/{res['job']}/preview.jpg").status_code == 200


def test_app_error_is_json_and_job_is_removed(env):
    eng, c = env
    r = c.post("/api/ortho", files={"file": ("plot.jpg", PNG, "image/jpeg")})
    assert r.status_code == 422 and r.json()["error"] == "pixel_size_missing"
    assert jobs(eng) == []


def test_unexpected_error_is_json_without_internals_and_job_is_removed(tmp_path):
    eng, c = make(tmp_path, fail=RuntimeError(r"boom in C:\secret\path"))
    r = c.post("/api/ortho", files={"file": ("plot.png", PNG, "image/png")}, data={"gsd_m": "0.1"})
    assert r.status_code == 500 and r.json()["error"] == "generic" and "secret" not in r.text
    assert jobs(eng) == []


def test_empty_and_oversized_uploads(env, monkeypatch):
    eng, c = env
    r = c.post("/api/ortho", files={"file": ("plot.png", b"", "image/png")}, data={"gsd_m": "0.1"})
    assert r.status_code == 422 and r.json()["error"] == "empty_file"
    monkeypatch.setattr(app_mod, "MAX_UPLOAD_BYTES", 10)
    monkeypatch.setattr(app_mod._save_upload, "__defaults__", (10,))
    r = c.post("/api/ortho", files={"file": ("plot.png", PNG, "image/png")}, data={"gsd_m": "0.1"})
    assert r.status_code == 413 and r.json()["error"] == "file_too_large"
    assert jobs(eng) == [] and eng.calls == []


def test_body_size_is_refused_before_reading(env, monkeypatch):
    eng, c = env
    monkeypatch.setitem(app_mod.MAX_BODY_BYTES, "/api/ortho", 100)
    r = c.post("/api/ortho", files={"file": ("plot.png", PNG * 5, "image/png")}, data={"gsd_m": "0.1"})
    assert r.status_code == 413 and r.json()["error"] == "file_too_large" and eng.calls == [] and jobs(eng) == []


@pytest.mark.parametrize("field,value,expected", [
    ("gsd_m", "5 cm", "gsd_invalid"), ("gsd_m", "abc", "gsd_invalid"), ("gsd_m", "0.9", "pixel_size_out_of_range"),
    ("min_score", "5", "score_invalid"), ("min_score", "nan", "score_invalid")])
def test_bad_numbers_get_their_own_codes(env, field, value, expected):
    eng, c = env
    data = {"gsd_m": "0.1", field: value}
    r = c.post("/api/ortho", files={"file": ("plot.png", PNG, "image/png")}, data=data)
    assert r.status_code == 422 and r.json()["error"] == expected and eng.calls == []


@pytest.mark.parametrize("name,saved", [("../../evil.tif", "upload.tif"), ("C:\\x\\y.JPG", "upload.jpg"),
                                         ("noext", "upload"), ("x.p$p", "upload"), ("a.verylongext", "upload")])
def test_upload_names_never_leave_the_job_folder(env, name, saved):
    eng, c = env
    r = c.post("/api/ortho", files={"file": (name, PNG, "image/png")}, data={"gsd_m": "0.1"})
    assert r.status_code == 200, r.text
    path = eng.calls[0][1]
    assert path.parent == eng.jobs_dir / r.json()["job"] and path.name == saved


def test_pair_endpoint_is_gone(env):
    _, c = env
    files = {"frame_a": ("a.jpg", PNG, "image/jpeg"), "frame_b": ("b.jpg", PNG, "image/jpeg")}
    assert c.post("/api/pair", files=files, data={"altitude_m": "50"}).status_code in (404, 405)


@pytest.mark.parametrize("url", ["/api/jobs/bad/result.json", "/api/jobs/20260928-120000-abcdef/upload.png",
                                 "/api/jobs/20260928-120000-abcdef/result.json", "/api/jobs/..%2F..%2Fserver/app.py",
                                 "/api/jobs/20260928-120000-ABCDEF/result.json", "/api/jobs/20260928-120000-abcdef/preview_x.jpg",
                                 "/api/jobs/20260928-120000-abcdef/preview_123.jpg", "/api/jobs/20260928-120000-abcdef/photo_00.jpg",
                                 "/api/jobs/20260928-120000-abcdef/status", "/api/jobs/bad/status"])
def test_job_files_are_limited(env, url):
    eng, c = env
    (eng.jobs_dir / "20260928-120000-abcdef").mkdir()
    (eng.jobs_dir / "20260928-120000-abcdef" / "upload.png").write_bytes(PNG)
    (eng.jobs_dir / "20260928-120000-abcdef" / "photo_00.jpg").write_bytes(PNG)
    assert c.get(url).status_code == 404


def test_pages_and_static_files(env):
    _, c = env
    for route, marker in (("/", "Two Views of a Tree"), ("/app", 'id="run"'), ("/help", 'id="faq"')):
        r = c.get(route)
        assert r.status_code == 200 and marker in r.text and r.headers["content-type"].startswith("text/html")
    assert c.get("/?p=../server/app.py").text == c.get("/").text
    assert c.get("/css/app.css").status_code == 200 and c.get("/js/common.js").status_code == 200
    assert c.get("/helpdata/faq.json").json()["version"] == 1
    assert c.get("/js/%2e%2e/server/app.py").status_code == 404
    assert c.get("/server/app.py").status_code == 404
    assert c.get("/docs").status_code == 404 and c.get("/openapi.json").status_code == 404


def test_pages_are_revalidated_but_job_files_are_not(env):
    eng, c = env
    for url in ("/", "/app", "/help", "/css/app.css", "/js/app.js", "/helpdata/faq.json", "/api/health"):
        assert c.get(url).headers.get("cache-control") == "no-cache", url
    r = c.post("/api/ortho", files={"file": ("plot.png", PNG, "image/png")}, data={"gsd_m": "0.1"})
    assert "cache-control" not in c.get(f"/api/jobs/{r.json()['job']}/preview.jpg").headers


# ------------------------------------------------------------------ host and origin
def test_unknown_host_is_refused(env):
    eng, c = env
    assert c.get("/api/health", headers={"host": "evil.example:8765"}).status_code == 403
    assert c.get("/api/health", headers={"host": "127.0.0.1:8765"}).status_code == 200
    assert c.get("/api/health", headers={"host": "localhost:8765"}).status_code == 200


def test_posts_from_other_websites_are_refused(env):
    eng, c = env
    r = c.post("/api/ortho", files={"file": ("plot.png", PNG, "image/png")}, data={"gsd_m": "0.1"},
               headers={"origin": "https://some-other-site.example"})
    assert r.status_code == 403 and r.json()["error"] == "forbidden" and eng.calls == []
    r = c.post("/api/ortho", files={"file": ("plot.png", PNG, "image/png")}, data={"gsd_m": "0.1"},
               headers={"origin": "http://testserver"})
    assert r.status_code == 200


# ------------------------------------------------------------------ series
def test_series_runs_in_the_background_and_keeps_only_results(tmp_path):
    eng, c = make(tmp_path)
    r = c.post("/api/series", files=photos(["DJI_0003.JPG", "../x/DJI_0001.JPG", "C:\\a\\DJI_0002.JPG"]) +
               [("camera", ("camera.json", b'{"fx": 1}', "application/json"))], data={"altitude_m": "50"})
    assert r.status_code == 202 and r.json()["state"] == "queued"
    job = r.json()["job"]
    assert wait_done(c, job) == {"state": "done"}
    kind, saved, names, alt, cam, mdl = eng.calls[0]
    assert saved == ["photo_00.jpg", "photo_01.jpg", "photo_02.jpg"] and alt == 50.0 and cam == "camera.json" and mdl is None
    assert names == ["DJI_0003.JPG", "DJI_0001.JPG", "DJI_0002.JPG"]  # the user's names, without any folder
    assert c.get(f"/api/jobs/{job}/result.json").json()["mode"] == "series"
    assert c.get(f"/api/jobs/{job}/preview_0.jpg").status_code == 200
    assert sorted(p.name for p in (eng.jobs_dir / job).iterdir()) == ["preview_0.jpg", "result.json", "trees.csv"]


def test_series_error_is_reported_through_the_status(tmp_path):
    eng, c = make(tmp_path)
    job = c.post("/api/series", files=photos(["a.jpg", "b.jpg"])).json()["job"]
    st = wait_done(c, job)
    assert st["state"] == "error" and st["error"] == "altitude_missing"
    assert not (eng.jobs_dir / job).exists()


def test_series_unexpected_error_hides_internals(tmp_path):
    eng, c = make(tmp_path, fail=RuntimeError(r"C:\secret"))
    job = c.post("/api/series", files=photos(["a.jpg", "b.jpg"]), data={"altitude_m": "50"}).json()["job"]
    st = wait_done(c, job)
    assert st["error"] == "generic" and "secret" not in json.dumps(st)


@pytest.mark.parametrize("n", [1, 21])
def test_series_needs_two_to_twenty_photos(tmp_path, n):
    eng, c = make(tmp_path)
    r = c.post("/api/series", files=photos([f"p{k}.jpg" for k in range(n)]), data={"altitude_m": "50"})
    assert r.status_code == 422 and r.json()["error"] == "photo_count" and eng.calls == [] and jobs(eng) == []


@pytest.mark.parametrize("data,expected", [({"altitude_m": "0.05"}, "altitude_invalid"), ({"altitude_m": "50 m"}, "altitude_invalid"),
                                           ({"altitude_m": "50", "focal_px": "-914"}, "focal_invalid"),
                                           ({"altitude_m": "50", "model": "bogus"}, "model_invalid")])
def test_series_numbers_are_checked(tmp_path, data, expected):
    eng, c = make(tmp_path)
    r = c.post("/api/series", files=photos(["a.jpg", "b.jpg"]), data=data)
    assert r.status_code == 422 and r.json()["error"] == expected and jobs(eng) == []


def test_series_forwards_selected_model(tmp_path):
    eng, c = make(tmp_path)
    r = c.post("/api/series", files=photos(["a.jpg", "b.jpg"]), data={"altitude_m": "50", "model": "t2r"})
    assert r.status_code == 202
    assert wait_done(c, r.json()["job"]) == {"state": "done"}
    assert eng.calls[0][-1] == "t2r"


def test_camera_file_is_limited(tmp_path):
    eng, c = make(tmp_path)
    r = c.post("/api/series", files=photos(["a.jpg", "b.jpg"]) + [("camera", ("camera.json", b"x" * 70_000, "application/json"))],
               data={"altitude_m": "50"})
    assert r.status_code == 413 and jobs(eng) == []


def test_series_can_be_cancelled(tmp_path):
    gate = threading.Event()
    eng, c = make(tmp_path, gate=gate)
    job = c.post("/api/series", files=photos(["a.jpg", "b.jpg"]), data={"altitude_m": "50"}).json()["job"]
    assert c.delete(f"/api/jobs/{job}").json()["cancel"] is True
    st = wait_done(c, job)
    gate.set()
    assert st["state"] == "error" and st["error"] == "cancelled" and not (eng.jobs_dir / job).exists()
    assert c.delete("/api/jobs/20260928-120000-abcdef").status_code == 404


def test_a_queued_series_is_cancelled_at_once(tmp_path):
    hold = threading.Event()
    eng, c = make(tmp_path, hold=hold)
    job = c.post("/api/series", files=photos(["a.jpg", "b.jpg"]), data={"altitude_m": "50"}).json()["job"]
    assert c.get(f"/api/jobs/{job}/status").json()["state"] == "queued"
    assert c.delete(f"/api/jobs/{job}").json()["cancel"] is True
    st = c.get(f"/api/jobs/{job}/status").json()
    assert st["state"] == "error" and st["error"] == "cancelled"
    hold.set()  # its turn comes: the worker stops before the first step and removes the uploads
    for _ in range(500):
        if not (eng.jobs_dir / job).exists():
            break
        time.sleep(0.01)
    assert not (eng.jobs_dir / job).exists() and c.get(f"/api/jobs/{job}/status").json()["error"] == "cancelled"


def test_series_queue_is_limited(tmp_path):
    gate = threading.Event()
    eng, c = make(tmp_path, gate=gate)
    started = [c.post("/api/series", files=photos(["a.jpg", "b.jpg"]), data={"altitude_m": "50"}).status_code for _ in range(3)]
    r = c.post("/api/series", files=photos(["a.jpg", "b.jpg"]), data={"altitude_m": "50"})
    gate.set()
    assert started == [202, 202, 202] and r.status_code == 429 and r.json()["error"] == "busy"


# ------------------------------------------------------------------ cleanup
def test_clean_old_jobs(tmp_path):
    old, new, other = tmp_path / "20260101-000000-aaaaaa", tmp_path / "20260928-000000-bbbbbbbbbbbb", tmp_path / "keep"
    for d in (old, new, other):
        d.mkdir()
    t = time.time() - 48 * 3600
    for d in (old, other):
        os.utime(d, (t, t))
    assert app_mod.clean_old_jobs(tmp_path, 24) == 1
    assert sorted(p.name for p in tmp_path.iterdir()) == ["20260928-000000-bbbbbbbbbbbb", "keep"]
    assert app_mod.clean_old_jobs(tmp_path / "missing") == 0


def test_each_request_removes_jobs_older_than_a_day(env):
    eng, c = env
    old = eng.jobs_dir / "20260101-000000-aaaaaa"
    old.mkdir()
    t = time.time() - 30 * 3600
    os.utime(old, (t, t))
    r = c.post("/api/ortho", files={"file": ("plot.png", PNG, "image/png")}, data={"gsd_m": "0.1"})
    assert r.status_code == 200 and jobs(eng) == [r.json()["job"]]


def test_prune_jobs_drops_old_finished_entries():
    now = time.time()
    table = {"a": {"state": "done", "created": now - 30 * 3600}, "b": {"state": "running", "created": now - 30 * 3600},
             "c": {"state": "error", "created": now}}
    assert app_mod.prune_jobs(table) == 1 and sorted(table) == ["b", "c"]


def test_engine_new_job_matches_the_download_route(tmp_path):
    eng = Engine(tmp_path / "repo", tmp_path / "jobs")
    job, d = eng.new_job()
    assert app_mod.JOB_RE.fullmatch(job) and d.is_dir() and d.parent == tmp_path / "jobs"


def test_health_without_models(tmp_path):
    h = Engine(tmp_path / "repo", tmp_path / "jobs", device="cpu").health()
    assert h["app"] == "treeheight-site" and h["ready"] is False and h["appearance_model"] is None and h["pair_model"] is None
    assert h["device"] == "cpu" and h["loaded"] == {"appearance": False, "pair": False, "detector": False}
