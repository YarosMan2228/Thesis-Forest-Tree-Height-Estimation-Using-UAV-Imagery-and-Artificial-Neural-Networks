"""run_meta.json provenance record (audit 15.09, journal 213)."""
import json
from types import SimpleNamespace

from treeheight.utils.provenance import collect_run_meta, file_sha256, write_run_meta


def test_write_run_meta_records_index_hash_and_never_raises(tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    (root / "index.csv").write_text("instance,split\na.pt,train\n", encoding="utf-8")
    cfg = SimpleNamespace(data=SimpleNamespace(root=str(root), index_csv="index.csv"))
    meta = write_run_meta(tmp_path / "run", cfg=cfg, device="cpu", precision="fp32", extra={"note": "test"})
    assert meta is not None and (tmp_path / "run" / "run_meta.json").exists()
    on_disk = json.loads((tmp_path / "run" / "run_meta.json").read_text(encoding="utf-8"))
    assert on_disk["index_sha256"] == file_sha256(root / "index.csv") and on_disk["note"] == "test"
    assert on_disk["python"] and on_disk["host"] and on_disk["torch"] and on_disk["started_utc"].endswith("+00:00")
    assert "commit" in on_disk["git"] and "dirty" in on_disk["git"]
    # a broken config must not stop anything
    meta2 = collect_run_meta(cfg=object(), device=None)
    assert meta2["index_sha256"] is None
    # an unwritable location returns None instead of raising
    assert write_run_meta(tmp_path / "run" / "run_meta.json" / "x", cfg=None) is None
