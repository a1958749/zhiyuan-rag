"""Web knowledge bases: upload validation, background build, listing and pruning."""

import pytest

from agent_harness.retrieval.embedder import HashEmbedder
from agent_harness.retrieval.index import CorpusIndex
from agent_harness.web.kb import DEFAULT_KB, KnowledgeBases, UploadError, safe_filename


def _manager(tmp_path, kind="auto"):
    def make(kind, url):
        if kind == "http":
            raise RuntimeError("no GPU service in tests")
        return HashEmbedder(64)
    return KnowledgeBases("F:/corpus/index", root=tmp_path / "kb", embedder_kind=kind, make=make)


def test_safe_filename_strips_paths_and_rejects_bad_types():
    assert safe_filename("../../etc/notes.md") == "notes.md"
    assert safe_filename("C:\\Users\\me\\guide.txt") == "guide.txt"
    for bad in ("", ".env", "..", "photo.png", "archive.zip"):
        with pytest.raises(UploadError):
            safe_filename(bad)


def test_upload_limits_and_names(tmp_path):
    kb = _manager(tmp_path)
    with pytest.raises(UploadError, match="name"):
        kb.save_uploads("bad name", [("a.md", b"x")])
    with pytest.raises(UploadError, match="name"):
        kb.save_uploads(DEFAULT_KB, [("a.md", b"x")])
    with pytest.raises(UploadError, match="no files"):
        kb.save_uploads("team", [])
    with pytest.raises(UploadError, match="larger than"):
        kb.save_uploads("team", [("big.txt", b"x" * (5 * 1024 * 1024 + 1))])
    assert kb.save_uploads("team", [("../x/notes.md", b"# Notes")]) == ["notes.md"]
    assert (tmp_path / "kb" / "team" / "files" / "notes.md").read_bytes() == b"# Notes"
    assert not (tmp_path / "x").exists()


def test_build_lists_and_falls_back_to_hash_embedder(tmp_path):
    kb = _manager(tmp_path)
    assert [b.name for b in kb.list()] == [DEFAULT_KB]
    with pytest.raises(UploadError, match="upload some files"):
        kb.build("team", background=False)
    kb.save_uploads("team", [("deploy.md", b"# Deploy\n\nRun `shipit --canary` before the full rollout.\n"),
                             ("api.py", b"def rotate_keys(days: int):\n    return days\n")])
    status = kb.build("team", background=False)
    assert status["state"] == "ready" and status["files"] == 2 and status["embedder"] == "hash-embedder-v1"
    assert status["uploaded"] == ["api.py", "deploy.md"]
    team = kb.get("team")
    assert team.embedder == "hash" and team.chunks >= 2 and not team.builtin
    index = CorpusIndex.load(team.index_path)
    assert any(i.startswith("team/deploy.md_0_") for i in index.ids)
    with pytest.raises(LookupError):
        kb.get("nope")


def test_rebuild_keeps_live_index_until_pruned(tmp_path):
    kb = _manager(tmp_path, kind="hash")
    kb.save_uploads("team", [("a.md", b"alpha beta gamma\n")])
    first = kb.build("team", background=False) and kb.get("team").index_path
    kb.save_uploads("team", [("b.md", b"delta epsilon\n")])
    kb.build("team", background=False)
    second = kb.get("team").index_path
    assert first != second
    from pathlib import Path
    assert Path(first).is_dir()                       # the old build survives the new build
    assert kb.prune("team", in_use={first}) == []     # still in use: kept
    assert kb.prune("team") == [Path(first).name] and not Path(first).exists()
    assert kb.get("team").files == 2


def test_failed_build_reports_error_and_leaves_nothing(tmp_path):
    kb = _manager(tmp_path, kind="hash")
    kb.save_uploads("team", [("empty.md", b"   ")])
    status = kb.build("team", background=False)
    assert status["state"] == "error" and "no readable files" in status["message"]
    assert not list((tmp_path / "kb" / "team").glob("index-*"))
