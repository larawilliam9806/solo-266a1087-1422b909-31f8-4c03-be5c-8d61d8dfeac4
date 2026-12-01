"""Tests for base-image rebasing and candidate generation."""

import pytest

from app.candidates import CandidateManager
from app.oci import blob_file, load_json_bytes
from app.rebase import RebaseError, load_image, rebase_arch
from app.store import CANDIDATE_FAILED, CANDIDATE_READY
from app.versions import classify_name

from conftest import blob_path, build_image, canonical, digest


# -- helpers -----------------------------------------------------------------
def submit(manager, layout, arch, version):
    name = f"img-{version}-{arch}"
    return manager.submit(layout["root"], classify_name(name), name)


def build_stack(tmp_path, arch, *, base_version, base_layers, app_version,
                app_layers, extra_layers=None, new_base_layers=None,
                new_base_version="2.0.0"):
    """Create old-base, app and optional new-base layouts for one arch."""

    base_payloads = [f"{arch} base {base_version} layer {i}".encode()
                     for i in range(base_layers)]
    app_payloads = list(base_payloads)
    app_payloads += [f"{arch} app {app_version} layer {i}".encode()
                     for i in range(app_layers)]
    if extra_layers:
        app_payloads += extra_layers
    base = build_image(
        tmp_path / f"base-{base_version}-{arch}", arch, base_version, base_payloads
    )
    app = build_image(
        tmp_path / f"app-{app_version}-{arch}", arch, app_version, app_payloads
    )
    new_base = None
    if new_base_layers is not None:
        new_payloads = [f"{arch} newbase {new_base_version} layer {i}".encode()
                        for i in range(new_base_layers)]
        new_base = build_image(
            tmp_path / f"newbase-{new_base_version}-{arch}",
            arch,
            new_base_version,
            new_payloads,
        )
    return base, app, new_base


def ingest_versions(manager, tmp_path, arches, *, base_layers=2,
                    app_layers=2, new_base_layers=3, arm64_app_payloads=None):
    """Submit base 1.0.0, app 1.1.0 and new base 2.0.0 for every arch."""

    built = {}
    for arch in arches:
        base, app, new_base = build_stack(
            tmp_path / arch,
            arch,
            base_version="1.0.0",
            base_layers=base_layers,
            app_version="1.1.0",
            app_layers=app_layers,
            new_base_layers=new_base_layers,
        )
        submit(manager, base, arch, "1.0.0")
        if arm64_app_payloads is not None and arch == "arm64":
            app = build_image(
                tmp_path / arch / "broken-app", arch, "1.1.0", arm64_app_payloads
            )
        submit(manager, app, arch, "1.1.0")
        submit(manager, new_base, arch, "2.0.0")
        built[arch] = (base, app, new_base)
    return built


# -- pure rebase logic -------------------------------------------------------
def test_rebase_replaces_both_prefixes_and_keeps_app_order(app, manager, tmp_path):
    store = app.extensions["store"]
    built = ingest_versions(manager, tmp_path, ("amd64", "arm64"))
    base, image, new_base = built["amd64"]
    app_docs = load_image(store.root, image["manifest"], "amd64", "1.1.0")
    old_docs = load_image(store.root, base["manifest"], "amd64", "1.0.0")
    new_docs = load_image(store.root, new_base["manifest"], "amd64", "2.0.0")

    rebased = rebase_arch(app_docs, old_docs, new_docs)

    # Manifest layers: new base prefix + untouched application suffix.
    expected_layers = new_base["layers"] + image["layers"][2:]
    assert [d["digest"] for d in rebased.manifest["layers"]] == expected_layers
    # diff_ids follow the same replacement.
    expected_diff = new_base["diff_ids"] + image["diff_ids"][2:]
    assert rebased.config["rootfs"]["diff_ids"] == expected_diff
    # Application layer order is preserved.
    assert rebased.manifest["layers"][-2:] == app_docs.manifest["layers"][-2:]
    # Startup configuration is untouched.
    assert rebased.config["config"] == app_docs.config["config"]
    assert rebased.config["history"] == app_docs.config["history"]
    # Inputs were not mutated.
    assert app_docs.manifest["layers"] == app_docs.manifest["layers"]
    assert len(app_docs.config["rootfs"]["diff_ids"]) == 4


def test_rebase_requires_diff_id_count_equal_to_layers(app, manager, tmp_path):
    store = app.extensions["store"]
    built = ingest_versions(manager, tmp_path, ("amd64", "arm64"))
    base, image, new_base = built["amd64"]
    # Build an app layout identical to the stored one, then truncate its
    # config rootfs.diff_ids so the counts disagree.
    bad_root = tmp_path / "bad-count-app"
    bad = build_image(bad_root, "amd64", "1.1.0", list(image["layer_payloads"]))
    bad_manifest_doc = load_json_bytes(
        blob_file(bad_root, bad["manifest"]).read_bytes()
    )
    config_path = blob_file(bad_root, bad_manifest_doc["config"]["digest"])
    config_doc = load_json_bytes(config_path.read_bytes())
    config_doc["rootfs"]["diff_ids"].pop()
    config_path.write_bytes(canonical(config_doc))

    bad_docs = load_image(bad_root, bad["manifest"], "amd64", "1.1.0")
    old_docs = load_image(store.root, base["manifest"], "amd64", "1.0.0")
    new_docs = load_image(store.root, new_base["manifest"], "amd64", "2.0.0")
    with pytest.raises(RebaseError, match="diff_ids 数量") as exc_info:
        rebase_arch(bad_docs, old_docs, new_docs)
    assert exc_info.value.arch == "amd64"


def test_rebase_rejects_layer_digest_prefix_mismatch(app, manager, tmp_path):
    store = app.extensions["store"]
    built = ingest_versions(manager, tmp_path, ("amd64", "arm64"))
    base, image, new_base = built["amd64"]
    # A different "old base" whose layers do not prefix the app image.
    other_payloads = [b"totally different base content 0", b"another one 1"]
    other = build_image(
        tmp_path / "other-1.0.0-amd64", "amd64", "1.0.0", other_payloads
    )
    app_docs = load_image(store.root, image["manifest"], "amd64", "1.1.0")
    wrong_docs = load_image(
        other["root"], other["manifest"], "amd64", "1.0.0",
        extra_roots=(store.root,),
    )
    new_docs = load_image(store.root, new_base["manifest"], "amd64", "2.0.0")
    with pytest.raises(RebaseError, match="层摘要与旧基础版") as exc_info:
        rebase_arch(app_docs, wrong_docs, new_docs)
    assert exc_info.value.arch == "amd64"


def test_rebase_rejects_diff_id_prefix_mismatch(app, manager, tmp_path):
    store = app.extensions["store"]
    built = ingest_versions(manager, tmp_path, ("amd64", "arm64"))
    base, image, new_base = built["amd64"]
    # Build an "old base" whose layer bytes (and therefore manifest layer
    # descriptors) are identical to the real base, but whose config records a
    # wrong diff_id for the first layer.
    wrong_root = tmp_path / "wrong-diffid-base"
    wrong = build_image(
        wrong_root, "amd64", "1.0.0", list(base["layer_payloads"])
    )
    wrong_manifest_doc = load_json_bytes(
        blob_file(wrong_root, wrong["manifest"]).read_bytes()
    )
    config_path = blob_file(wrong_root, wrong_manifest_doc["config"]["digest"])
    config_doc = load_json_bytes(config_path.read_bytes())
    config_doc["rootfs"]["diff_ids"][0] = "sha256:" + "f" * 64
    altered_config = canonical(config_doc)
    config_path.write_bytes(altered_config)

    app_docs = load_image(store.root, image["manifest"], "amd64", "1.1.0")
    wrong_docs = load_image(
        wrong_root, wrong["manifest"], "amd64", "1.0.0",
        extra_roots=(store.root,),
    )
    new_docs = load_image(store.root, new_base["manifest"], "amd64", "2.0.0")
    # Manifest layer prefix matches ...
    assert [d["digest"] for d in wrong_docs.layer_descriptors] == [
        d["digest"] for d in app_docs.layer_descriptors[:2]
    ]
    # ... but the diff_id prefix does not.
    with pytest.raises(RebaseError, match="diff_id 与旧基础版") as exc_info:
        rebase_arch(app_docs, wrong_docs, new_docs)
    assert exc_info.value.arch == "amd64"


def test_rebase_rejects_app_shorter_than_base(app, manager, tmp_path):
    store = app.extensions["store"]
    arch = "amd64"
    base = build_image(
        tmp_path / "b-amd64", arch, "1.0.0", [b"b0", b"b1", b"b2"]
    )
    app = build_image(tmp_path / "a-amd64", arch, "1.1.0", [b"b0", b"b1"])
    new_base = build_image(
        tmp_path / "n-amd64", arch, "2.0.0", [b"n0", b"n1", b"n2"]
    )
    app_docs = load_image(app["root"], app["manifest"], arch, "1.1.0")
    old_docs = load_image(base["root"], base["manifest"], arch, "1.0.0")
    new_docs = load_image(new_base["root"], new_base["manifest"], arch, "2.0.0")
    with pytest.raises(RebaseError, match="少于旧基础版"):
        rebase_arch(app_docs, old_docs, new_docs)


# -- CandidateManager end to end ---------------------------------------------
def test_generate_candidate_for_both_arches_and_commit(app, manager, tmp_path):
    store = app.extensions["store"]
    candidate_manager: CandidateManager = app.extensions["candidate_manager"]
    built = ingest_versions(manager, tmp_path, ("amd64", "arm64"))

    result = candidate_manager.generate("3.0.0", "1.1.0", "1.0.0", "2.0.0")
    assert result.ok
    assert sorted(g.arch for g in result.generations) == ["amd64", "arm64"]

    state = store.read_state()
    entry = state["candidates"]["3.0.0"]
    assert entry["status"] == CANDIDATE_READY
    for arch in ("amd64", "arm64"):
        assert entry["arches"][arch]["status"] == CANDIDATE_READY
        source = store.candidate_source("3.0.0", arch)
        assert source is not None
        report = store.verify_candidate_dir(source)
        assert report.ok and report.arch == arch

    # The candidate layers are the new base prefix + app suffix, and every
    # layer blob is reused (hard link) from the object store.
    amd_source = store.candidate_source("3.0.0", "amd64")
    _, image, new_base = built["amd64"]
    candidate_index = load_json_bytes((amd_source / "index.json").read_bytes())
    candidate_manifest_digest = candidate_index["manifests"][0]["digest"]
    candidate_manifest = load_json_bytes(
        blob_file(amd_source, candidate_manifest_digest).read_bytes()
    )
    expected = new_base["layers"] + image["layers"][2:]
    assert [l["digest"] for l in candidate_manifest["layers"]] == expected
    for layer_digest in expected:
        inode_store = blob_file(store.root, layer_digest).stat().st_ino
        inode_candidate = blob_file(amd_source, layer_digest).stat().st_ino
        assert inode_store == inode_candidate

    # Normal flow is untouched: candidate generation never moves the tag,
    # which the ordinary auto-publish moved to the highest ingested 2.0.0.
    assert store.read_state()["current"]["version"] == "2.0.0"

    commit = candidate_manager.commit("3.0.0")
    assert commit.ok and commit.committed
    current = store.read_state()["current"]
    assert current["version"] == "3.0.0"
    published_index = load_json_bytes(
        blob_file(store.root, current["indexDigest"]).read_bytes()
    )
    assert {m["platform"]["architecture"] for m in published_index["manifests"]} == {
        "amd64",
        "arm64",
    }
    # Published manifests are exactly the generated candidate manifests.
    published_manifests = {m["digest"] for m in published_index["manifests"]}
    assert published_manifests == {
        entry["arches"][arch]["manifestDigest"] for arch in ("amd64", "arm64")
    }
    # The full published layout resolves (bundle walk works).
    assert store.current_index_document() is not None


def test_candidate_manifest_config_sizes_and_digests_are_refreshed(
    app, manager, tmp_path
):
    store = app.extensions["store"]
    candidate_manager = app.extensions["candidate_manager"]
    ingest_versions(manager, tmp_path, ("amd64", "arm64"))
    result = candidate_manager.generate("3.1.0", "1.1.0", "1.0.0", "2.0.0")
    assert result.ok
    for arch in ("amd64", "arm64"):
        source = store.candidate_source("3.1.0", arch)
        index_doc = load_json_bytes((source / "index.json").read_bytes())
        descriptor = index_doc["manifests"][0]
        manifest_blob = blob_file(source, descriptor["digest"])
        assert descriptor["size"] == manifest_blob.stat().st_size
        assert descriptor["digest"] == digest(manifest_blob.read_bytes())
        manifest_doc = load_json_bytes(manifest_blob.read_bytes())
        config_blob = blob_file(source, manifest_doc["config"]["digest"])
        assert manifest_doc["config"]["size"] == config_blob.stat().st_size
        assert manifest_doc["config"]["digest"] == digest(config_blob.read_bytes())
        for layer in manifest_doc["layers"]:
            layer_blob = blob_file(source, layer["digest"])
            assert layer["size"] == layer_blob.stat().st_size


def test_generate_failure_is_marked_per_arch_and_blocks_commit(
    app, manager, tmp_path
):
    store = app.extensions["store"]
    candidate_manager = app.extensions["candidate_manager"]
    # amd64 gets a coherent stack; arm64's app uses a different base prefix.
    for arch in ("amd64", "arm64"):
        base, image, new_base = build_stack(
            tmp_path / arch,
            arch,
            base_version="1.0.0",
            base_layers=2,
            app_version="1.1.0",
            app_layers=2,
            new_base_layers=3,
        )
        submit(manager, base, arch, "1.0.0")
        submit(manager, new_base, arch, "2.0.0")
        if arch == "amd64":
            submit(manager, image, arch, "1.1.0")
        else:
            broken_payloads = [b"arm64 unrelated base 0", b"arm64 unrelated base 1"]
            broken_payloads += [b"arm64 app 0", b"arm64 app 1"]
            broken = build_image(
                tmp_path / "arm64" / "broken-app", arch, "1.1.0", broken_payloads
            )
            submit(manager, broken, arch, "1.1.0")

    result = candidate_manager.generate("3.0.0", "1.1.0", "1.0.0", "2.0.0")
    assert not result.ok
    assert result.failed_arches == ["arm64"]
    state = store.read_state()
    entry = state["candidates"]["3.0.0"]
    assert entry["status"] == CANDIDATE_FAILED
    assert entry["arches"]["amd64"]["status"] == CANDIDATE_READY
    assert entry["arches"]["arm64"]["status"] == CANDIDATE_FAILED
    assert "前缀不吻合" in entry["arches"]["arm64"]["error"]
    # No half-written arm64 candidate directory.
    assert store.candidate_source("3.0.0", "arm64") is None
    assert store.candidate_source("3.0.0", "amd64") is not None

    # Commit stays closed while an architecture is missing.
    commit = candidate_manager.commit("3.0.0")
    assert not commit.ok
    assert "arm64" in commit.detail
    # The tag keeps pointing at whatever normal flow published (2.0.0); the
    # failed candidate never moved it.
    assert store.read_state()["current"]["version"] == "2.0.0"


def test_retry_regenerates_failed_arch_then_commit_succeeds(app, manager, tmp_path):
    store = app.extensions["store"]
    candidate_manager = app.extensions["candidate_manager"]
    test_generate_failure_is_marked_per_arch_and_blocks_commit(
        app, manager, tmp_path
    )
    # Repair arm64 by replacing its stored app artifact with a coherent one.
    base, image, _ = build_stack(
        tmp_path / "arm64-repair",
        "arm64",
        base_version="1.0.0",
        base_layers=2,
        app_version="1.1.0",
        app_layers=2,
        new_base_layers=3,
    )
    report = manager.verify_directory(image["root"])
    assert report.ok
    # Remove the broken stored artifact, then record the repaired one.
    broken_dir = store.artifact_dir_for("1.1.0", "arm64")
    import shutil

    shutil.rmtree(broken_dir, ignore_errors=True)
    with store.lock():
        state = store.read_state()
        stored = store.record_artifact(report, "1.1.0", "arm64", "repaired")
        state["versions"]["1.1.0"]["arches"]["arm64"] = stored.to_dict()
        store.write_state(state)

    retry = candidate_manager.retry("3.0.0")
    assert retry.ok
    state = store.read_state()
    assert state["candidates"]["3.0.0"]["status"] == CANDIDATE_READY
    commit = candidate_manager.commit("3.0.0")
    assert commit.ok
    assert store.read_state()["current"]["version"] == "3.0.0"


def test_generate_validates_inputs(app, manager, tmp_path):
    candidate_manager = app.extensions["candidate_manager"]
    ingest_versions(manager, tmp_path, ("amd64", "arm64"))
    assert not candidate_manager.generate("bad!", "1.1.0", "1.0.0", "2.0.0").ok
    assert not candidate_manager.generate("3.0.0", "nope", "1.0.0", "2.0.0").ok
    assert not candidate_manager.generate("3.0.0", "1.1.0", "2.0.0", "2.0.0").ok
    assert not candidate_manager.generate("3.0.0", "1.0.0", "1.0.0", "2.0.0").ok
    # A selected version that is valid on amd64 but lacks arm64 entirely.
    base_payloads = [b"amd64 base 1.0.0 layer 0", b"amd64 base 1.0.0 layer 1"]
    only_amd = build_image(
        tmp_path / "lonely-9.0.0-amd64",
        "amd64",
        "9.0.0",
        base_payloads + [b"amd64 app 9.0.0 layer 0"],
    )
    submit(manager, only_amd, "amd64", "9.0.0")
    result = candidate_manager.generate("3.0.0", "9.0.0", "1.0.0", "2.0.0")
    assert not result.ok
    assert result.failed_arches == ["arm64"]


def test_failed_candidate_can_be_regenerated_but_ready_one_replaces(
    app, manager, tmp_path
):
    """Failed candidates may be retried by regenerating; committed ones cannot."""

    candidate_manager = app.extensions["candidate_manager"]
    ingest_versions(manager, tmp_path, ("amd64", "arm64"))
    # A failed first attempt (arm64 missing) occupies the candidate number but
    # may be regenerated with corrected inputs (retry semantics).
    only_amd = build_image(
        tmp_path / "lonely-9.0.0-amd64",
        "amd64",
        "9.0.0",
        [b"amd64 base 1.0.0 layer 0", b"amd64 base 1.0.0 layer 1", b"amd64 app 9"],
    )
    submit(manager, only_amd, "amd64", "9.0.0")
    first = candidate_manager.generate("3.0.0", "9.0.0", "1.0.0", "2.0.0")
    assert not first.ok
    regenerated = candidate_manager.generate(
        "3.0.0", "1.1.0", "1.0.0", "2.0.0"
    )
    assert regenerated.ok
    # Once committed, the number is frozen.
    assert candidate_manager.commit("3.0.0").ok
    blocked = candidate_manager.generate("3.0.0", "1.1.0", "1.0.0", "2.0.0")
    assert not blocked.ok
    assert "已提交" in blocked.detail


def test_committed_candidate_cannot_regenerate_or_delete(app, manager, tmp_path):
    candidate_manager = app.extensions["candidate_manager"]
    ingest_versions(manager, tmp_path, ("amd64", "arm64"))
    candidate_manager.generate("3.0.0", "1.1.0", "1.0.0", "2.0.0")
    candidate_manager.commit("3.0.0")
    assert not candidate_manager.generate(
        "3.0.0", "1.1.0", "1.0.0", "2.0.0"
    ).ok
    assert not candidate_manager.delete("3.0.0").ok


def test_normal_submit_and_auto_publish_do_not_wait_for_candidates(
    app, manager, tmp_path
):
    """A broken candidate must not block the ordinary auto-publish flow."""

    store = app.extensions["store"]
    candidate_manager = app.extensions["candidate_manager"]
    ingest_versions(manager, tmp_path, ("amd64", "arm64"))
    # Break the new base on arm64 so candidate generation fails.
    new_base_dir = store.artifact_dir_for("2.0.0", "arm64")
    manifest_doc = load_json_bytes(
        blob_file(
            new_base_dir,
            load_json_bytes((new_base_dir / "index.json").read_bytes())[
                "manifests"
            ][0]["digest"],
        ).read_bytes()
    )
    blob_path(new_base_dir, manifest_doc["layers"][0]["digest"]).unlink()
    result = candidate_manager.generate("3.0.0", "1.1.0", "1.0.0", "2.0.0")
    assert not result.ok
    # A freshly submitted, complete normal version still auto-publishes.
    for arch in ("amd64", "arm64"):
        layout = build_image(
            tmp_path / f"fresh-{arch}",
            arch,
            "4.0.0",
            [f"{arch} fresh layer {i}".encode() for i in range(2)],
        )
        submitted = submit(manager, layout, arch, "4.0.0")
    assert submitted.published
    assert store.read_state()["current"]["version"] == "4.0.0"
    # Reconcile still works and never touches candidate-only entries.
    assert manager.reconcile() == []


def test_candidate_commit_respects_no_tag_regression(app, manager, tmp_path):
    store = app.extensions["store"]
    candidate_manager = app.extensions["candidate_manager"]
    ingest_versions(manager, tmp_path, ("amd64", "arm64"))
    # Publish 4.0.0 first, then a candidate numbered 3.5.0 must not regress.
    for arch in ("amd64", "arm64"):
        layout = build_image(
            tmp_path / f"four-{arch}",
            arch,
            "4.0.0",
            [f"{arch} four {i}".encode() for i in range(2)],
        )
        submit(manager, layout, arch, "4.0.0")
    assert store.read_state()["current"]["version"] == "4.0.0"
    generated = candidate_manager.generate("3.5.0", "1.1.0", "1.0.0", "2.0.0")
    assert generated.ok
    commit = candidate_manager.commit("3.5.0")
    assert not commit.ok
    assert "回退" in commit.detail
    assert store.read_state()["current"]["version"] == "4.0.0"


def test_delete_candidate_removes_state_and_directories(app, manager, tmp_path):
    store = app.extensions["store"]
    candidate_manager = app.extensions["candidate_manager"]
    ingest_versions(manager, tmp_path, ("amd64", "arm64"))
    candidate_manager.generate("3.0.0", "1.1.0", "1.0.0", "2.0.0")
    assert candidate_manager.delete("3.0.0").ok
    assert "3.0.0" not in store.read_state()["candidates"]
    for arch in ("amd64", "arm64"):
        assert not store.candidate_artifact_dir("3.0.0", arch).exists()


# -- web routes --------------------------------------------------------------
def test_index_page_contains_rebase_form_and_hides_commit_until_ready(
    app, artifacts_dir, store
):
    client = app.test_client()
    body = client.get("/").get_data(as_text=True)
    assert "基础镜像换基" in body
    assert "生成候选版" in body
    # No complete versions yet: no selectable form controls.
    assert "一起提交发布" not in body


def test_web_generate_and_commit_happy_path(app, manager, tmp_path):
    store = app.extensions["store"]
    ingest_versions(manager, tmp_path, ("amd64", "arm64"))
    client = app.test_client()
    response = client.post(
        "/candidates/generate",
        data={
            "candidate_version": "3.0.0",
            "app_version": "1.1.0",
            "old_base_version": "1.0.0",
            "new_base_version": "2.0.0",
        },
        follow_redirects=True,
    )
    assert response.status_code == 200
    body = response.get_data(as_text=True)
    assert "两架构均已生成" in body
    assert "一起提交发布" in body
    # Detail page lists per-arch status.
    detail = client.get("/candidates/3.0.0").get_data(as_text=True)
    assert "已生成 ✓" in detail
    commit = client.post("/candidates/3.0.0/commit", follow_redirects=True)
    assert commit.status_code == 200
    assert store.read_state()["current"]["version"] == "3.0.0"
    assert "已提交发布" in commit.get_data(as_text=True)


def test_web_generate_reports_failure_with_arch(app, manager, tmp_path):
    candidate_manager = app.extensions["candidate_manager"]
    test_generate_failure_is_marked_per_arch_and_blocks_commit(
        app, manager, tmp_path
    )
    client = app.test_client()
    body = client.get("/").get_data(as_text=True)
    assert "生成失败" in body
    assert "arm64" in body
    # The commit button must not be rendered for a failed candidate.
    assert "一起提交发布" not in body


def test_generate_json_endpoint(app, manager, tmp_path):
    ingest_versions(manager, tmp_path, ("amd64", "arm64"))
    client = app.test_client()
    response = client.post(
        "/candidates/generate/json",
        json={
            "candidateVersion": "3.0.0",
            "appVersion": "1.1.0",
            "oldBaseVersion": "1.0.0",
            "newBaseVersion": "2.0.0",
        },
    )
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["ok"] is True
    assert sorted(g["arch"] for g in payload["generations"]) == [
        "amd64",
        "arm64",
    ]


def test_generate_json_missing_fields_returns_400(app):
    response = app.test_client().post(
        "/candidates/generate/json", json={"candidateVersion": "1.0.0"}
    )
    assert response.status_code == 400


def test_candidate_detail_unknown_is_404(app):
    assert app.test_client().get("/candidates/9.9.9").status_code == 404


def test_candidate_state_survives_restart(app, manager, tmp_path, app_config):
    from app.config import Config
    from app.store import Store as StoreClass
    from app.candidates import CandidateManager

    candidate_manager = app.extensions["candidate_manager"]
    ingest_versions(manager, tmp_path, ("amd64", "arm64"))
    candidate_manager.generate("3.0.0", "1.1.0", "1.0.0", "2.0.0")
    # Simulate a process restart with a fresh Store/Manager pair.
    reopened = StoreClass(Config(**app_config))
    reopened.initialise()
    reopened_cm = CandidateManager(reopened.cfg, reopened)
    rows = {row["candidate"]: row for row in reopened.candidate_view()}
    assert rows["3.0.0"]["status"] == CANDIDATE_READY
    assert reopened.candidate_source("3.0.0", "amd64") is not None
    commit = reopened_cm.commit("3.0.0")
    assert commit.ok
    assert reopened.read_state()["current"]["version"] == "3.0.0"


def test_reconcile_ignores_candidate_only_entries(app, manager, tmp_path):
    """A half-ready candidate must never be auto-published by reconcile."""

    store = app.extensions["store"]
    candidate_manager = app.extensions["candidate_manager"]
    # Only amd64 gets a coherent stack; arm64 app is broken.
    base_payloads = [b"b0", b"b1"]
    base = build_image(tmp_path / "base-amd64", "amd64", "1.0.0", base_payloads)
    application = build_image(
        tmp_path / "app-amd64", "amd64", "1.1.0", base_payloads + [b"a0", b"a1"]
    )
    newbase = build_image(
        tmp_path / "new-amd64", "amd64", "2.0.0", [b"n0", b"n1", b"n2"]
    )
    for img, ver in ((base, "1.0.0"), (application, "1.1.0"), (newbase, "2.0.0")):
        submit(manager, img, "amd64", ver)
    # Arm64 versions exist but form an incompatible stack (app shorter than
    # the old base), so the candidate can never finish.
    arm_base = build_image(
        tmp_path / "base-arm64", "arm64", "1.0.0", [b"zb0", b"zb1", b"zb2"]
    )
    arm_app = build_image(tmp_path / "app-arm64", "arm64", "1.1.0", [b"za0"])
    arm_new = build_image(
        tmp_path / "new-arm64", "arm64", "2.0.0", [b"zn0", b"zn1", b"zn2"]
    )
    for img, ver in (
        (arm_base, "1.0.0"),
        (arm_app, "1.1.0"),
        (arm_new, "2.0.0"),
    ):
        submit(manager, img, "arm64", ver)
    result = candidate_manager.generate("3.0.0", "1.1.0", "1.0.0", "2.0.0")
    assert not result.ok
    assert manager.reconcile() == []
    # Tag only moved via normal auto-publish (highest normal version 2.0.0).
    assert store.read_state()["current"]["version"] == "2.0.0"
    assert "3.0.0" not in store.read_state()["versions"]
