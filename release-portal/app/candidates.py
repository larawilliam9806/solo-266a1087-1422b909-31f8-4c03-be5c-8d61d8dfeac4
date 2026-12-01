"""Orchestration of base-image rebase candidates.

A candidate reuses an already verified application image and replaces its old
base-image layer prefix with a compatible new base, per architecture.  The
normal submit/auto-publish flow never waits on candidate generation: this
module only touches the ``candidates`` section of the state file until an
operator explicitly commits a candidate whose architectures all succeeded.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from .config import Config
from .rebase import RebaseError, load_image, rebase_arch
from .store import (
    CANDIDATE_FAILED,
    CANDIDATE_PENDING,
    CANDIDATE_READY,
    CandidateError,
    Store,
    StoreError,
)
from .util import utcnow
from .versions import parse_version

log = logging.getLogger(__name__)


@dataclass
class ArchGeneration:
    arch: str
    ok: bool
    detail: str
    manifest_digest: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "arch": self.arch,
            "ok": self.ok,
            "detail": self.detail,
            "manifestDigest": self.manifest_digest,
        }


@dataclass
class CandidateResult:
    candidate: str
    ok: bool
    generations: list[ArchGeneration] = field(default_factory=list)
    committed: bool = False
    detail: str | None = None

    @property
    def failed_arches(self) -> list[str]:
        return [g.arch for g in self.generations if not g.ok]

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate": self.candidate,
            "ok": self.ok,
            "committed": self.committed,
            "detail": self.detail,
            "generations": [g.to_dict() for g in self.generations],
            "failedArches": self.failed_arches,
        }


class CandidateManager:
    def __init__(self, cfg: Config, store: Store):
        self.cfg = cfg
        self.store = store

    # -- helpers ------------------------------------------------------------
    def _stored_manifest(self, version: str, arch: str) -> str:
        state = self.store.read_state()
        entry = (state.get("versions") or {}).get(version)
        if not entry:
            raise RebaseError(f"版本 {version} 不存在（尚未核验入库）", arch)
        arch_entry = (entry.get("arches") or {}).get(arch)
        if not arch_entry:
            raise RebaseError(f"版本 {version} 缺少 {arch} 架构的核验产物", arch)
        digest = arch_entry.get("manifestDigest")
        if not digest:
            raise RebaseError(f"版本 {version}（{arch}）缺少清单摘要记录", arch)
        return digest

    def _require_verified_on_disk(self, version: str, arch: str) -> None:
        source = self.store.artifact_source(version, arch)
        if source is None:
            raise RebaseError(
                f"版本 {version}（{arch}）的已核验产物目录缺失", arch
            )
        report = self.store.verify_artifact_dir(source)
        if not report.ok:
            raise RebaseError(
                f"版本 {version}（{arch}）重新核验失败：{report.summary()}", arch
            )

    # -- generation ---------------------------------------------------------
    def generate(
        self,
        candidate: str,
        app_version: str,
        old_base_version: str,
        new_base_version: str,
    ) -> CandidateResult:
        """Generate every architecture of a candidate, isolating failures."""

        parsed = parse_version(candidate)
        if parsed is None:
            return CandidateResult(
                candidate,
                False,
                detail="候选版号必须是纯数字版号（例如 2.1.0）",
            )
        candidate = parsed.text
        for label, version in (
            ("应用版", app_version),
            ("旧基础版", old_base_version),
            ("新基础版", new_base_version),
        ):
            if parse_version(version) is None:
                return CandidateResult(
                    candidate, False, detail=f"{label}版号非法：{version!r}"
                )
        if old_base_version == new_base_version:
            return CandidateResult(
                candidate, False, detail="旧基础版与新基础版相同，无需换基"
            )
        if app_version in (old_base_version, new_base_version):
            return CandidateResult(
                candidate,
                False,
                detail="应用版不能与基础版相同（基础版必须是应用镜像的层前缀）",
            )

        with self.store.lock():
            state = self.store.read_state()
            existing = (state.get("candidates") or {}).get(candidate)
            if existing:
                if existing.get("committed"):
                    return CandidateResult(
                        candidate,
                        False,
                        detail=f"候选版 {candidate} 已提交发布，不能重新生成",
                    )
                if any(
                    (a or {}).get("status") == CANDIDATE_PENDING
                    for a in (existing.get("arches") or {}).values()
                ):
                    return CandidateResult(
                        candidate,
                        False,
                        detail=f"候选版 {candidate} 已有生成任务在处理中",
                    )
            state.setdefault("candidates", {})[candidate] = {
                "appVersion": app_version,
                "oldBaseVersion": old_base_version,
                "newBaseVersion": new_base_version,
                "status": CANDIDATE_PENDING,
                "committed": False,
                "arches": {
                    arch: {"status": CANDIDATE_PENDING, "at": utcnow()}
                    for arch in self.cfg.arches
                },
                "createdAt": utcnow(),
                "updatedAt": utcnow(),
            }
            self.store.write_state(state)

        generations: list[ArchGeneration] = []
        for arch in self.cfg.arches:
            generations.append(
                self._generate_arch(
                    candidate,
                    arch,
                    app_version,
                    old_base_version,
                    new_base_version,
                )
            )
        ok = all(g.ok for g in generations)
        with self.store.lock():
            state = self.store.read_state()
            entry = state["candidates"][candidate]
            entry["status"] = CANDIDATE_READY if ok else CANDIDATE_FAILED
            entry["updatedAt"] = utcnow()
            self.store.write_state(state)
        failed = [g.arch for g in generations if not g.ok]
        detail = None
        if not ok:
            detail = "以下架构生成失败：" + "、".join(failed)
        return CandidateResult(candidate, ok, generations, detail=detail)

    def _generate_arch(
        self,
        candidate: str,
        arch: str,
        app_version: str,
        old_base_version: str,
        new_base_version: str,
    ) -> ArchGeneration:
        try:
            # All three versions must be fully verified before they can be
            # combined; the article store is the source of truth.
            for version in (app_version, old_base_version, new_base_version):
                self._require_verified_on_disk(version, arch)
            app_manifest = self._stored_manifest(app_version, arch)
            old_manifest = self._stored_manifest(old_base_version, arch)
            new_manifest = self._stored_manifest(new_base_version, arch)

            app_docs = load_image(
                self.store.root, app_manifest, arch, app_version
            )
            old_docs = load_image(
                self.store.root, old_manifest, arch, old_base_version
            )
            new_docs = load_image(
                self.store.root, new_manifest, arch, new_base_version
            )
            rebased = rebase_arch(app_docs, old_docs, new_docs)

            # Every new-base / kept application layer must already be in the
            # shared object store; the materialiser hard-links them.
            for digest in rebased.required_blobs:
                if not self.store.has_blob(digest):
                    raise RebaseError(
                        f"换基所需层对象 {digest} 不在对象库中", arch
                    )
            platform = (
                self.store.read_state()["versions"][app_version]["arches"][
                    arch
                ].get("platform")
                or {"architecture": arch, "os": "linux"}
            )
            descriptor = self.store.materialise_candidate(
                candidate,
                arch,
                rebased,
                platform,
                app_version=app_version,
                old_base_version=old_base_version,
                new_base_version=new_base_version,
            )
        except (RebaseError, StoreError, OSError, ValueError) as exc:
            located = getattr(exc, "arch", None) or arch
            message = str(exc)
            log.warning("candidate %s %s failed: %s", candidate, located, message)
            self._record_arch_failure(candidate, located, message)
            return ArchGeneration(located, False, message)
        self._record_arch_success(candidate, arch, descriptor)
        return ArchGeneration(
            arch,
            True,
            f"已生成（新基础层 {descriptor['baseLayerCount']} 层，"
            f"保留应用层 {descriptor['keptAppLayerCount']} 层）",
            manifest_digest=descriptor["manifestDigest"],
        )

    def _record_arch_failure(
        self, candidate: str, arch: str, message: str
    ) -> None:
        with self.store.lock():
            state = self.store.read_state()
            entry = (state.get("candidates") or {}).get(candidate)
            if entry is None:
                return
            entry.setdefault("arches", {})[arch] = {
                "status": CANDIDATE_FAILED,
                "error": message,
                "at": utcnow(),
            }
            entry["status"] = CANDIDATE_FAILED
            entry["updatedAt"] = utcnow()
            self.store.write_state(state)
            self.store.remove_candidate_dir(candidate, arch)

    def _record_arch_success(
        self, candidate: str, arch: str, descriptor: dict[str, Any]
    ) -> None:
        with self.store.lock():
            state = self.store.read_state()
            entry = (state.get("candidates") or {}).get(candidate)
            if entry is None:
                raise CandidateError(f"候选版 {candidate} 的状态已丢失")
            entry.setdefault("arches", {})[arch] = {
                "status": CANDIDATE_READY,
                "at": utcnow(),
                **descriptor,
            }
            entry["updatedAt"] = utcnow()
            self.store.write_state(state)

    # -- commit -------------------------------------------------------------
    def commit(self, candidate: str) -> CandidateResult:
        """Publish a fully generated candidate through the normal tag path."""

        parsed = parse_version(candidate)
        if parsed is None:
            return CandidateResult(candidate, False, detail="候选版号非法")
        candidate = parsed.text
        with self.store.lock():
            state = self.store.read_state()
            entry = (state.get("candidates") or {}).get(candidate)
            if not entry:
                return CandidateResult(
                    candidate, False, detail=f"候选版 {candidate} 不存在"
                )
            if entry.get("committed"):
                return CandidateResult(
                    candidate, False, detail=f"候选版 {candidate} 已提交过"
                )
            arch_entries = entry.get("arches") or {}
            failures: list[str] = []
            for arch in self.cfg.arches:
                arch_entry = arch_entries.get(arch)
                if not arch_entry or arch_entry.get("status") != CANDIDATE_READY:
                    failures.append(arch)
            if failures:
                return CandidateResult(
                    candidate,
                    False,
                    detail="以下架构尚未生成成功，无法一起提交："
                    + "、".join(failures),
                    generations=[
                        ArchGeneration(
                            arch,
                            False,
                            (arch_entries.get(arch) or {}).get("error")
                            or "未生成",
                        )
                        for arch in failures
                    ],
                )
            # Every architecture reports ready: re-verify the layouts on disk
            # right before publishing so a vanished blob cannot reach the tag.
            for arch in self.cfg.arches:
                source = self.store.candidate_source(candidate, arch)
                if source is None:
                    return CandidateResult(
                        candidate,
                        False,
                        detail=f"{arch} 架构的候选产物目录缺失",
                        generations=[ArchGeneration(arch, False, "产物目录缺失")],
                    )
                report = self.store.verify_candidate_dir(source)
                if not report.ok:
                    return CandidateResult(
                        candidate,
                        False,
                        detail=f"{arch} 架构候选重新核验失败：{report.summary()}",
                        generations=[
                            ArchGeneration(arch, False, report.summary())
                        ],
                    )
            artifacts = self.store.candidate_artifacts_for_publish(candidate)
            try:
                self.store.publish_version(
                    candidate, artifacts, reason="candidate"
                )
            except StoreError as exc:
                return CandidateResult(
                    candidate,
                    False,
                    detail=f"提交发布失败，现行标签保持不变：{exc}",
                    generations=[
                        ArchGeneration(arch, True, "已生成")
                        for arch in self.cfg.arches
                    ],
                )
            # publish_version() rewrote the state itself; re-read it instead
            # of writing back the stale snapshot taken at lock entry.
            state = self.store.read_state()
            state["candidates"][candidate]["committed"] = True
            state["candidates"][candidate]["committedAt"] = utcnow()
            state["candidates"][candidate]["updatedAt"] = utcnow()
            self.store.write_state(state)
        return CandidateResult(
            candidate,
            True,
            generations=[
                ArchGeneration(arch, True, "已提交发布") for arch in self.cfg.arches
            ],
            committed=True,
            detail=f"候选版 {candidate} 已提交并发布到标签 {self.cfg.tag}",
        )

    def retry(self, candidate: str) -> CandidateResult:
        """Regenerate the failed architectures of an uncommitted candidate."""

        with self.store.lock():
            state = self.store.read_state()
            entry = (state.get("candidates") or {}).get(candidate)
            if not entry:
                return CandidateResult(
                    candidate, False, detail=f"候选版 {candidate} 不存在"
                )
            if entry.get("committed"):
                return CandidateResult(
                    candidate, False, detail=f"候选版 {candidate} 已提交过"
                )
            app_version = entry["appVersion"]
            old_base_version = entry["oldBaseVersion"]
            new_base_version = entry["newBaseVersion"]
        generations: list[ArchGeneration] = []
        for arch in self.cfg.arches:
            arch_entry = (entry.get("arches") or {}).get(arch)
            if arch_entry and arch_entry.get("status") == CANDIDATE_READY:
                generations.append(ArchGeneration(arch, True, "已生成，跳过"))
                continue
            generations.append(
                self._generate_arch(
                    candidate,
                    arch,
                    app_version,
                    old_base_version,
                    new_base_version,
                )
            )
        ok = all(g.ok for g in generations)
        with self.store.lock():
            state = self.store.read_state()
            fresh = state["candidates"][candidate]
            fresh["status"] = (
                CANDIDATE_READY
                if all(
                    (a or {}).get("status") == CANDIDATE_READY
                    for a in (fresh.get("arches") or {}).values()
                )
                else CANDIDATE_FAILED
            )
            fresh["updatedAt"] = utcnow()
            self.store.write_state(state)
        return CandidateResult(
            candidate,
            ok,
            generations,
            detail=None if ok else "仍有架构生成失败",
        )

    def delete(self, candidate: str) -> CandidateResult:
        parsed = parse_version(candidate)
        if parsed is None:
            return CandidateResult(candidate, False, detail="候选版号非法")
        candidate = parsed.text
        with self.store.lock():
            state = self.store.read_state()
            entry = (state.get("candidates") or {}).pop(candidate, None)
            if entry is None:
                return CandidateResult(
                    candidate, False, detail=f"候选版 {candidate} 不存在"
                )
            if entry.get("committed"):
                state.setdefault("candidates", {})[candidate] = entry
                return CandidateResult(
                    candidate, False, detail="已提交的候选不能删除"
                )
            self.store.write_state(state)
        for arch in self.cfg.arches:
            self.store.remove_candidate_dir(candidate, arch)
        return CandidateResult(candidate, True, detail=f"候选版 {candidate} 已删除")
