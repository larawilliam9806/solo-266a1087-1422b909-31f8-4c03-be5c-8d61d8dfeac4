"""Base-image rebasing: reuse verified application layers on a new base.

For every configured architecture the application image is expected to be a
stack of ``old base layers + application layers``.  A candidate is built by
checking that the old base's layer digests (manifest) and ``diff_ids``
(config) both match the corresponding prefixes of the application image, then
replacing those two prefixes with the new base's data.

Only metadata is produced: the layer blobs already exist in the content
addressed object store and are never copied.  The application layer order and
the runtime configuration kept inside the config document (``config``,
``history``, environment, entrypoint, ...) are preserved verbatim.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .oci import (
    blob_file,
    load_json_bytes,
    parse_digest,
)

MANIFEST_MEDIA_TYPE = "application/vnd.oci.image.manifest.v1+json"


class RebaseError(Exception):
    """A rebase precondition failed.

    ``arch`` is set whenever the failure can be attributed to a specific
    architecture so the UI and the API can mark that architecture only.
    """

    def __init__(self, message: str, arch: str | None = None):
        super().__init__(message)
        self.arch = arch


@dataclass(frozen=True)
class ImageDocs:
    """The manifest/config pair of one single-architecture image."""

    root: Path
    arch: str
    version: str
    manifest_digest: str
    manifest: dict[str, Any]
    config_digest: str
    config: dict[str, Any]
    extra_roots: tuple[Path, ...] = ()

    def blob(self, digest: str) -> Path:
        """Resolve a content-addressed blob in this layout or its fallbacks."""

        primary = blob_file(self.root, digest)
        if primary.is_file():
            return primary
        for root in self.extra_roots:
            candidate = blob_file(root, digest)
            if candidate.is_file():
                return candidate
        return primary

    @property
    def layer_descriptors(self) -> list[dict[str, Any]]:
        layers = self.manifest.get("layers")
        return layers if isinstance(layers, list) else []

    @property
    def diff_ids(self) -> list[str]:
        rootfs = self.config.get("rootfs")
        if not isinstance(rootfs, dict):
            return []
        diff_ids = rootfs.get("diff_ids")
        return diff_ids if isinstance(diff_ids, list) else []


def load_image(
    root: Path,
    manifest_digest: str,
    arch: str,
    version: str,
    extra_roots: tuple[Path, ...] = (),
) -> ImageDocs:
    """Load and minimally validate the manifest/config pair of an image."""

    if parse_digest(manifest_digest) is None:
        raise RebaseError(
            f"版本 {version}（{arch}）的清单摘要非法：{manifest_digest!r}", arch
        )
    try:
        manifest = load_json_bytes(blob_file(root, manifest_digest).read_bytes())
    except (OSError, ValueError) as exc:
        raise RebaseError(
            f"版本 {version}（{arch}）的清单无法读取：{exc}", arch
        ) from exc
    if not isinstance(manifest, dict):
        raise RebaseError(f"版本 {version}（{arch}）的清单不是 JSON 对象", arch)
    config_desc = manifest.get("config")
    if not isinstance(config_desc, dict) or parse_digest(config_desc.get("digest")) is None:
        raise RebaseError(
            f"版本 {version}（{arch}）的清单缺少合法 config 描述符", arch
        )
    config_digest = str(config_desc["digest"])
    try:
        config = load_json_bytes(blob_file(root, config_digest).read_bytes())
    except (OSError, ValueError) as exc:
        raise RebaseError(
            f"版本 {version}（{arch}）的 config 无法读取：{exc}", arch
        ) from exc
    if not isinstance(config, dict):
        raise RebaseError(f"版本 {version}（{arch}）的 config 不是 JSON 对象", arch)
    return ImageDocs(
        root=root,
        arch=arch,
        version=version,
        manifest_digest=manifest_digest,
        manifest=manifest,
        config_digest=config_digest,
        config=config,
        extra_roots=tuple(extra_roots),
    )


def _check_counts(image: ImageDocs) -> None:
    """``rootfs.diff_ids`` count must equal the manifest layer count."""

    layers = image.layer_descriptors
    diff_ids = image.diff_ids
    if not isinstance(image.manifest.get("layers"), list):
        raise RebaseError(
            f"版本 {image.version}（{image.arch}）的清单 layers 不是数组",
            image.arch,
        )
    rootfs = image.config.get("rootfs")
    if not isinstance(rootfs, dict) or not isinstance(rootfs.get("diff_ids"), list):
        raise RebaseError(
            f"版本 {image.version}（{image.arch}）的 config 缺少 rootfs.diff_ids 数组",
            image.arch,
        )
    if rootfs.get("type") != "layers":
        raise RebaseError(
            f"版本 {image.version}（{image.arch}）的 rootfs.type 不是 'layers'",
            image.arch,
        )
    for position, diff_id in enumerate(diff_ids):
        if parse_digest(diff_id) is None:
            raise RebaseError(
                f"版本 {image.version}（{image.arch}）第 {position} 个 diff_id 非法",
                image.arch,
            )
    for position, descriptor in enumerate(layers):
        if not isinstance(descriptor, dict) or parse_digest(descriptor.get("digest")) is None:
            raise RebaseError(
                f"版本 {image.version}（{image.arch}）第 {position} 层描述符非法",
                image.arch,
            )
    if len(layers) != len(diff_ids):
        raise RebaseError(
            f"版本 {image.version}（{image.arch}）层数 {len(layers)} 与 "
            f"rootfs.diff_ids 数量 {len(diff_ids)} 不一致",
            image.arch,
        )
    if not layers:
        raise RebaseError(
            f"版本 {image.version}（{image.arch}）没有任何镜像层", image.arch
        )


def _layer_key(descriptor: dict[str, Any]) -> tuple[str, Any, Any]:
    return (
        str(descriptor.get("digest")),
        descriptor.get("size"),
        descriptor.get("mediaType"),
    )


@dataclass(frozen=True)
class RebasedImage:
    arch: str
    manifest: dict[str, Any]
    config: dict[str, Any]
    base_layer_count: int
    kept_app_layer_count: int
    matched_layer_digests: tuple[str, ...]
    matched_diff_ids: tuple[str, ...]
    required_blobs: tuple[str, ...]


def rebase_arch(
    app: ImageDocs,
    old_base: ImageDocs,
    new_base: ImageDocs,
) -> RebasedImage:
    """Validate one architecture and produce the rebased manifest/config.

    Raises :class:`RebaseError` (with ``arch`` set) when any precondition
    fails.  The input documents are never mutated.
    """

    arch = app.arch
    for image in (app, old_base, new_base):
        _check_counts(image)

    base_count = len(old_base.layer_descriptors)
    if len(app.layer_descriptors) < base_count:
        raise RebaseError(
            f"应用版 {app.version}（{arch}）只有 {len(app.layer_descriptors)} 层，"
            f"少于旧基础版 {old_base.version} 的 {base_count} 层，无法替换前缀",
            arch,
        )

    # 1) Manifest layer descriptors of the old base must equal the app's
    #    leading layers (digest, size and media type all compared).
    app_layer_prefix = app.layer_descriptors[:base_count]
    for position, (expected, actual) in enumerate(
        zip(old_base.layer_descriptors, app_layer_prefix)
    ):
        if _layer_key(expected) != _layer_key(actual):
            raise RebaseError(
                f"{arch} 第 {position} 层摘要与旧基础版 {old_base.version} 前缀不吻合："
                f"应用版 {actual.get('digest')} ≠ 旧基础版 {expected.get('digest')}",
                arch,
            )

    # 2) The config diff_ids prefix must match in the same way.
    app_diff_prefix = app.diff_ids[:base_count]
    old_diff_ids = old_base.diff_ids
    for position, (expected, actual) in enumerate(zip(old_diff_ids, app_diff_prefix)):
        if expected != actual:
            raise RebaseError(
                f"{arch} 第 {position} 个 diff_id 与旧基础版 {old_base.version} "
                f"前缀不吻合：应用版 {actual} ≠ 旧基础版 {expected}",
                arch,
            )

    # 3) The new base must itself be internally consistent before its
    #    prefixes are grafted in.
    new_count = len(new_base.layer_descriptors)
    if new_count != len(new_base.diff_ids):
        raise RebaseError(
            f"新基础版 {new_base.version}（{arch}）层数 {new_count} 与 "
            f"diff_ids 数量 {len(new_base.diff_ids)} 不一致",
            arch,
        )

    kept_layers = app.layer_descriptors[base_count:]
    kept_diff_ids = app.diff_ids[base_count:]

    # Deep copies keep the stored originals untouched.  Application layer
    # order, manifest annotations and the whole runtime config document are
    # preserved; only the two base prefixes are exchanged.
    new_manifest = copy.deepcopy(app.manifest)
    new_manifest["layers"] = copy.deepcopy(new_base.layer_descriptors) + [
        copy.deepcopy(layer) for layer in kept_layers
    ]
    new_config = copy.deepcopy(app.config)
    new_config.setdefault("rootfs", {})["diff_ids"] = list(new_base.diff_ids) + list(
        kept_diff_ids
    )

    required: list[str] = []

    def remember(digest: Any) -> None:
        if parse_digest(digest) is None:
            raise RebaseError(f"{arch} 候选引用了非法摘要 {digest!r}", arch)
        if digest not in required:
            required.append(str(digest))

    for descriptor in new_manifest["layers"]:
        remember(descriptor["digest"])
    return RebasedImage(
        arch=arch,
        manifest=new_manifest,
        config=new_config,
        base_layer_count=new_count,
        kept_app_layer_count=len(kept_layers),
        matched_layer_digests=tuple(str(d["digest"]) for d in app_layer_prefix),
        matched_diff_ids=tuple(app_diff_prefix),
        required_blobs=tuple(required),
    )
