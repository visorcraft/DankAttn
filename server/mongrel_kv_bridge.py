# SPDX-License-Identifier: MIT
"""Fail-closed MongrelKV integration for DankAttn HTTP servers.

Consumes the canonical ``mongrelkv`` package (https://github.com/VisorCraft/MongrelKV)
directly with zero duplicated wire codec or security code.
"""

from __future__ import annotations

import errno
import hashlib
import hmac
import inspect
import json
import os
import re
import stat
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    from mongrelkv import (
        MHSP_LAYER_TYPE_GDN,
        MHSP_LAYER_TYPE_MTP,
        MHSP_LAYER_TYPE_QSA,
        MHSP_PRESENCE_CONV,
        MHSP_PRESENCE_GDN,
        MHSP_PRESENCE_INDEXER,
        MHSP_PRESENCE_KV,
        CascadeStatePage,
        KvQuantKind,
        LoadedMongrelKVPage,
        MongrelKVError,
        MongrelKVIntegrityError,
        MongrelKVPage,
        MongrelKVSecurityError,
        MongrelKVValidationError,
        Qwen4StatePage,
        compute_mongrelkv_cache_key,
        extract_chat_system_prompt,
        load_mongrelkv_page,
        parse_mongrelkv_page,
        parse_mongrelkv_page_metadata,
        verify_blob_digests,
        verify_effective_system_prompt,
        verify_local_model_base_fingerprint,
        verify_page_security,
    )
    from mongrelkv.security import (
        MAX_MANIFEST_BYTES,
        MAX_MONGREL_KV_BLOB_BYTES,
        _normalize_hex_digest,
        _open_confined_parent_dirfd,
        _parse_expected_crc32,
        _read_confined_leaf,
        parse_strict_json_object,
    )
    try:
        from mongrelkv.security import MAX_DECODED_BYTES
    except ImportError:
        MAX_DECODED_BYTES = 4 * 1024 * 1024 * 1024
    try:
        from mongrelkv.security import (
            _MAX_CONFIGURABLE_BYTE_LIMIT as _HARD_MAX_BYTE_LIMIT,
        )
    except ImportError:
        _HARD_MAX_BYTE_LIMIT = 1 << 40
    try:
        from mongrelkv.security import resolve_max_blob_bytes as _resolve_max_blob_bytes
    except ImportError:
        _resolve_max_blob_bytes = None
    try:
        from mongrelkv.security import (
            resolve_max_decoded_bytes as _resolve_max_decoded_bytes,
        )
    except ImportError:
        _resolve_max_decoded_bytes = None
    try:
        from mongrelkv import SCOPE_TO_WIRE_ID, WIRE_ID_TO_SCOPE, is_mla_scope
    except ImportError:
        SCOPE_TO_WIRE_ID = {"generic_global": 8, "generic_mla": 9}
        WIRE_ID_TO_SCOPE = {8: "generic_global", 9: "generic_mla"}
        is_mla_scope = lambda scope: scope == "generic_mla"  # noqa: E731

    HAS_MONGRELKV = True
except ImportError:
    HAS_MONGRELKV = False
    MHSP_LAYER_TYPE_GDN = 1
    MHSP_LAYER_TYPE_MTP = 3
    MHSP_LAYER_TYPE_QSA = 2
    MHSP_PRESENCE_KV = 1
    MHSP_PRESENCE_INDEXER = 2
    MHSP_PRESENCE_GDN = 4
    MHSP_PRESENCE_CONV = 8
    CascadeStatePage = None
    KvQuantKind = None
    LoadedMongrelKVPage = None
    MongrelKVError = ValueError
    MongrelKVIntegrityError = ValueError
    MongrelKVPage = None
    MongrelKVSecurityError = ValueError
    MongrelKVValidationError = ValueError
    Qwen4StatePage = None
    compute_mongrelkv_cache_key = None
    extract_chat_system_prompt = None
    load_mongrelkv_page = None
    parse_mongrelkv_page = None
    parse_mongrelkv_page_metadata = None
    verify_blob_digests = None
    verify_effective_system_prompt = None
    verify_local_model_base_fingerprint = None
    verify_page_security = None
    MAX_MANIFEST_BYTES = 4 * 1024 * 1024
    MAX_MONGREL_KV_BLOB_BYTES = 1024 * 1024 * 1024
    MAX_DECODED_BYTES = 4 * 1024 * 1024 * 1024
    _HARD_MAX_BYTE_LIMIT = 1 << 40
    _resolve_max_blob_bytes = None
    _resolve_max_decoded_bytes = None
    SCOPE_TO_WIRE_ID = {"generic_global": 8, "generic_mla": 9}
    WIRE_ID_TO_SCOPE = {8: "generic_global", 9: "generic_mla"}
    is_mla_scope = lambda scope: scope == "generic_mla"  # noqa: E731
    _normalize_hex_digest = None
    _open_confined_parent_dirfd = None
    _parse_expected_crc32 = None
    _read_confined_leaf = None
    parse_strict_json_object = None


def _parse_bool_env(names: Sequence[str], default: bool = False) -> bool:
    for name in names:
        raw = os.environ.get(name)
        if raw is None or not raw.strip():
            continue
        low = raw.strip().lower()
        if low in ("1", "true", "yes", "on"):
            return True
        if low in ("0", "false", "no", "off"):
            return False
        raise MongrelKVValidationError(
            f"Invalid boolean {name}={raw!r}: expected one of 1/0/true/false/yes/no/on/off"
        )
    return default


def _parse_byte_limit_fallback(
    override: int | None, env_name: str, default: int
) -> int:
    if override is not None:
        if (
            isinstance(override, bool)
            or not isinstance(override, int)
            or override <= 0
            or override > _HARD_MAX_BYTE_LIMIT
        ):
            raise MongrelKVValidationError(
                f"Invalid {env_name} override {override!r}: must be an integer in 1..={_HARD_MAX_BYTE_LIMIT}"
            )
        return override
    raw = os.environ.get(env_name)
    if raw is None or not raw.strip():
        return default
    s = raw.strip()
    if not (s.isascii() and s.isdigit()):
        raise MongrelKVValidationError(
            f"Invalid {env_name}={raw!r}: must be a positive base-10 ASCII integer"
        )
    val = int(s, 10)
    if val <= 0 or val > _HARD_MAX_BYTE_LIMIT:
        raise MongrelKVValidationError(
            f"Invalid {env_name}={val}: must be in 1..={_HARD_MAX_BYTE_LIMIT}"
        )
    return val


def resolve_max_blob_bytes(override: int | None = None) -> int:
    """Resolve effective MongrelKV wire blob ceiling (override > MONGRELKV_MAX_BLOB_BYTES > 1 GiB)."""
    if callable(_resolve_max_blob_bytes):
        return int(_resolve_max_blob_bytes(override))
    return _parse_byte_limit_fallback(
        override, "MONGRELKV_MAX_BLOB_BYTES", int(MAX_MONGREL_KV_BLOB_BYTES)
    )


def resolve_max_decoded_bytes(override: int | None = None) -> int:
    """Resolve effective MongrelKV decoded FP32 ceiling (override > MONGRELKV_MAX_DECODED_BYTES > 4 GiB)."""
    if callable(_resolve_max_decoded_bytes):
        return int(_resolve_max_decoded_bytes(override))
    return _parse_byte_limit_fallback(
        override, "MONGRELKV_MAX_DECODED_BYTES", int(MAX_DECODED_BYTES)
    )


def _format_blob_ceiling_error(
    actual_bytes: int, limit_bytes: int, label: str = "MongrelKV page payload"
) -> str:
    hint = (
        f"exceeds hard maximum {_HARD_MAX_BYTE_LIMIT} bytes"
        if actual_bytes > _HARD_MAX_BYTE_LIMIT
        else f"set MONGRELKV_MAX_BLOB_BYTES to at least {actual_bytes} to override"
    )
    return f"{label} ({actual_bytes} bytes) exceeds {limit_bytes}-byte ceiling ({hint})"


def _format_decoded_ceiling_error(
    actual_bytes: int, limit_bytes: int, label: str = "MongrelKV decoded FP32 size"
) -> str:
    hint = (
        f"exceeds hard maximum {_HARD_MAX_BYTE_LIMIT} bytes"
        if actual_bytes > _HARD_MAX_BYTE_LIMIT
        else f"set MONGRELKV_MAX_DECODED_BYTES to at least {actual_bytes} to override"
    )
    return f"{label} ({actual_bytes} bytes) exceeds {limit_bytes}-byte ceiling ({hint})"


def _compute_mkkv_decoded_bytes_exact(raw_blob: bytes) -> int | None:
    """Compute exact full-page FP32 decoded bytes for an MKKV v1/v2 blob (1 plane for scope_id=9)."""
    if len(raw_blob) < 20 or raw_blob[:4] != b"MKKV":
        return None
    import struct as _st

    version, scope_id, _qb, _gs, n_kv_heads, n_tokens, n_layers, _flags = _st.unpack_from(
        "<HBBHHIHH", raw_blob, 4
    )
    if version not in (1, 2) or n_kv_heads == 0 or n_tokens == 0 or n_layers == 0:
        return None
    desc_size = 22 if version == 1 else 24
    lens_off = 6 if version == 1 else 8
    planes = 1 if scope_id == 9 else 2
    pos = 20
    total = 0
    for _ in range(n_layers):
        if pos + desc_size > len(raw_blob):
            return None
        (hd,) = _st.unpack_from("<H", raw_blob, pos + 2)
        k_len, v_len, ks_len, vs_len = _st.unpack_from("<4I", raw_blob, pos + lens_off)
        pos += desc_size
        payload = k_len + v_len + ks_len + vs_len
        if pos + payload > len(raw_blob) or hd == 0:
            return None
        pos += payload
        total += n_tokens * n_kv_heads * hd * planes * 4
    if pos != len(raw_blob):
        return None
    return total


def _parse_metadata_with_limits(
    raw_blob: bytes,
    *,
    strict_bolt_geometry: bool = False,
    max_blob_bytes: int | None = None,
    max_decoded_bytes: int | None = None,
) -> Any:
    """Call canonical `parse_mongrelkv_page_metadata` forwarding blob & decoded caps."""
    eff_blob = resolve_max_blob_bytes(max_blob_bytes)
    eff_decoded = resolve_max_decoded_bytes(max_decoded_bytes)
    if len(raw_blob) > eff_blob:
        raise MongrelKVValidationError(
            _format_blob_ceiling_error(len(raw_blob), eff_blob, "MongrelKV page blob")
        )
    kwargs: dict[str, Any] = {"strict_bolt_geometry": strict_bolt_geometry}
    forwarded_decoded = False
    try:
        params = inspect.signature(parse_mongrelkv_page_metadata).parameters
        if "max_blob_bytes" in params:
            kwargs["max_blob_bytes"] = eff_blob
        if "max_decoded_bytes" in params:
            kwargs["max_decoded_bytes"] = eff_decoded
            forwarded_decoded = True
    except (TypeError, ValueError):
        pass
    if not forwarded_decoded:
        req_decoded = _compute_mkkv_decoded_bytes_exact(raw_blob)
        if req_decoded is not None and req_decoded > eff_decoded:
            raise MongrelKVValidationError(
                _format_decoded_ceiling_error(req_decoded, eff_decoded, "MKKV decoded FP32 size")
            )
    return parse_mongrelkv_page_metadata(raw_blob, **kwargs)


def _enforce_mkkv_quant_policy(
    page: Any,
    *,
    allow_mla_int4: bool = True,
    allow_mla_int4_fwht: bool | None = None,
    allow_kv_int4_fwht: bool = True,
) -> None:
    """Enforce v1.2.0 MKKV scope_id=9 (generic_mla) and FWHT (4..7) security policy."""
    if MongrelKVPage is None or not isinstance(page, MongrelKVPage) or KvQuantKind is None:
        return
    mla_fwht_quants = tuple(
        getattr(KvQuantKind, name)
        for name in ("MLA_INT4_G32_FWHT", "MLA_INT4_G32_FWHT_B512")
        if hasattr(KvQuantKind, name)
    )
    kv_fwht_quants = tuple(
        getattr(KvQuantKind, name)
        for name in ("K_INT8_V_INT4_G32_FWHT", "K_INT4_V_INT4_G32_FWHT")
        if hasattr(KvQuantKind, name)
    )
    if getattr(page, "scope", "") == "generic_mla":
        eff_allow_fwht = allow_mla_int4 if allow_mla_int4_fwht is None else allow_mla_int4_fwht
        for lv in page.layers:
            if lv.quant == KvQuantKind.INT4_G32 and not allow_mla_int4:
                raise MongrelKVSecurityError(
                    f"MongrelKV generic_mla layer {lv.layer_id} uses int4_g32, "
                    "which is rejected by production MLA policy (allow_mla_int4=False)"
                )
            if lv.quant in mla_fwht_quants and not eff_allow_fwht:
                raise MongrelKVSecurityError(
                    f"MongrelKV generic_mla layer {lv.layer_id} uses {lv.quant.label}, "
                    "which is rejected by MLA INT4 policy (allow_mla_int4_fwht=False)"
                )
    elif not allow_kv_int4_fwht:
        for lv in page.layers:
            if lv.quant in kv_fwht_quants:
                raise MongrelKVSecurityError(
                    f"MongrelKV layer {lv.layer_id} uses {lv.quant.label}, "
                    "which is rejected by KV FWHT policy (allow_kv_int4_fwht=False)"
                )


def inspect_mkkv_wire_metadata(
    wire_bytes: bytes,
    *,
    strict_bolt_geometry: bool = False,
    max_blob_bytes: int | None = None,
    max_decoded_bytes: int | None = None,
    allow_mla_int4: bool = True,
    allow_mla_int4_fwht: bool | None = None,
    allow_kv_int4_fwht: bool = True,
) -> dict[str, Any]:
    """Validate an MKKV v1/v2 payload (including scope_id=8, scope_id=9, and FWHT 4..7) fail-closed."""
    if not HAS_MONGRELKV:
        raise MongrelKVRequestError("MongrelKV requires the 'mongrelkv' Python package")
    try:
        page = _parse_metadata_with_limits(
            wire_bytes,
            strict_bolt_geometry=strict_bolt_geometry,
            max_blob_bytes=max_blob_bytes,
            max_decoded_bytes=max_decoded_bytes,
        )
        if not isinstance(page, MongrelKVPage):
            raise MongrelKVRequestError(
                f"Expected MKKV page, got {type(page).__name__}"
            )
        _enforce_mkkv_quant_policy(
            page,
            allow_mla_int4=allow_mla_int4,
            allow_mla_int4_fwht=allow_mla_int4_fwht,
            allow_kv_int4_fwht=allow_kv_int4_fwht,
        )
    except MongrelKVError as exc:
        raise MongrelKVRequestError(str(exc)) from exc
    return {
        "version": int(page.version),
        "scope": str(page.scope),
        "scope_id": int(SCOPE_TO_WIRE_ID.get(page.scope, -1)),
        "is_mla": bool(is_mla_scope(page.scope)),
        "has_fwht": any(bool(getattr(lv.quant, "is_fwht", False)) for lv in page.layers),
        "n_tokens": int(page.n_tokens),
        "n_kv_heads": int(page.n_kv_heads),
        "layer_ids": tuple(int(lv.layer_id) for lv in page.layers),
        "layer_quants": tuple(str(lv.quant.label) for lv in page.layers),
    }

MONGRELKV_SALT_PREFIX = "mongrelkv:"
STANDARD_SALT_PREFIX = "standard:"
MAX_HMAC_KEY_FILE_BYTES = 4096
_DISABLED_EFFORTS = frozenset({"off", "none"})
_DISABLED_THINKING_MODES = frozenset({"off", "none", "disabled"})

_MONGRELKV_OPTION_KEYS = frozenset(
    {
        "page",
        "page_handle",
        "pos_offset",
        "expected_crc32",
        "expected_sha256",
        "expected_system_prompt_sha256",
        "expected_base_fingerprint",
        "expected_tokenizer_fingerprint",
        "expected_adapter_fingerprint",
        "strict_bolt_geometry",
        "tenant_id",
    }
)
_HANDLE_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
_MAX_RESIDENT_PAGES = 64

_MEDIA_BLOCK_TYPES = frozenset(
    {
        "image",
        "image_url",
        "input_image",
        "video",
        "video_url",
        "input_video",
        "audio",
        "audio_url",
        "input_audio",
        "document",
        "file",
    }
)


class MongrelKVRequestError(ValueError):
    """Fail-closed HTTP 400 validation error for MongrelKV requests."""


@dataclass(frozen=True)
class MongrelKVRequestOptions:
    page: str = ""
    page_handle: str | None = None
    pos_offset: int = 0
    expected_crc32: int | str | None = None
    expected_sha256: str | None = None
    expected_system_prompt_sha256: str | None = None
    expected_base_fingerprint: str | None = None
    expected_tokenizer_fingerprint: str | None = None
    expected_adapter_fingerprint: str | None = None
    strict_bolt_geometry: bool = False
    tenant_id: str | None = None


def load_hmac_key_file(path: str | Path) -> bytes:
    """Load an HMAC verification key from a 0600 regular file with O_NOFOLLOW."""
    key_path = str(path).strip()
    if not key_path:
        raise ValueError("--mongrel-kv-hmac-key-file path must be non-empty")
    flags = os.O_RDONLY
    for flag_name in ("O_NOFOLLOW", "O_NONBLOCK", "O_CLOEXEC"):
        flags |= getattr(os, flag_name, 0)
    try:
        fd = os.open(key_path, flags)
    except OSError as exc:
        raise ValueError(
            f"Failed to open --mongrel-kv-hmac-key-file {key_path!r} safely: {exc}"
        ) from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(
                f"--mongrel-kv-hmac-key-file must be a regular file: {key_path!r}"
            )
        if (st.st_mode & 0o077) != 0:
            raise ValueError(
                f"--mongrel-kv-hmac-key-file {key_path!r} must have owner-only permissions (0600)"
            )
        if st.st_size > MAX_HMAC_KEY_FILE_BYTES:
            raise ValueError(
                f"--mongrel-kv-hmac-key-file {key_path!r} exceeds {MAX_HMAC_KEY_FILE_BYTES} bytes"
            )
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(fd, MAX_HMAC_KEY_FILE_BYTES + 1 - total)
            if not chunk:
                break
            total += len(chunk)
            if total > MAX_HMAC_KEY_FILE_BYTES:
                raise ValueError(
                    f"--mongrel-kv-hmac-key-file {key_path!r} exceeds {MAX_HMAC_KEY_FILE_BYTES} bytes"
                )
            chunks.append(chunk)
    finally:
        os.close(fd)
    key = b"".join(chunks).rstrip(b"\r\n")
    if not key:
        raise ValueError(f"--mongrel-kv-hmac-key-file {key_path!r} is empty")
    return key


@dataclass(frozen=True)
class MongrelKVServerPolicy:
    """Server-wide MongrelKV policy (disabled by default when allowed_dir is empty)."""

    allowed_dir: str = ""
    hmac_key: bytes | None = None
    supported_arch: str = (
        ""  # "qwen4" for build/dankattn; "" fails closed on all others
    )
    pack_dir: str | None = None
    cap: int = 131072
    pack_config: Mapping[str, Any] | None = None
    immutable_page_cache: bool = False
    strict_disk_reverify: bool | None = None
    allow_mla_int4: bool = True
    allow_mla_int4_fwht: bool | None = None
    allow_kv_int4_fwht: bool = True

    @classmethod
    def from_cli(
        cls,
        *,
        allowed_dir: str | None,
        hmac_key: str | bytes | None = None,
        hmac_key_file: str | Path | None = None,
        supported_arch: str,
        pack_dir: str | None = None,
        cap: int = 131072,
        immutable_page_cache: bool = False,
        strict_disk_reverify: bool | None = None,
        allow_mla_int4: bool = True,
        allow_mla_int4_fwht: bool | None = None,
        allow_kv_int4_fwht: bool = True,
    ) -> MongrelKVServerPolicy:
        norm_dir = (allowed_dir or "").strip()
        if norm_dir:
            if not os.path.isdir(norm_dir):
                raise ValueError(
                    f"--enable-mongrel-kv-dir must point to an existing directory: {norm_dir!r}"
                )
            norm_dir = os.path.realpath(norm_dir)
        key_bytes: bytes | None = None
        if isinstance(hmac_key, bytes):
            key_bytes = hmac_key or None
        elif isinstance(hmac_key, str) and hmac_key:
            key_bytes = hmac_key.encode("utf-8")
        key_file_str = str(hmac_key_file).strip() if hmac_key_file is not None else ""
        if key_file_str:
            file_key = load_hmac_key_file(key_file_str)
            if key_bytes is not None and key_bytes != file_key:
                raise ValueError(
                    "--mongrel-kv-hmac-key conflicts with --mongrel-kv-hmac-key-file"
                )
            key_bytes = file_key
        if not norm_dir and key_bytes is not None:
            raise ValueError(
                "--mongrel-kv-hmac-key / --mongrel-kv-hmac-key-file requires --enable-mongrel-kv-dir"
            )
        pack_cfg = _load_pack_config(pack_dir) if pack_dir else None
        return cls(
            allowed_dir=norm_dir,
            hmac_key=key_bytes,
            supported_arch=supported_arch,
            pack_dir=pack_dir,
            cap=int(cap),
            pack_config=pack_cfg,
            immutable_page_cache=bool(immutable_page_cache),
            strict_disk_reverify=strict_disk_reverify,
            allow_mla_int4=bool(allow_mla_int4),
            allow_mla_int4_fwht=allow_mla_int4_fwht,
            allow_kv_int4_fwht=bool(allow_kv_int4_fwht),
        )


@dataclass(frozen=True)
class PreparedMongrelKV:
    """Verified MongrelKV page payload ready to transmit over OPUS FLAG_MONGREL_KV."""

    wire_bytes: bytes
    pos_offset: int
    n_pos: int
    page_sha256: str
    cache_salt: str
    page_ref: str
    tenant_id: str | None = None
    wire_loader: Callable[[], bytes] | None = None
    stat_fast_path_hit: bool = False


def _load_pack_config(pack_dir: str) -> dict[str, Any] | None:
    """Load Qwen4 pack config from manifest.json['config'] (fallback config.json) + ngram.json."""
    base = Path(pack_dir)
    cfg: dict[str, Any] | None = None

    manifest_path = base / "manifest.json"
    if manifest_path.is_file():
        try:
            raw_man = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raw_man = None
        if isinstance(raw_man, dict) and isinstance(raw_man.get("config"), dict):
            cfg = dict(raw_man["config"])

    if cfg is None:
        cfg_path = base / "config.json"
        if cfg_path.is_file():
            try:
                raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                raw_cfg = None
            if isinstance(raw_cfg, dict):
                cfg = dict(raw_cfg)

    if cfg is None:
        return None

    ngram_path = base / "ngram.json"
    ple_ngram = 3
    if ngram_path.is_file():
        try:
            raw_ng = json.loads(ngram_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raw_ng = None
        if isinstance(raw_ng, dict):
            ns = raw_ng.get("ngram_size")
            if isinstance(ns, int) and not isinstance(ns, bool) and ns > 0:
                ple_ngram = ns
    cfg["_pack_ple_ngram"] = ple_ngram
    return cfg


def escape_untrusted_cache_salt(cache_salt: str | None) -> str | None:
    """Escape caller-supplied cache salts starting with the MongrelKV namespace prefix."""
    if cache_salt is None:
        return None
    if cache_salt.startswith(MONGRELKV_SALT_PREFIX):
        return f"{STANDARD_SALT_PREFIX}{cache_salt}"
    return cache_salt


def mongrel_kv_capabilities(policy: MongrelKVServerPolicy | None) -> dict[str, Any]:
    """Return dynamic, truthful MongrelKV capability metadata for GET /props (zero hardcoded layers)."""
    if (
        policy is None
        or not policy.allowed_dir
        or policy.supported_arch != "qwen4"
        or not HAS_MONGRELKV
    ):
        return {
            "supports_mongrel_kv": False,
            "supports_mongrel_kv_hybrid": False,
            "mongrel_kv_format": "",
            "mongrel_kv_attn_layers": [],
            "mongrel_kv_recr_layers": [],
            "mongrel_kv_page_cache": False,
        }
    attn_layers: list[int] = []
    recr_layers: list[int] = []
    cfg = policy.pack_config if isinstance(policy.pack_config, Mapping) else {}
    tcfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), Mapping) else cfg
    raw_lt = tcfg.get("layer_types") if isinstance(tcfg, Mapping) else None
    if isinstance(raw_lt, list):
        for idx, kind in enumerate(raw_lt):
            if str(kind) == "linear_attention":
                recr_layers.append(idx)
            else:
                attn_layers.append(idx)
    has_local_bfp = bool(
        policy.pack_dir
        and (Path(policy.pack_dir) / "mindfall_base_fingerprint.json").exists()
    )
    return {
        "supports_mongrel_kv": True,
        "supports_mongrel_kv_hybrid": True,
        "mongrel_kv_format": "mhsp",
        "mongrel_kv_attn_layers": attn_layers,
        "mongrel_kv_recr_layers": recr_layers,
        "mongrel_kv_page_cache": policy.hmac_key is None and not has_local_bfp,
    }


@dataclass(frozen=True)
class ResidentMongrelKVPage:
    handle: str
    tenant_id: str
    page_format: str
    sha256: str
    crc32: int
    n_pos: int
    wire_bytes: bytes
    envelope: Any = None
    header: Any = None
    layer_types: tuple[tuple[int, int], ...] = ()


class MongrelKVPageStore:
    """Bounded, tenant-isolated in-memory resident page cache for /v1/mongrelkv/pages."""

    def __init__(
        self,
        max_bytes: int | None = None,
        max_pages: int = _MAX_RESIDENT_PAGES,
    ) -> None:
        self._lock = threading.Lock()
        self._max_bytes_override = max_bytes
        self._max_pages = max_pages
        self._total_bytes = 0
        self._pages: dict[tuple[str, str], ResidentMongrelKVPage] = {}

    @property
    def _max_bytes(self) -> int:
        if self._max_bytes_override is not None:
            return int(self._max_bytes_override)
        return resolve_max_blob_bytes()

    def register(
        self,
        wire_bytes: bytes,
        *,
        policy: MongrelKVServerPolicy | None,
        tenant_id: str = "",
        handle: str | None = None,
    ) -> ResidentMongrelKVPage:
        if not HAS_MONGRELKV:
            raise MongrelKVRequestError("MongrelKV requires the 'mongrelkv' Python package")
        if policy is None or not policy.allowed_dir:
            raise MongrelKVRequestError(
                "MongrelKV page cache is disabled; start server with --enable-mongrel-kv-dir"
            )
        if policy.supported_arch != "qwen4":
            raise MongrelKVRequestError(
                f"MongrelKV is not supported on model architecture {policy.supported_arch or 'unknown'!r}"
            )
        has_local_bfp = bool(
            policy.pack_dir
            and (Path(policy.pack_dir) / "mindfall_base_fingerprint.json").exists()
        )
        if policy.hmac_key is not None or has_local_bfp:
            raise MongrelKVRequestError(
                "Resident binary page upload cannot satisfy HMAC/base_fingerprint manifest policy; use disk page_path with authenticated manifest"
            )
        if not isinstance(tenant_id, str) or "\x00" in tenant_id or len(tenant_id) > 256:
            raise MongrelKVRequestError("invalid tenant_id")
        try:
            eff_max_blob = self._max_bytes
            eff_max_decoded = resolve_max_decoded_bytes()
        except MongrelKVError as exc:
            raise MongrelKVRequestError(str(exc)) from exc
        if not wire_bytes:
            raise MongrelKVRequestError("MongrelKV page payload must be non-empty")
        if len(wire_bytes) > eff_max_blob:
            raise MongrelKVRequestError(
                _format_blob_ceiling_error(len(wire_bytes), eff_max_blob)
            )
        try:
            page = _parse_metadata_with_limits(
                wire_bytes,
                max_blob_bytes=eff_max_blob,
                max_decoded_bytes=eff_max_decoded,
            )
            _enforce_mkkv_quant_policy(
                page,
                allow_mla_int4=policy.allow_mla_int4,
                allow_mla_int4_fwht=policy.allow_mla_int4_fwht,
                allow_kv_int4_fwht=policy.allow_kv_int4_fwht,
            )
            sha_hex, crc_val = verify_page_security(wire_bytes, page)
        except MongrelKVError as exc:
            raise MongrelKVRequestError(str(exc)) from exc
        if not isinstance(page, Qwen4StatePage):
            if MongrelKVPage is not None and isinstance(page, MongrelKVPage):
                raise MongrelKVRequestError(
                    f"Unsupported architecture: MongrelKVPage (scope={page.scope!r}) "
                    "pages are not supported on Qwen4 (expected MHSP)"
                )
            raise MongrelKVRequestError(
                f"Unsupported architecture: {type(page).__name__} pages are not supported on Qwen4 (expected MHSP)"
            )
        layer_types_map = _validate_qwen4_pack_geometry(page, policy.pack_config)
        n_pos = int(page.envelope.n_pos)
        if n_pos + 9 > policy.cap:
            raise MongrelKVRequestError(f"MHSP prefix ({n_pos}) exceeds serving context capacity ({policy.cap})")
        if handle is not None:
            if not isinstance(handle, str) or not _HANDLE_RE.match(handle):
                raise MongrelKVRequestError("invalid page handle")
            hid = handle
        else:
            hid = f"mkp_{uuid.uuid4().hex[:24]}"
        entry = ResidentMongrelKVPage(
            handle=hid,
            tenant_id=tenant_id,
            page_format="mhsp",
            sha256=sha_hex,
            crc32=crc_val,
            n_pos=n_pos,
            wire_bytes=bytes(wire_bytes),
            envelope=page.envelope,
            header=page.header,
            layer_types=tuple(sorted(layer_types_map.items())),
        )
        key = (tenant_id, hid)
        with self._lock:
            old = self._pages.get(key)
            delta = len(wire_bytes) - (len(old.wire_bytes) if old else 0)
            if old is None and len(self._pages) >= self._max_pages:
                raise MongrelKVRequestError("resident MongrelKV page cache full (max page count)")
            if self._total_bytes + delta > eff_max_blob:
                raise MongrelKVRequestError("resident MongrelKV page cache full (byte budget)")
            self._pages[key] = entry
            self._total_bytes += delta
        return entry

    def get(self, tenant_id: str, handle: str) -> ResidentMongrelKVPage | None:
        with self._lock:
            return self._pages.get((tenant_id, handle))

    def delete(self, tenant_id: str, handle: str) -> bool:
        with self._lock:
            old = self._pages.pop((tenant_id, handle), None)
            if old is None:
                return False
            self._total_bytes -= len(old.wire_bytes)
            return True


def has_mongrel_kv_fields(body: Any) -> bool:
    """O(1) fast-path check so standard requests incur zero overhead."""
    if not isinstance(body, Mapping):
        return False
    return (
        body.get("mongrel_kv") is not None
        or body.get("mongrel_kv_page") is not None
        or body.get("mongrel_kv_page_handle") is not None
        or body.get("mongrelkv_page_handle") is not None
        or body.get("mongrel_kv_pages") is not None
        or body.get("mongrel_kv_pos_offset") is not None
    )


def reject_unsupported_mongrel_kv_fields(
    body: Any, *, endpoint: str = "/v1/responses"
) -> None:
    """Fail closed when MongrelKV fields are passed to an unsupported endpoint."""
    if has_mongrel_kv_fields(body):
        raise MongrelKVRequestError(
            f"MongrelKV injection is not supported on {endpoint}; "
            "use /v1/chat/completions, /v1/completions, or /v1/messages"
        )


def normalize_mongrel_kv_request(
    body: Mapping[str, Any],
) -> MongrelKVRequestOptions | None:
    """Parse structured and flat MongrelKV request fields, failing closed on errors."""
    if not has_mongrel_kv_fields(body):
        return None
    if body.get("mongrel_kv_pages") is not None:
        raise MongrelKVRequestError(
            "mongrel_kv_pages multi-page composition is not supported; pass a single mongrel_kv.page"
        )
    raw_mk = body.get("mongrel_kv")
    flat_page = body.get("mongrel_kv_page")
    flat_handle = body.get("mongrel_kv_page_handle")
    if flat_handle is None:
        flat_handle = body.get("mongrelkv_page_handle")
    flat_offset = body.get("mongrel_kv_pos_offset")

    if flat_offset is not None and (type(flat_offset) is not int or flat_offset < 0):
        raise MongrelKVRequestError(
            "mongrel_kv_pos_offset must be a non-negative integer"
        )
    if flat_page is not None and (not isinstance(flat_page, str) or not flat_page):
        raise MongrelKVRequestError("mongrel_kv_page must be a non-empty string")
    if flat_handle is not None and (not isinstance(flat_handle, str) or not _HANDLE_RE.match(flat_handle)):
        raise MongrelKVRequestError("mongrel_kv_page_handle must be a valid handle")

    if raw_mk is not None:
        if not isinstance(raw_mk, Mapping):
            raise MongrelKVRequestError("mongrel_kv must be a JSON object")
        unknown = set(raw_mk.keys()) - _MONGRELKV_OPTION_KEYS
        if unknown:
            raise MongrelKVRequestError(
                f"unknown mongrel_kv field(s): {sorted(unknown)}"
            )
        page = raw_mk.get("page")
        handle = raw_mk.get("page_handle")
        if (page is None) == (handle is None):
            raise MongrelKVRequestError("mongrel_kv must specify exactly one of page or page_handle")
        if page is not None and (not isinstance(page, str) or not page):
            raise MongrelKVRequestError("mongrel_kv.page must be a non-empty string")
        if handle is not None and (not isinstance(handle, str) or not _HANDLE_RE.match(handle)):
            raise MongrelKVRequestError("mongrel_kv.page_handle must be a valid handle")
        pos_offset = raw_mk.get("pos_offset", 0)
        if type(pos_offset) is not int or pos_offset < 0:
            raise MongrelKVRequestError(
                "mongrel_kv.pos_offset must be a non-negative integer"
            )
        if flat_page is not None and flat_page != page:
            raise MongrelKVRequestError(
                "mongrel_kv_page conflicts with mongrel_kv.page"
            )
        if flat_handle is not None and flat_handle != handle:
            raise MongrelKVRequestError(
                "mongrel_kv_page_handle conflicts with mongrel_kv.page_handle"
            )
        if flat_offset is not None and flat_offset != pos_offset:
            raise MongrelKVRequestError(
                "mongrel_kv_pos_offset conflicts with mongrel_kv.pos_offset"
            )
        strict_bolt = raw_mk.get("strict_bolt_geometry", False)
        if not isinstance(strict_bolt, bool):
            raise MongrelKVRequestError(
                "mongrel_kv.strict_bolt_geometry must be a boolean"
            )
        exp_crc32 = raw_mk.get("expected_crc32")
        if exp_crc32 is not None and (
            isinstance(exp_crc32, bool) or not isinstance(exp_crc32, (int, str))
        ):
            raise MongrelKVRequestError(
                "mongrel_kv.expected_crc32 must be an integer or hex string"
            )
        for str_key in (
            "expected_sha256",
            "expected_system_prompt_sha256",
            "expected_base_fingerprint",
            "expected_tokenizer_fingerprint",
            "expected_adapter_fingerprint",
        ):
            sval = raw_mk.get(str_key)
            if sval is not None and not isinstance(sval, str):
                raise MongrelKVRequestError(f"mongrel_kv.{str_key} must be a string")
        tenant_id = raw_mk.get("tenant_id")
        if tenant_id is not None:
            if not isinstance(tenant_id, str) or "\x00" in tenant_id or len(tenant_id) > 256:
                raise MongrelKVRequestError("mongrel_kv.tenant_id must be a valid string")
        return MongrelKVRequestOptions(
            page=page or "",
            page_handle=handle,
            pos_offset=pos_offset,
            expected_crc32=exp_crc32,
            expected_sha256=raw_mk.get("expected_sha256"),
            expected_system_prompt_sha256=raw_mk.get("expected_system_prompt_sha256"),
            expected_base_fingerprint=raw_mk.get("expected_base_fingerprint"),
            expected_tokenizer_fingerprint=raw_mk.get("expected_tokenizer_fingerprint"),
            expected_adapter_fingerprint=raw_mk.get("expected_adapter_fingerprint"),
            strict_bolt_geometry=strict_bolt,
            tenant_id=tenant_id,
        )

    if flat_page is not None and flat_handle is not None:
        raise MongrelKVRequestError("specify either mongrel_kv_page or mongrel_kv_page_handle, not both")
    if flat_page is None and flat_handle is None:
        raise MongrelKVRequestError(
            "mongrel_kv_pos_offset requires mongrel_kv, mongrel_kv_page, or mongrel_kv_page_handle"
        )
    flat_tenant = body.get("tenant_id")
    if flat_tenant is not None:
        if not isinstance(flat_tenant, str) or "\x00" in flat_tenant or len(flat_tenant) > 256:
            raise MongrelKVRequestError("tenant_id must be a valid string")
    return MongrelKVRequestOptions(
        page=flat_page or "",
        page_handle=flat_handle,
        pos_offset=0 if flat_offset is None else flat_offset,
        tenant_id=flat_tenant,
    )


def extract_anthropic_system_prompt(system: Any) -> str | None:
    """Strictly extract plain-text Anthropic ``system``; fail closed on non-text blocks."""
    if system is None:
        return None
    if isinstance(system, str):
        return system
    if isinstance(system, list):
        parts: list[str] = []
        for item in system:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, Mapping):
                if item.get("type") != "text" or not isinstance(item.get("text"), str):
                    raise MongrelKVRequestError(
                        "Unsupported non-text or malformed Anthropic system block "
                        "for MongrelKV verification"
                    )
                parts.append(item["text"])
            else:
                raise MongrelKVRequestError(
                    "Malformed Anthropic system block for MongrelKV verification"
                )
        return "\n".join(parts)
    raise MongrelKVRequestError(
        "Unsupported Anthropic system prompt shape for MongrelKV verification"
    )


def _content_contains_media(content: Any) -> bool:
    if content is None or isinstance(content, str):
        return False
    if isinstance(content, Mapping):
        btype = content.get("type")
        if isinstance(btype, str) and btype.lower() in _MEDIA_BLOCK_TYPES:
            return True
        for key in ("image_url", "video_url", "input_audio", "image", "video", "audio"):
            if content.get(key) is not None:
                return True
        nested = content.get("content")
        return _content_contains_media(nested) if nested is not None else False
    if isinstance(content, (list, tuple)):
        return any(_content_contains_media(item) for item in content)
    return False


def messages_contain_multimodal_media(messages: Sequence[Any] | None) -> bool:
    """Return True if any OpenAI or Anthropic message carries multimodal media."""
    if not messages:
        return False
    for msg in messages:
        if not isinstance(msg, Mapping):
            continue
        for key in ("images", "videos", "audios"):
            if msg.get(key):
                return True
        if _content_contains_media(msg.get("content")):
            return True
    return False


def validate_chat_system_messages(messages: Sequence[Any] | None) -> None:
    """Fail closed if any OpenAI system/developer message contains non-text parts."""
    if not messages:
        return
    for msg in messages:
        if not isinstance(msg, Mapping):
            continue
        if msg.get("role") not in ("system", "developer"):
            continue
        content = msg.get("content")
        if content is None or isinstance(content, str):
            continue
        if isinstance(content, list):
            for part in content:
                if isinstance(part, str):
                    continue
                if (
                    not isinstance(part, Mapping)
                    or part.get("type") != "text"
                    or not isinstance(part.get("text"), str)
                ):
                    raise MongrelKVRequestError(
                        "Unsupported non-text system message content block "
                        "for MongrelKV verification"
                    )
        else:
            raise MongrelKVRequestError(
                "Unsupported system message content shape for MongrelKV verification"
            )


def _check_effort_disabled(val: Any, label: str) -> None:
    if val is None:
        return
    if not isinstance(val, str) or val.strip().lower() not in _DISABLED_EFFORTS:
        raise MongrelKVRequestError(
            f"MongrelKV pages require reasoning/thinking disabled (got {label}={val!r})"
        )


def _check_budget_disabled(val: Any, label: str, *, allow_zero: bool = False) -> None:
    if val is None:
        return
    if allow_zero and type(val) is int and val == 0:
        return
    raise MongrelKVRequestError(
        f"MongrelKV pages cannot be combined with {label}={val!r}"
    )


def enforce_chat_thinking_disabled(body: Mapping[str, Any]) -> bool:
    """Fail closed on ANY thinking/reasoning/budget control or malformed chat_template_kwargs.

    Applied across ``/v1/chat/completions``, ``/v1/messages`` (pre-translation),
    and ``/v1/completions`` so no thinking knob can bypass ``enable_thinking=false``.
    """
    req_et = body.get("enable_thinking")
    if req_et is not None and req_et is not False:
        raise MongrelKVRequestError("MongrelKV pages require enable_thinking=false")
    if body.get("preserve_thinking") not in (None, False):
        raise MongrelKVRequestError(
            "MongrelKV pages cannot be combined with preserve_thinking"
        )

    if "chat_template_kwargs" in body and body.get("chat_template_kwargs") is not None:
        ctk = body.get("chat_template_kwargs")
        if not isinstance(ctk, Mapping):
            raise MongrelKVRequestError(
                "chat_template_kwargs must be a JSON object on MongrelKV requests"
            )
        if "enable_thinking" in ctk and ctk.get("enable_thinking") not in (None, False):
            raise MongrelKVRequestError("MongrelKV pages require enable_thinking=false")
        if ctk.get("preserve_thinking") not in (None, False):
            raise MongrelKVRequestError(
                "MongrelKV pages cannot be combined with chat_template_kwargs.preserve_thinking"
            )
        _check_effort_disabled(
            ctk.get("reasoning_effort"), "chat_template_kwargs.reasoning_effort"
        )
        _check_effort_disabled(ctk.get("effort"), "chat_template_kwargs.effort")
        _check_effort_disabled(ctk.get("effort_name"), "chat_template_kwargs.effort_name")
        tm = ctk.get("thinking_mode")
        if (
            tm is not None
            and tm is not False
            and (
                not isinstance(tm, str)
                or tm.strip().lower() not in _DISABLED_THINKING_MODES
            )
        ):
            raise MongrelKVRequestError(
                f"MongrelKV pages require thinking disabled (got chat_template_kwargs.thinking_mode={tm!r})"
            )
        ct_th = ctk.get("thinking")
        if ct_th is not None and ct_th is not False:
            if isinstance(ct_th, Mapping):
                ttype = ct_th.get("type")
                if not isinstance(ttype, str) or ttype.strip().lower() != "disabled":
                    raise MongrelKVRequestError(
                        f"MongrelKV pages require thinking disabled (got chat_template_kwargs.thinking={ct_th!r})"
                    )
                _check_budget_disabled(
                    ct_th.get("budget_tokens"), "chat_template_kwargs.thinking.budget_tokens"
                )
            elif (
                not isinstance(ct_th, str)
                or ct_th.strip().lower() not in _DISABLED_THINKING_MODES
            ):
                raise MongrelKVRequestError(
                    f"MongrelKV pages require thinking disabled (got chat_template_kwargs.thinking={ct_th!r})"
                )
        ct_rsn = ctk.get("reasoning")
        if ct_rsn is not None and ct_rsn is not False:
            if not isinstance(ct_rsn, Mapping) or not ct_rsn:
                raise MongrelKVRequestError(
                    f"MongrelKV pages require reasoning disabled (got chat_template_kwargs.reasoning={ct_rsn!r})"
                )
            if ct_rsn.get("enabled") not in (None, False):
                raise MongrelKVRequestError(
                    "MongrelKV pages require chat_template_kwargs.reasoning.enabled=false"
                )
            _check_effort_disabled(
                ct_rsn.get("effort"), "chat_template_kwargs.reasoning.effort"
            )
            _check_budget_disabled(
                ct_rsn.get("max_tokens"), "chat_template_kwargs.reasoning.max_tokens"
            )
            _check_budget_disabled(
                ct_rsn.get("budget_tokens"), "chat_template_kwargs.reasoning.budget_tokens"
            )
            ct_sum = ct_rsn.get("summary")
            if ct_sum is not None and (
                not isinstance(ct_sum, str) or ct_sum.strip().lower() != "none"
            ):
                raise MongrelKVRequestError(
                    f"MongrelKV pages require chat_template_kwargs.reasoning.summary disabled (got {ct_sum!r})"
                )
        ct_oc = ctk.get("output_config")
        if ct_oc is not None:
            if not isinstance(ct_oc, Mapping):
                raise MongrelKVRequestError(
                    "chat_template_kwargs.output_config must be a JSON object"
                )
            _check_effort_disabled(
                ct_oc.get("effort"), "chat_template_kwargs.output_config.effort"
            )
        for bkey in (
            "thinking_budget",
            "thinking_token_budget",
            "thinking_budget_tokens",
            "max_thinking_tokens",
            "reasoning_max_tokens",
            "reasoning_budget_tokens",
            "budget_tokens",
        ):
            _check_budget_disabled(
                ctk.get(bkey),
                f"chat_template_kwargs.{bkey}",
                allow_zero=(bkey == "thinking_budget"),
            )

    _check_effort_disabled(body.get("reasoning_effort"), "reasoning_effort")
    _check_effort_disabled(body.get("effort"), "effort")
    _check_effort_disabled(body.get("effort_name"), "effort_name")

    thinking = body.get("thinking")
    if thinking is not None and thinking is not False:
        if not isinstance(thinking, Mapping):
            raise MongrelKVRequestError(
                f"MongrelKV pages require thinking disabled (got thinking={thinking!r})"
            )
        ttype = thinking.get("type")
        if not isinstance(ttype, str) or ttype.strip().lower() != "disabled":
            raise MongrelKVRequestError(
                f"MongrelKV pages require thinking disabled (got thinking.type={ttype!r})"
            )
        _check_budget_disabled(thinking.get("budget_tokens"), "thinking.budget_tokens")

    reasoning = body.get("reasoning")
    if reasoning is not None and reasoning is not False:
        if not isinstance(reasoning, Mapping) or not reasoning:
            raise MongrelKVRequestError(
                f"MongrelKV pages require reasoning disabled (got reasoning={reasoning!r})"
            )
        if reasoning.get("enabled") not in (None, False):
            raise MongrelKVRequestError(
                "MongrelKV pages require reasoning.enabled=false"
            )
        _check_effort_disabled(reasoning.get("effort"), "reasoning.effort")
        _check_budget_disabled(reasoning.get("max_tokens"), "reasoning.max_tokens")
        _check_budget_disabled(
            reasoning.get("budget_tokens"), "reasoning.budget_tokens"
        )
        summary = reasoning.get("summary")
        if summary is not None and (not isinstance(summary, str) or summary.strip().lower() != "none"):
            raise MongrelKVRequestError(
                f"MongrelKV pages require reasoning.summary disabled (got {summary!r})"
            )

    output_cfg = body.get("output_config")
    if output_cfg is not None:
        if not isinstance(output_cfg, Mapping):
            raise MongrelKVRequestError("output_config must be a JSON object")
        _check_effort_disabled(output_cfg.get("effort"), "output_config.effort")

    _check_budget_disabled(
        body.get("thinking_budget"), "thinking_budget", allow_zero=True
    )
    for bkey in (
        "thinking_token_budget",
        "thinking_budget_tokens",
        "max_thinking_tokens",
        "reasoning_max_tokens",
        "reasoning_budget_tokens",
        "budget_tokens",
    ):
        _check_budget_disabled(body.get(bkey), bkey)

    return True


def _validate_qwen4_header_and_layers(
    hdr: Any,
    layer_types_map: Mapping[int, int],
    pack_config: Mapping[str, Any] | None,
) -> None:
    """Validate MHSP header and layer map against DankAttn's loaded Qwen4 pack."""
    if len(layer_types_map) != hdr.n_layers:
        raise MongrelKVRequestError(
            f"MHSP page populates {len(layer_types_map)} layers, expected {hdr.n_layers}"
        )

    # DankAttn Qwen4 Metal 4 engine constants (engine/serve.inc:348-350).
    if hdr.gdn_dconv != 4:
        raise MongrelKVRequestError(
            f"MHSP gdn_dconv={hdr.gdn_dconv} mismatches DankAttn Qwen4 engine (expected 4)"
        )
    if hdr.ple_conv_k != 4:
        raise MongrelKVRequestError(
            f"MHSP ple_conv_k={hdr.ple_conv_k} mismatches DankAttn Qwen4 engine (expected 4)"
        )

    if not isinstance(pack_config, Mapping):
        return
    tcfg = (
        pack_config.get("text_config")
        if isinstance(pack_config.get("text_config"), Mapping)
        else pack_config
    )

    # Dense Qwen4 packs have num_experts == None and no PLE layers (engine/model.mm:522).
    if "num_experts" not in tcfg or tcfg.get("num_experts") is None:
        raise MongrelKVRequestError(
            "MHSP requires a MoE Qwen4 pack with PLE support; dense Qwen4 packs are unsupported"
        )

    raw_ple = tcfg.get("ple_layer_ids")
    if not isinstance(raw_ple, list) or len(raw_ple) != 1:
        raise MongrelKVRequestError(
            "Loaded Qwen4 pack must declare a single PLE layer in ple_layer_ids for MHSP hydration"
        )
    pack_ple_idx = int(raw_ple[0]) - 1  # 1-based in manifest.json (engine/model.mm:520)
    if pack_ple_idx != hdr.ple_index:
        raise MongrelKVRequestError(
            f"MHSP ple_index={hdr.ple_index} mismatches loaded Qwen4 pack PLE layer ({pack_ple_idx})"
        )

    pack_ple_ngram = int(pack_config.get("_pack_ple_ngram", 3))
    if hdr.ple_ngram != pack_ple_ngram:
        raise MongrelKVRequestError(
            f"MHSP ple_ngram={hdr.ple_ngram} mismatches loaded Qwen4 pack ({pack_ple_ngram})"
        )

    checks = (
        ("hidden_size", hdr.hidden),
        ("num_hidden_layers", hdr.n_layers),
        ("num_key_value_heads", hdr.n_kv_heads),
        ("head_dim", hdr.head_dim),
        ("vocab_size", hdr.vocab),
        ("hc_count", hdr.hc),
        ("indexer_head_dim", hdr.idx_hd),
        ("indexer_compress_ratio", hdr.idx_kpool),
        ("linear_num_key_heads", hdr.gdn_nk),
        ("linear_num_value_heads", hdr.gdn_nv),
        ("linear_key_head_dim", hdr.gdn_dk),
        ("linear_value_head_dim", hdr.gdn_dv),
        ("linear_conv_kernel_dim", hdr.gdn_dconv),
    )
    for key, expected in checks:
        val = tcfg.get(key)
        if isinstance(val, int) and not isinstance(val, bool) and val != expected:
            raise MongrelKVRequestError(
                f"MHSP {key}={expected} mismatches loaded Qwen4 pack ({val})"
            )

    raw_lt = tcfg.get("layer_types")
    if isinstance(raw_lt, list):
        if len(raw_lt) != hdr.n_layers:
            raise MongrelKVRequestError(
                f"MHSP n_layers={hdr.n_layers} mismatches pack layer_types length ({len(raw_lt)})"
            )
        # Matches engine/model.mm:648: l.attn = ![lt[i] isEqualToString:@"linear_attention"]
        is_attn = [str(x) != "linear_attention" for x in raw_lt]
        pack_qsa = sum(1 for a in is_attn if a)
        pack_gdn = hdr.n_layers - pack_qsa
        if hdr.n_qsa != pack_qsa or hdr.n_gdn != pack_gdn:
            raise MongrelKVRequestError(
                f"MHSP QSA/GDN counts ({hdr.n_qsa}/{hdr.n_gdn}) mismatch loaded Qwen4 pack ({pack_qsa}/{pack_gdn})"
            )
        for lid, ltype in layer_types_map.items():
            if is_attn[lid] and ltype != MHSP_LAYER_TYPE_QSA:
                raise MongrelKVRequestError(
                    f"MHSP layer {lid} is non-QSA, but loaded Qwen4 pack layer {lid} is attention"
                )
            if not is_attn[lid] and ltype != MHSP_LAYER_TYPE_GDN:
                raise MongrelKVRequestError(
                    f"MHSP layer {lid} is non-GDN, but loaded Qwen4 pack layer {lid} is linear_attention"
                )


def _validate_qwen4_pack_geometry(
    page: Any, pack_config: Mapping[str, Any] | None
) -> dict[int, int]:
    """Validate MHSP header, layer completeness, and MoE/PLE/layer_types against Qwen4 pack."""
    hdr = page.header
    decoded = bool(getattr(page, "tensors_decoded", True))
    seen: set[int] = set()
    layer_types_map: dict[int, int] = {}
    for layer in page.layers:
        ltype = layer.row.layer_type
        if ltype == MHSP_LAYER_TYPE_MTP:
            continue
        lid = int(layer.row.layer_id)
        if lid < 0 or lid >= hdr.n_layers or lid in seen:
            raise MongrelKVRequestError(
                f"MHSP layer_id {lid} is out of range or duplicated"
            )
        seen.add(lid)
        layer_types_map[lid] = ltype
        if ltype == MHSP_LAYER_TYPE_QSA:
            if decoded:
                if layer.k_bytes is None or layer.v_bytes is None or layer.indexer is None:
                    raise MongrelKVRequestError(
                        f"MHSP QSA layer {lid} is missing required KV or indexer state"
                    )
            else:
                req_qsa = MHSP_PRESENCE_KV | MHSP_PRESENCE_INDEXER
                if (int(layer.row.presence) & req_qsa) != req_qsa:
                    raise MongrelKVRequestError(
                        f"MHSP QSA layer {lid} is missing required KV or indexer state"
                    )
        elif ltype == MHSP_LAYER_TYPE_GDN:
            if decoded:
                if (
                    layer.gdn is None
                    or layer.gdn.conv_state is None
                    or layer.gdn.state is None
                ):
                    raise MongrelKVRequestError(
                        f"MHSP GDN layer {lid} is missing required conv_state or recurrent state"
                    )
            else:
                req_gdn = MHSP_PRESENCE_CONV | MHSP_PRESENCE_GDN
                if (int(layer.row.presence) & req_gdn) != req_gdn:
                    raise MongrelKVRequestError(
                        f"MHSP GDN layer {lid} is missing required conv_state or recurrent state"
                    )
    _validate_qwen4_header_and_layers(hdr, layer_types_map, pack_config)
    return layer_types_map


def _verify_manifest_temporal_window(
    manifest: Mapping[str, Any] | None, current_unix_ts: int | None
) -> None:
    """Enforce manifest [valid_from_ts, valid_to_ts] validity window (fail-closed)."""
    if current_unix_ts is None:
        return
    if isinstance(current_unix_ts, bool) or not isinstance(current_unix_ts, int):
        raise MongrelKVSecurityError(
            f"current_unix_ts must be an integer, got {current_unix_ts!r}"
        )
    if manifest is None:
        raise MongrelKVSecurityError(
            "Temporal window validation requires a MongrelKV manifest"
        )
    vf = manifest.get("valid_from_ts", 0)
    vt = manifest.get("valid_to_ts", 0)
    if (
        isinstance(vf, bool)
        or isinstance(vt, bool)
        or not isinstance(vf, int)
        or not isinstance(vt, int)
        or current_unix_ts < vf
        or (vt > 0 and current_unix_ts > vt)
    ):
        raise MongrelKVSecurityError(
            f"Manifest validity window [{vf}, {vt}] excludes timestamp {current_unix_ts}"
        )


@dataclass(frozen=True)
class _FileStatIdentity:
    """POSIX stat identity capturing dev, ino, size, mtime_ns, and ctime_ns."""

    dev: int
    ino: int
    size: int
    mtime_ns: int
    ctime_ns: int


@dataclass(frozen=True)
class _BundleStatIdentity:
    """Stat identity across the page blob and optional manifest / .raw sidecars."""

    page: _FileStatIdentity
    manifest: _FileStatIdentity | None = None
    raw_sidecar: _FileStatIdentity | None = None


def _stat_identity_from_stat_result(st: os.stat_result) -> _FileStatIdentity:
    return _FileStatIdentity(
        dev=int(st.st_dev),
        ino=int(st.st_ino),
        size=int(st.st_size),
        mtime_ns=int(st.st_mtime_ns),
        ctime_ns=int(st.st_ctime_ns),
    )


def _stat_confined_leaf_fd(
    parent_fd: int,
    leaf: str,
    max_bytes: int,
    label: str,
    *,
    optional: bool,
    configurable_blob: bool = True,
) -> _FileStatIdentity | None:
    """Stat a regular file inside pinned `parent_fd` with `follow_symlinks=False` (fail closed)."""
    if not leaf or "/" in leaf or "\\" in leaf or "\x00" in leaf or leaf in (".", ".."):
        raise MongrelKVSecurityError(f"Invalid MongrelKV leaf filename: {leaf!r}")
    try:
        st = os.stat(leaf, dir_fd=parent_fd, follow_symlinks=False)
    except FileNotFoundError:
        if optional:
            return None
        raise MongrelKVSecurityError(f"MongrelKV file not found: {label}") from None
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise MongrelKVSecurityError(
                f"Refusing to open symlinked MongrelKV file: {label}"
            ) from exc
        raise MongrelKVSecurityError(f"Cannot stat MongrelKV file {label}: {exc}") from exc
    if stat.S_ISLNK(st.st_mode):
        raise MongrelKVSecurityError(f"Refusing to open symlinked MongrelKV file: {label}")
    if not stat.S_ISREG(st.st_mode):
        raise MongrelKVSecurityError(f"MongrelKV path is not a regular file: {label}")
    if st.st_size > max_bytes:
        if configurable_blob:
            raise MongrelKVValidationError(
                _format_blob_ceiling_error(int(st.st_size), max_bytes, f"MongrelKV file {label!r}")
            )
        raise MongrelKVValidationError(
            f"MongrelKV manifest {label!r} ({int(st.st_size)} bytes) exceeds fixed {max_bytes}-byte manifest ceiling"
        )
    return _stat_identity_from_stat_result(st)


def _read_confined_leaf_with_id(
    parent_fd: int,
    leaf: str,
    max_bytes: int,
    label: str,
    *,
    optional: bool,
    configurable_blob: bool = True,
) -> tuple[bytes | None, _FileStatIdentity | None]:
    """Read a regular file inside pinned `parent_fd` with `O_NOFOLLOW` and fail-closed pre/post `fstat`."""
    if not leaf or "/" in leaf or "\\" in leaf or "\x00" in leaf or leaf in (".", ".."):
        raise MongrelKVSecurityError(f"Invalid MongrelKV leaf filename: {leaf!r}")
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    try:
        fd = os.open(leaf, flags, dir_fd=parent_fd)
    except OSError as exc:
        if exc.errno == errno.ENOENT and optional:
            return None, None
        if exc.errno == errno.ENOENT:
            raise MongrelKVSecurityError(f"MongrelKV file not found: {label}") from exc
        if exc.errno == errno.ELOOP:
            raise MongrelKVSecurityError(
                f"Refusing to open symlinked MongrelKV file: {label}"
            ) from exc
        if exc.errno in (errno.ENXIO, errno.EWOULDBLOCK):
            raise MongrelKVSecurityError(
                f"Refusing to open non-regular MongrelKV file (FIFO/device): {label}"
            ) from exc
        raise MongrelKVSecurityError(f"Cannot open MongrelKV file {label}: {exc}") from exc

    file_id: _FileStatIdentity | None = None
    try:
        st_pre = os.fstat(fd)
        if not stat.S_ISREG(st_pre.st_mode):
            raise MongrelKVSecurityError(f"MongrelKV path is not a regular file: {label}")
        if st_pre.st_size > max_bytes:
            if configurable_blob:
                raise MongrelKVValidationError(
                    _format_blob_ceiling_error(
                        int(st_pre.st_size), max_bytes, f"MongrelKV file {label!r}"
                    )
                )
            raise MongrelKVValidationError(
                f"MongrelKV manifest {label!r} ({int(st_pre.st_size)} bytes) exceeds fixed {max_bytes}-byte manifest ceiling"
            )
        id_pre = _stat_identity_from_stat_result(st_pre)
        with os.fdopen(fd, "rb") as f:
            fd = -1
            data = f.read(max_bytes + 1)
            st_post = os.fstat(f.fileno())
            if not stat.S_ISREG(st_post.st_mode):
                raise MongrelKVSecurityError(
                    f"MongrelKV path ceased to be a regular file during read: {label}"
                )
            id_post = _stat_identity_from_stat_result(st_post)
            if id_pre != id_post or len(data) != id_post.size:
                raise MongrelKVSecurityError(
                    f"MongrelKV file mutated during read (TOCTOU): {label}"
                )
            file_id = id_post
    finally:
        if fd >= 0:
            os.close(fd)
    if len(data) > max_bytes:
        if configurable_blob:
            raise MongrelKVValidationError(
                _format_blob_ceiling_error(len(data), max_bytes, f"MongrelKV file {label!r}")
            )
        raise MongrelKVValidationError(
            f"MongrelKV manifest {label!r} ({len(data)} bytes) exceeds fixed {max_bytes}-byte manifest ceiling"
        )
    return data, file_id


@dataclass(frozen=True)
class _PathMetaEntry:
    """Lightweight stat-verified metadata entry (never retains raw page blobs)."""

    bundle_id: _BundleStatIdentity
    loaded: Any
    canonical_path: str


@dataclass(frozen=True)
class _CachedVerifiedMetadata:
    loaded: Any
    raw_blob: bytes | None = None


class MongrelKVMetadataCache:
    """Bounded TOCTOU-safe stat-verified path-meta cache, digest cache, and opt-in immutable path cache.

    By default (``immutable_page_cache=False``):
    1. When the engine's hydrated cache already holds a page (checked via ``hydrated_key_checker``),
       a confined ``openat`` + ``os.stat(..., follow_symlinks=False)`` verifies ``(dev, ino, size,
       mtime_ns, ctime_ns)`` across the page and sidecars. On match, disk content reads and SHA-256
       hashing are skipped while all per-request pins and temporal validity windows are re-enforced.
       Any stat mismatch immediately evicts the stale entry and falls back to full confined read.
    2. Cold/unhydrated reads execute a confined single-read from disk with pre/post ``fstat``,
       hash the bytes, and only skip re-parsing / re-HMACing when the exact digest matches.
    """

    def __init__(
        self,
        *,
        max_entries: int = 32,
        max_path_meta_entries: int = 256,
        max_immutable_bytes: int = MAX_MONGREL_KV_BLOB_BYTES,
        immutable_page_cache: bool = False,
        strict_disk_reverify: bool | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._max_entries = max(1, int(max_entries))
        self._max_path_meta_entries = max(0, int(max_path_meta_entries))
        self._max_immutable_bytes = max(1, int(max_immutable_bytes))
        self.immutable_page_cache = bool(immutable_page_cache)
        self._strict_disk_reverify_override = strict_disk_reverify
        self._digest_entries: OrderedDict[
            tuple[Any, ...], _CachedVerifiedMetadata
        ] = OrderedDict()
        self._path_meta_entries: OrderedDict[tuple[Any, ...], _PathMetaEntry] = OrderedDict()
        self._path_meta_generation = 0
        self._path_entries: OrderedDict[
            tuple[Any, ...], _CachedVerifiedMetadata
        ] = OrderedDict()
        self._path_bytes = 0
        self.digest_hits = 0
        self.digest_misses = 0
        self.path_hits = 0
        self.stat_fast_path_hits = 0
        self.stat_fast_path_misses = 0
        self.stat_stale_evictions = 0

    @property
    def strict_disk_reverify(self) -> bool:
        if self._strict_disk_reverify_override is not None:
            return bool(self._strict_disk_reverify_override)
        return _parse_bool_env(
            ("MONGRELKV_STRICT_DISK_REVERIFY", "DANKATTN_MONGRELKV_STRICT_DISK_REVERIFY"),
            False,
        )

    @property
    def path_meta_generation(self) -> int:
        with self._lock:
            return self._path_meta_generation

    def get_by_digest(
        self, key: tuple[Any, ...]
    ) -> _CachedVerifiedMetadata | None:
        with self._lock:
            entry = self._digest_entries.get(key)
            if entry is not None:
                self._digest_entries.move_to_end(key)
                self.digest_hits += 1
            else:
                self.digest_misses += 1
            return entry

    def put_by_digest(
        self, key: tuple[Any, ...], loaded: Any
    ) -> None:
        with self._lock:
            self._digest_entries[key] = _CachedVerifiedMetadata(
                loaded=loaded, raw_blob=None
            )
            self._digest_entries.move_to_end(key)
            while len(self._digest_entries) > self._max_entries:
                self._digest_entries.popitem(last=False)

    def get_path_meta(self, key: tuple[Any, ...]) -> _PathMetaEntry | None:
        if self._max_path_meta_entries <= 0:
            return None
        with self._lock:
            entry = self._path_meta_entries.get(key)
            if entry is not None:
                self._path_meta_entries.move_to_end(key)
            return entry

    def delete_path_meta(self, key: tuple[Any, ...]) -> bool:
        with self._lock:
            return self._path_meta_entries.pop(key, None) is not None

    def put_path_meta(
        self, key: tuple[Any, ...], entry: _PathMetaEntry, expected_generation: int
    ) -> bool:
        if self._max_path_meta_entries <= 0:
            return False
        with self._lock:
            if self._path_meta_generation != expected_generation:
                return False
            self._path_meta_entries[key] = entry
            self._path_meta_entries.move_to_end(key)
            while len(self._path_meta_entries) > self._max_path_meta_entries:
                self._path_meta_entries.popitem(last=False)
            return True

    def invalidate_path_meta_cache(self) -> int:
        with self._lock:
            self._path_meta_generation += 1
            self._path_meta_entries.clear()
            return self._path_meta_generation

    def invalidate_path(self, path: str | Path, *, allowed_dir: str | Path | None = None) -> None:
        path_str = str(path)
        candidates = {path_str}
        if allowed_dir is not None:
            try:
                candidates.add(str(Path(allowed_dir).resolve(strict=True) / Path(path_str)))
            except OSError:
                pass
        with self._lock:
            self._path_meta_generation += 1
            for k in [k for k, v in self._path_meta_entries.items() if v.canonical_path in candidates or (k and k[0] in candidates)]:
                self._path_meta_entries.pop(k, None)
            for k in [k for k in self._path_entries.keys() if k and any(c in k[0] for c in candidates)]:
                old = self._path_entries.pop(k, None)
                if old is not None and old.raw_blob is not None:
                    self._path_bytes -= len(old.raw_blob)

    def get_by_path(
        self, key: tuple[Any, ...], *, allow_immutable: bool = False
    ) -> _CachedVerifiedMetadata | None:
        if not (self.immutable_page_cache or allow_immutable):
            return None
        with self._lock:
            entry = self._path_entries.get(key)
            if entry is not None:
                self._path_entries.move_to_end(key)
                self.path_hits += 1
            return entry

    def put_by_path(
        self,
        key: tuple[Any, ...],
        loaded: Any,
        raw_blob: bytes,
        *,
        allow_immutable: bool = False,
    ) -> None:
        if not (self.immutable_page_cache or allow_immutable):
            return
        nbytes = len(raw_blob)
        if nbytes > self._max_immutable_bytes:
            return
        with self._lock:
            old = self._path_entries.pop(key, None)
            if old is not None and old.raw_blob is not None:
                self._path_bytes -= len(old.raw_blob)
            while self._path_entries and (
                len(self._path_entries) >= self._max_entries
                or self._path_bytes + nbytes > self._max_immutable_bytes
            ):
                _, evicted = self._path_entries.popitem(last=False)
                if evicted.raw_blob is not None:
                    self._path_bytes -= len(evicted.raw_blob)
            self._path_entries[key] = _CachedVerifiedMetadata(
                loaded=loaded, raw_blob=raw_blob
            )
            self._path_bytes += nbytes

    def clear(self) -> None:
        with self._lock:
            self._path_meta_generation += 1
            self._digest_entries.clear()
            self._path_meta_entries.clear()
            self._path_entries.clear()
            self._path_bytes = 0


_DEFAULT_METADATA_CACHE = MongrelKVMetadataCache(immutable_page_cache=False)


def get_default_mongrelkv_metadata_cache() -> MongrelKVMetadataCache:
    return _DEFAULT_METADATA_CACHE


def _verify_cached_loaded_expectations(
    loaded: Any,
    opts: MongrelKVRequestOptions,
    *,
    effective_unix_ts: int | None,
) -> None:
    """Re-verify per-request expectations & temporal window on a metadata cache hit."""
    if opts.expected_crc32 is not None or opts.expected_sha256 is not None:
        verify_blob_digests(
            b"",
            expected_sha256=opts.expected_sha256,
            expected_crc32=opts.expected_crc32,
            precomputed_sha256=loaded.sha256,
            precomputed_crc32=loaded.crc32,
        )
    if opts.expected_system_prompt_sha256 is not None:
        want_sys = _normalize_hex_digest(
            opts.expected_system_prompt_sha256, "expected_system_prompt_sha256"
        )
        got_sys = getattr(loaded, "system_prompt_sha256", None)
        if got_sys is None or not hmac.compare_digest(got_sys, want_sys):
            raise MongrelKVSecurityError(
                "MongrelKV manifest system_prompt_sha256 missing or mismatches expected_system_prompt_sha256"
            )
    if opts.expected_base_fingerprint is not None:
        want_bfp = _normalize_hex_digest(
            opts.expected_base_fingerprint, "expected_base_fingerprint"
        )
        got_bfp = getattr(loaded, "base_fingerprint", None)
        if got_bfp is None or not hmac.compare_digest(got_bfp, want_bfp):
            raise MongrelKVSecurityError(
                "MongrelKV manifest base_fingerprint missing or mismatches expected_base_fingerprint"
            )
    if (
        opts.expected_tokenizer_fingerprint is not None
        or opts.expected_adapter_fingerprint is not None
    ):
        env = getattr(loaded.page, "envelope", None)
        if env is None:
            raise MongrelKVSecurityError(
                "Tokenizer/adapter fingerprint check requires a hybrid page envelope"
            )
        env.verify_fingerprints(
            expected_model=None,
            expected_tokenizer=opts.expected_tokenizer_fingerprint,
            expected_adapter=opts.expected_adapter_fingerprint,
        )
    _verify_manifest_temporal_window(loaded.manifest, effective_unix_ts)


def _verify_resident_page_expectations(
    entry: ResidentMongrelKVPage, opts: MongrelKVRequestOptions
) -> None:
    """Verify per-request integrity/fingerprint expectations against cached resident page metadata."""
    if opts.expected_crc32 is not None:
        want_crc = _parse_expected_crc32(opts.expected_crc32)
        if not hmac.compare_digest(f"{entry.crc32:08x}", f"{want_crc:08x}"):
            raise MongrelKVIntegrityError(
                f"MongrelKV CRC32 mismatch: got 0x{entry.crc32:08x}, expected 0x{want_crc:08x}"
            )
    if opts.expected_sha256 is not None:
        want_sha = _normalize_hex_digest(opts.expected_sha256, "expected_sha256")
        if not hmac.compare_digest(entry.sha256, want_sha):
            raise MongrelKVIntegrityError(
                "MongrelKV SHA-256 mismatch against expected_sha256"
            )
    if opts.expected_base_fingerprint is not None:
        raise MongrelKVSecurityError(
            "base_fingerprint verification requires nested manifest.base_fingerprint provenance"
        )
    if (
        opts.expected_tokenizer_fingerprint is not None
        or opts.expected_adapter_fingerprint is not None
    ):
        entry.envelope.verify_fingerprints(
            expected_model=None,
            expected_tokenizer=opts.expected_tokenizer_fingerprint,
            expected_adapter=opts.expected_adapter_fingerprint,
        )


def _load_confined_verified_page_and_raw_bytes(
    page_ref: str,
    *,
    allowed_dir: str,
    opts: MongrelKVRequestOptions,
    hmac_key: bytes | None,
    current_unix_ts: int | None = None,
    metadata_cache: MongrelKVMetadataCache | None = None,
    immutable_page_cache: bool = False,
    hydrated_key_checker: Callable[[str], bool] | None = None,
    strict_disk_reverify: bool | None = None,
    allow_mla_int4: bool = True,
    allow_mla_int4_fwht: bool | None = None,
    allow_kv_int4_fwht: bool = True,
) -> tuple[Any, bytes]:
    """Single-read descriptor-pinned confined load returning (LoadedMongrelKVPage, raw_wire_bytes).

    Uses ``parse_mongrelkv_page_metadata`` (``decode_tensors=False``,
    ``decode_recurrent_states=False``) so Python NEVER performs a 30L CPU FP32 GDN
    decode before handing raw wire bytes to DankAttn's C++ engine, and pairs it with
    a TOCTOU-safe stat-verified hydrated-first fast path, bounded digest cache, and
    opt-in ``immutable_page_cache``.
    """
    cache = metadata_cache if metadata_cache is not None else _DEFAULT_METADATA_CACHE
    eff_max_blob = resolve_max_blob_bytes()
    eff_max_decoded = resolve_max_decoded_bytes()
    eff_strict = (
        bool(strict_disk_reverify)
        if strict_disk_reverify is not None
        else cache.strict_disk_reverify
    )
    hmac_digest = (
        hashlib.sha256(hmac_key).hexdigest() if hmac_key is not None else ""
    )
    use_immutable_path = bool(
        (immutable_page_cache or cache.immutable_page_cache) and not eff_strict
    )
    path_key = (
        f"{allowed_dir}:{page_ref}",
        hmac_digest,
        bool(opts.strict_bolt_geometry),
        eff_max_blob,
        eff_max_decoded,
    )
    if use_immutable_path:
        path_hit = cache.get_by_path(path_key, allow_immutable=True)
        if path_hit is not None and path_hit.raw_blob is not None:
            if len(path_hit.raw_blob) > eff_max_blob:
                raise MongrelKVValidationError(
                    _format_blob_ceiling_error(
                        len(path_hit.raw_blob), eff_max_blob, f"MongrelKV file {page_ref!r}"
                    )
                )
            eff_ts = (
                current_unix_ts
                if current_unix_ts is not None
                else (int(time.time()) if path_hit.loaded.manifest is not None else None)
            )
            _verify_cached_loaded_expectations(
                path_hit.loaded, opts, effective_unix_ts=eff_ts
            )
            _enforce_mkkv_quant_policy(
                path_hit.loaded.page,
                allow_mla_int4=allow_mla_int4,
                allow_mla_int4_fwht=allow_mla_int4_fwht,
                allow_kv_int4_fwht=allow_kv_int4_fwht,
            )
            return path_hit.loaded, path_hit.raw_blob

    if (
        not use_immutable_path
        and not eff_strict
        and hydrated_key_checker is not None
    ):
        stat_parent_fd, stat_leaf, stat_resolved = _open_confined_parent_dirfd(
            allowed_dir, page_ref
        )
        try:
            page_id = _stat_confined_leaf_fd(
                stat_parent_fd, stat_leaf, eff_max_blob, page_ref, optional=False
            )
            assert page_id is not None
            stat_stem = Path(stat_leaf).stem
            raw_sidecar_id = _stat_confined_leaf_fd(
                stat_parent_fd,
                f"{stat_stem}.raw",
                eff_max_blob,
                f"{stat_stem}.raw",
                optional=True,
            )
            manifest_id = _stat_confined_leaf_fd(
                stat_parent_fd,
                f"{stat_stem}.manifest.json",
                MAX_MANIFEST_BYTES,
                f"{stat_stem}.manifest.json",
                optional=True,
                configurable_blob=False,
            )
            if manifest_id is None and f"{stat_leaf}.manifest.json" != f"{stat_stem}.manifest.json":
                manifest_id = _stat_confined_leaf_fd(
                    stat_parent_fd,
                    f"{stat_leaf}.manifest.json",
                    MAX_MANIFEST_BYTES,
                    f"{stat_leaf}.manifest.json",
                    optional=True,
                    configurable_blob=False,
                )
        finally:
            os.close(stat_parent_fd)

        cur_bundle_id = _BundleStatIdentity(
            page=page_id, manifest=manifest_id, raw_sidecar=raw_sidecar_id
        )
        meta_key = (
            str(stat_resolved),
            hmac_digest,
            bool(opts.strict_bolt_geometry),
            eff_max_blob,
            eff_max_decoded,
        )
        cached_meta = cache.get_path_meta(meta_key)
        if cached_meta is not None:
            if cached_meta.bundle_id != cur_bundle_id:
                cache.delete_path_meta(meta_key)
                with cache._lock:
                    cache.stat_stale_evictions += 1
                    cache.stat_fast_path_misses += 1
            elif hydrated_key_checker(cached_meta.loaded.sha256):
                eff_ts = (
                    current_unix_ts
                    if current_unix_ts is not None
                    else (
                        int(time.time())
                        if cached_meta.loaded.manifest is not None
                        else None
                    )
                )
                _verify_cached_loaded_expectations(
                    cached_meta.loaded, opts, effective_unix_ts=eff_ts
                )
                _enforce_mkkv_quant_policy(
                    cached_meta.loaded.page,
                    allow_mla_int4=allow_mla_int4,
                    allow_mla_int4_fwht=allow_mla_int4_fwht,
                    allow_kv_int4_fwht=allow_kv_int4_fwht,
                )
                with cache._lock:
                    cache.stat_fast_path_hits += 1
                return cached_meta.loaded, b""
            else:
                with cache._lock:
                    cache.stat_fast_path_misses += 1
        else:
            with cache._lock:
                cache.stat_fast_path_misses += 1

    meta_gen_before = cache.path_meta_generation
    parent_fd, leaf, resolved = _open_confined_parent_dirfd(allowed_dir, page_ref)
    page_id_read: _FileStatIdentity | None = None
    manifest_id_read: _FileStatIdentity | None = None
    raw_sidecar_id_read: _FileStatIdentity | None = None
    bundle_id_ok = True
    try:
        raw_blob, page_id_read = _read_confined_leaf_with_id(
            parent_fd, leaf, eff_max_blob, page_ref, optional=False
        )
        assert raw_blob is not None
        if page_id_read is None:
            bundle_id_ok = False
        stem = Path(leaf).stem
        raw_sidecar_bytes, raw_sidecar_id_read = _read_confined_leaf_with_id(
            parent_fd,
            f"{stem}.raw",
            eff_max_blob,
            f"{stem}.raw",
            optional=True,
        )
        if raw_sidecar_bytes is not None and raw_sidecar_id_read is None:
            bundle_id_ok = False
        manifest_obj: dict[str, Any] | None = None
        raw_manifest, manifest_id_read = _read_confined_leaf_with_id(
            parent_fd,
            f"{stem}.manifest.json",
            MAX_MANIFEST_BYTES,
            f"{stem}.manifest.json",
            optional=True,
            configurable_blob=False,
        )
        if raw_manifest is not None:
            if manifest_id_read is None:
                bundle_id_ok = False
        elif f"{leaf}.manifest.json" != f"{stem}.manifest.json":
            raw_manifest, manifest_id_read = _read_confined_leaf_with_id(
                parent_fd,
                f"{leaf}.manifest.json",
                MAX_MANIFEST_BYTES,
                f"{leaf}.manifest.json",
                optional=True,
                configurable_blob=False,
            )
            if raw_manifest is not None and manifest_id_read is None:
                bundle_id_ok = False
    finally:
        os.close(parent_fd)

    read_bundle_id = (
        _BundleStatIdentity(
            page=page_id_read,
            manifest=manifest_id_read,
            raw_sidecar=raw_sidecar_id_read,
        )
        if (bundle_id_ok and page_id_read is not None)
        else None
    )

    blob_sha256_pre = hashlib.sha256(raw_blob).hexdigest()
    manifest_sha256 = (
        hashlib.sha256(raw_manifest).hexdigest() if raw_manifest is not None else ""
    )
    sidecar_sha256 = (
        hashlib.sha256(raw_sidecar_bytes).hexdigest()
        if raw_sidecar_bytes is not None
        else ""
    )
    digest_key = (
        blob_sha256_pre,
        manifest_sha256,
        sidecar_sha256,
        hmac_digest,
        bool(opts.strict_bolt_geometry),
        eff_max_blob,
        eff_max_decoded,
    )
    meta_key_store = (
        str(resolved),
        hmac_digest,
        bool(opts.strict_bolt_geometry),
        eff_max_blob,
        eff_max_decoded,
    )

    cached = cache.get_by_digest(digest_key)
    if cached is not None:
        eff_ts = (
            current_unix_ts
            if current_unix_ts is not None
            else (int(time.time()) if cached.loaded.manifest is not None else None)
        )
        _verify_cached_loaded_expectations(
            cached.loaded, opts, effective_unix_ts=eff_ts
        )
        _enforce_mkkv_quant_policy(
            cached.loaded.page,
            allow_mla_int4=allow_mla_int4,
            allow_mla_int4_fwht=allow_mla_int4_fwht,
            allow_kv_int4_fwht=allow_kv_int4_fwht,
        )
        if read_bundle_id is not None and not eff_strict:
            cache.put_path_meta(
                meta_key_store,
                _PathMetaEntry(
                    bundle_id=read_bundle_id,
                    loaded=cached.loaded,
                    canonical_path=str(resolved),
                ),
                meta_gen_before,
            )
        if use_immutable_path:
            cache.put_by_path(path_key, cached.loaded, raw_blob, allow_immutable=True)
        return cached.loaded, raw_blob

    if raw_manifest is not None:
        manifest_obj = parse_strict_json_object(
            raw_manifest, f"{stem}.manifest.json"
        )

    eff_ts = (
        current_unix_ts
        if current_unix_ts is not None
        else (int(time.time()) if manifest_obj is not None else None)
    )
    page = _parse_metadata_with_limits(
        raw_blob,
        strict_bolt_geometry=opts.strict_bolt_geometry,
        max_blob_bytes=eff_max_blob,
        max_decoded_bytes=eff_max_decoded,
    )
    _enforce_mkkv_quant_policy(
        page,
        allow_mla_int4=allow_mla_int4,
        allow_mla_int4_fwht=allow_mla_int4_fwht,
        allow_kv_int4_fwht=allow_kv_int4_fwht,
    )
    blob_sha256, blob_crc32 = verify_page_security(
        raw_blob,
        page,
        manifest=manifest_obj,
        raw_sidecar_bytes=raw_sidecar_bytes,
        expected_crc32=opts.expected_crc32,
        expected_sha256=opts.expected_sha256,
        precomputed_sha256=blob_sha256_pre,
        expected_system_prompt_sha256=opts.expected_system_prompt_sha256,
        expected_base_fingerprint=opts.expected_base_fingerprint,
        expected_tokenizer_fingerprint=opts.expected_tokenizer_fingerprint,
        expected_adapter_fingerprint=opts.expected_adapter_fingerprint,
        hmac_key=hmac_key,
        current_unix_ts=eff_ts,
    )
    loaded = LoadedMongrelKVPage(
        page=page,
        sha256=blob_sha256,
        crc32=blob_crc32,
        nbytes=len(raw_blob),
        manifest=manifest_obj,
        source_path=resolved,
    )
    cache.put_by_digest(digest_key, loaded)
    if read_bundle_id is not None and not eff_strict:
        cache.put_path_meta(
            meta_key_store,
            _PathMetaEntry(
                bundle_id=read_bundle_id,
                loaded=loaded,
                canonical_path=str(resolved),
            ),
            meta_gen_before,
        )
    if use_immutable_path:
        cache.put_by_path(path_key, loaded, raw_blob, allow_immutable=True)
    return loaded, raw_blob


def prepare_mongrel_kv_request(
    body: Mapping[str, Any],
    policy: MongrelKVServerPolicy | None,
    *,
    model_key: str,
    messages: Sequence[Mapping[str, Any]] | None = None,
    anthropic_system: Any = None,
    num_prompt_tokens: int | None = None,
    is_chat: bool = False,
    page_store: MongrelKVPageStore | None = None,
    tenant_header: str | None = None,
    current_unix_ts: int | None = None,
    metadata_cache: MongrelKVMetadataCache | None = None,
    hydrated_key_checker: Callable[[str], bool] | None = None,
    strict_disk_reverify: bool | None = None,
) -> PreparedMongrelKV | None:
    """Validate and load a MongrelKV page for a DankAttn HTTP request (fail-closed)."""
    if not has_mongrel_kv_fields(body):
        return None
    opts = normalize_mongrel_kv_request(body)
    if opts is None:
        return None

    if not HAS_MONGRELKV:
        raise MongrelKVRequestError(
            "MongrelKV support requires the 'mongrelkv' Python package "
            "(https://github.com/VisorCraft/MongrelKV)"
        )
    if policy is None or not policy.allowed_dir:
        raise MongrelKVRequestError(
            "MongrelKV disk page loading is disabled; start server with --enable-mongrel-kv-dir"
        )
    if policy.supported_arch != "qwen4":
        raise MongrelKVRequestError(
            f"MongrelKV is not supported on model architecture {policy.supported_arch or 'unknown'!r}"
        )

    # Enforce thinking/reasoning disabled unconditionally across ALL endpoints
    # (chat, Anthropic messages, and /v1/completions).
    enforce_chat_thinking_disabled(body)

    if is_chat:
        if messages_contain_multimodal_media(messages):
            raise MongrelKVRequestError(
                "MongrelKV injection cannot be combined with multimodal media inputs"
            )
        if anthropic_system is None:
            validate_chat_system_messages(messages)
        if body.get("start_group") is not None:
            raise MongrelKVRequestError(
                "MongrelKV injection cannot be combined with start_group"
            )
        if (
            body.get("prediction") is not None
            or body.get("speculate_buffers") is not None
        ):
            raise MongrelKVRequestError(
                "MongrelKV injection cannot be combined with prediction buffers"
            )

    effective_system_prompt: str | None = None
    if anthropic_system is not None:
        effective_system_prompt = extract_anthropic_system_prompt(anthropic_system)
    elif messages is not None and extract_chat_system_prompt is not None:
        effective_system_prompt = extract_chat_system_prompt(messages)

    effective_tenant = opts.tenant_id or ""
    if tenant_header is not None:
        if not isinstance(tenant_header, str) or "\x00" in tenant_header or len(tenant_header) > 256:
            raise MongrelKVRequestError("invalid X-Tenant-Id header")
        if tenant_header:
            if effective_tenant and effective_tenant != tenant_header:
                raise MongrelKVRequestError("X-Tenant-Id header conflicts with mongrel_kv.tenant_id")
            effective_tenant = tenant_header

    resident_hit: ResidentMongrelKVPage | None = None
    try:
        if opts.page_handle is not None:
            if page_store is None:
                raise MongrelKVRequestError("resident MongrelKV page cache is unavailable")
            if policy.hmac_key is not None or opts.expected_system_prompt_sha256 is not None:
                raise MongrelKVRequestError(
                    "resident page handles cannot satisfy HMAC/system_prompt_sha256 manifest policy"
                )
            entry = page_store.get(effective_tenant, opts.page_handle)
            if entry is None:
                raise MongrelKVRequestError("mongrel_kv page_handle not found for this tenant")
            raw_wire_bytes = entry.wire_bytes
            if entry.envelope is not None and entry.header is not None:
                _verify_resident_page_expectations(entry, opts)
                _verify_manifest_temporal_window(None, current_unix_ts)
                loaded = LoadedMongrelKVPage(
                    page=None,
                    sha256=entry.sha256,
                    crc32=entry.crc32,
                    nbytes=len(raw_wire_bytes),
                    manifest=None,
                    source_path=Path(opts.page_handle),
                )
                resident_hit = entry
            else:
                page = _parse_metadata_with_limits(
                    raw_wire_bytes, strict_bolt_geometry=opts.strict_bolt_geometry
                )
                _enforce_mkkv_quant_policy(
                    page,
                    allow_mla_int4=policy.allow_mla_int4,
                    allow_mla_int4_fwht=policy.allow_mla_int4_fwht,
                    allow_kv_int4_fwht=policy.allow_kv_int4_fwht,
                )
                blob_sha256, blob_crc32 = verify_page_security(
                    raw_wire_bytes,
                    page,
                    expected_crc32=opts.expected_crc32,
                    expected_sha256=opts.expected_sha256,
                    expected_base_fingerprint=opts.expected_base_fingerprint,
                    expected_tokenizer_fingerprint=opts.expected_tokenizer_fingerprint,
                    expected_adapter_fingerprint=opts.expected_adapter_fingerprint,
                    current_unix_ts=current_unix_ts,
                )
                loaded = LoadedMongrelKVPage(
                    page=page,
                    sha256=blob_sha256,
                    crc32=blob_crc32,
                    nbytes=len(raw_wire_bytes),
                    manifest=None,
                    source_path=Path(opts.page_handle),
                )
        else:
            eff_strict_req = (
                strict_disk_reverify
                if strict_disk_reverify is not None
                else policy.strict_disk_reverify
            )
            loaded, raw_wire_bytes = _load_confined_verified_page_and_raw_bytes(
                opts.page,
                allowed_dir=policy.allowed_dir,
                opts=opts,
                hmac_key=policy.hmac_key,
                current_unix_ts=current_unix_ts,
                metadata_cache=metadata_cache,
                immutable_page_cache=policy.immutable_page_cache,
                hydrated_key_checker=hydrated_key_checker,
                strict_disk_reverify=eff_strict_req,
                allow_mla_int4=policy.allow_mla_int4,
                allow_mla_int4_fwht=policy.allow_mla_int4_fwht,
                allow_kv_int4_fwht=policy.allow_kv_int4_fwht,
            )
        has_sys_binding = (
            loaded.system_prompt_sha256 is not None
            or opts.expected_system_prompt_sha256 is not None
        )
        if has_sys_binding:
            if not is_chat:
                raise MongrelKVRequestError(
                    "MongrelKV pages bound to system_prompt_sha256 are unsupported on "
                    "/v1/completions (no system-role boundary); use /v1/chat/completions or /v1/messages"
                )
            verify_effective_system_prompt(loaded, effective_system_prompt)
        verify_local_model_base_fingerprint(
            loaded,
            policy.pack_dir,
            expected_base_fingerprint=opts.expected_base_fingerprint,
        )
    except MongrelKVError as exc:
        raise MongrelKVRequestError(str(exc)) from exc

    if resident_hit is not None:
        if resident_hit.page_format != "mhsp":
            raise MongrelKVRequestError(
                f"Unsupported architecture: {resident_hit.page_format!r} pages are not supported on Qwen4 (expected MHSP)"
            )
        if opts.pos_offset != 0:
            raise MongrelKVRequestError(
                "Non-zero pos_offset is unsupported for MHSP hybrid recurrent-state pages"
            )
        _validate_qwen4_header_and_layers(
            resident_hit.header, dict(resident_hit.layer_types), policy.pack_config
        )
        n_pos = int(resident_hit.n_pos)
    else:
        page = loaded.page
        if isinstance(page, (MongrelKVPage, CascadeStatePage)):
            raise MongrelKVRequestError(
                f"Unsupported architecture: {type(page).__name__} pages are not supported on Qwen4 (expected MHSP)"
            )
        if not isinstance(page, Qwen4StatePage):
            raise MongrelKVRequestError(
                f"Unsupported MongrelKV page type: {type(page).__name__}"
            )
        if opts.pos_offset != 0:
            raise MongrelKVRequestError(
                "Non-zero pos_offset is unsupported for MHSP hybrid recurrent-state pages"
            )
        manifest = getattr(loaded, "manifest", None)
        if isinstance(manifest, Mapping) and manifest.get("captured_token_origin") not in (
            None,
            0,
        ):
            raise MongrelKVRequestError(
                "MHSP hybrid-state manifests require captured_token_origin to be unset or 0"
            )
        _validate_qwen4_pack_geometry(page, policy.pack_config)
        n_pos = int(page.envelope.n_pos)
    if (
        num_prompt_tokens is not None
        and n_pos + int(num_prompt_tokens) + 9 > policy.cap
    ):
        raise MongrelKVRequestError(
            f"MHSP prefix ({n_pos}) + prompt ({num_prompt_tokens}) exceeds serving context capacity ({policy.cap})"
        )

    stat_fast_hit = resident_hit is None and len(raw_wire_bytes) == 0
    wire_loader: Callable[[], bytes] | None = None
    if stat_fast_hit:
        pinned_opts = MongrelKVRequestOptions(
            page=opts.page,
            page_handle=None,
            pos_offset=opts.pos_offset,
            expected_crc32=loaded.crc32,
            expected_sha256=loaded.sha256,
            expected_system_prompt_sha256=opts.expected_system_prompt_sha256,
            expected_base_fingerprint=opts.expected_base_fingerprint,
            expected_tokenizer_fingerprint=opts.expected_tokenizer_fingerprint,
            expected_adapter_fingerprint=opts.expected_adapter_fingerprint,
            strict_bolt_geometry=opts.strict_bolt_geometry,
            tenant_id=opts.tenant_id,
        )

        def _reload_verified_wire() -> bytes:
            _, reloaded_raw = _load_confined_verified_page_and_raw_bytes(
                pinned_opts.page,
                allowed_dir=policy.allowed_dir,
                opts=pinned_opts,
                hmac_key=policy.hmac_key,
                current_unix_ts=current_unix_ts,
                metadata_cache=metadata_cache,
                immutable_page_cache=False,
                hydrated_key_checker=None,
                strict_disk_reverify=True,
                allow_mla_int4=policy.allow_mla_int4,
                allow_mla_int4_fwht=policy.allow_mla_int4_fwht,
                allow_kv_int4_fwht=policy.allow_kv_int4_fwht,
            )
            return reloaded_raw

        wire_loader = _reload_verified_wire

    _, cache_salt = compute_mongrelkv_cache_key(
        model_key=model_key,
        page_sha256=loaded.sha256,
        pos_offset=opts.pos_offset,
        system_prompt_sha256=loaded.system_prompt_sha256,
        base_fingerprint=loaded.base_fingerprint,
        tenant_id=effective_tenant or None,
    )
    return PreparedMongrelKV(
        wire_bytes=raw_wire_bytes,
        pos_offset=opts.pos_offset,
        n_pos=n_pos,
        page_sha256=loaded.sha256,
        cache_salt=cache_salt,
        page_ref=opts.page_handle or opts.page,
        tenant_id=effective_tenant or None,
        wire_loader=wire_loader,
        stat_fast_path_hit=stat_fast_hit,
    )
