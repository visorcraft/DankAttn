"""Host Python test suite for DankAttn's MongrelKV integration (no GPU / no Metal required).

Covers:
1. Direct consumption of canonical ``mongrelkv`` package (zero duplicated wire codec,
   zero shadowing by ``server/``, and official conformance suite).
2. Binary OPUS ``FLAG_MONGREL_KV`` framing in ``EngineProc._pack`` / ``_submit``
   cross-checked against ``engine/core/proto.h``, plus crash-resume opt-out.
3. CLI ``--enable-mongrel-kv-dir`` / ``--mongrel-kv-hmac-key`` defaults & validation.
4. End-to-end FastAPI ``TestClient`` against the real ``dankattn_server.app`` across
   ``/v1/chat/completions``, ``/v1/completions``, ``/v1/messages``, ``/v1/responses``,
   ``/v1/infill``, ``/v1/parallel``, ``/v1/minds/solve``, and ``/v1/native/{tool}``,
   plus adversarial HTTP 400 checks (disabled by default, traversal, intra-dir &
   intermediate symlinks, POSIX FIFO, wrong HMAC, corrupt payload, ``system_prompt_sha256``
   mismatch incl. ``/v1/completions`` bypass & non-text OpenAI/Anthropic system blocks,
   ``mindfall_base_fingerprint.json`` mismatch, thinking/reasoning opt-ins, multimodal
   media, ``n > 1``, ``start_group``, ``prediction``, ``MKKV``/``CHSP`` unsupported arch,
   ``pos_offset > 0``, ``captured_token_origin > 0``, and ``prompt_cache_key`` escaping).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

REPO_ROOT = Path(__file__).resolve().parent.parent
SERVER_DIR = REPO_ROOT / "server"
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

import engine_frontend as ef
import mongrel_kv_bridge as mk_bridge
import mongrelkv as canonical_mk
from mongrelkv import (
    BASE_FINGERPRINT_FILENAME,
    BASE_FINGERPRINT_SCHEMA_V2,
    HYBRID_ENVELOPE_BYTES,
    MHSP_INDEXER_RING_ENTRIES,
    MHSP_LAYER_TYPE_GDN,
    MHSP_LAYER_TYPE_QSA,
    MHSP_MAGIC,
    MHSP_PRESENCE_CONV,
    MHSP_PRESENCE_GDN,
    MHSP_PRESENCE_INDEXER,
    MHSP_PRESENCE_KV,
    HybridEnvelope,
    HybridRecurrentQuant,
    KvQuantKind,
    Qwen4GdnState,
    Qwen4Header,
    Qwen4IndexerState,
    Qwen4KvType,
    Qwen4LayerRow,
    Qwen4LayerState,
    Qwen4StatePage,
    compute_combined_page_checksum,
    compute_crc32,
    compute_sha256_hex,
    compute_system_prompt_sha256,
    encode_mhsp,
    encode_mkkv_v1,
    run_conformance_suite,
    sign_manifest_hmac,
)


def _resolve_conformance_dir() -> Path | None:
    env = os.environ.get("MONGRELKV_CONFORMANCE_DIR")
    if env:
        p = Path(env)
        if p.is_dir():
            return p
    for candidate in (
        REPO_ROOT.parent / "mongrelkv" / "conformance",
        REPO_ROOT / "third_party" / "mongrelkv" / "conformance",
    ):
        if candidate.is_dir():
            return candidate
    return None


def _build_qwen4_mhsp_blob(
    *,
    n_pos: int = 8,
    quant: HybridRecurrentQuant = HybridRecurrentQuant.INT8_G32,
    hidden: int = 16,
    hc: int = 2,
    n_kv_heads: int = 2,
    head_dim: int = 64,
    idx_hd: int = 16,
    idx_kpool: int = 4,
    gdn_nk: int = 2,
    gdn_nv: int = 4,
    gdn_dk: int = 8,
    gdn_dv: int = 8,
    gdn_dconv: int = 4,
    ple_conv_k: int = 4,
    ple_ngram: int = 3,
    vocab: int = 1024,
) -> bytes:
    toks = np.asarray([10 + i for i in range(n_pos)], dtype=np.int32)
    tok_sha = hashlib.sha256(toks.astype("<i4").tobytes()).digest()
    n_pool = n_pos // idx_kpool
    gdn_c = 2 * gdn_nk * gdn_dk + gdn_nv * gdn_dv
    k_f16 = np.linspace(
        -0.5, 0.5, n_pos * n_kv_heads * head_dim, dtype=np.float16
    ).tobytes()
    v_f16 = np.linspace(
        0.5, -0.5, n_pos * n_kv_heads * head_dim, dtype=np.float16
    ).tobytes()

    layers = (
        Qwen4LayerState(
            row=Qwen4LayerRow(
                layer_id=0,
                layer_type=MHSP_LAYER_TYPE_GDN,
                presence=MHSP_PRESENCE_CONV | MHSP_PRESENCE_GDN,
                pool_stride=idx_kpool,
                n_pool=n_pool,
            ),
            gdn=Qwen4GdnState(
                conv_state=np.zeros((gdn_dconv - 1, gdn_c), dtype=np.float32),
                state=np.full((gdn_nv, gdn_dv, gdn_dk), 0.125, dtype=np.float32),
            ),
        ),
        Qwen4LayerState(
            row=Qwen4LayerRow(
                layer_id=1,
                layer_type=MHSP_LAYER_TYPE_QSA,
                presence=MHSP_PRESENCE_KV | MHSP_PRESENCE_INDEXER,
                pool_stride=idx_kpool,
                n_pool=n_pool,
            ),
            k_bytes=k_f16,
            v_bytes=v_f16,
            indexer=Qwen4IndexerState(
                ring=np.zeros((MHSP_INDEXER_RING_ENTRIES, idx_hd), dtype=np.float32),
                pooled_keys=np.zeros((n_pool, idx_hd), dtype=np.float32),
            ),
        ),
    )
    hdr = Qwen4Header(
        hidden=hidden,
        n_layers=2,
        n_qsa=1,
        n_gdn=1,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        idx_hd=idx_hd,
        idx_kpool=idx_kpool,
        ple_index=0,
        hc=hc,
        gdn_nk=gdn_nk,
        gdn_nv=gdn_nv,
        gdn_dk=gdn_dk,
        gdn_dv=gdn_dv,
        gdn_dconv=gdn_dconv,
        ple_conv_k=ple_conv_k,
        ple_ngram=ple_ngram,
        vocab=vocab,
        kv_type=Qwen4KvType.F16,
        has_mtp=0,
    )
    page = Qwen4StatePage(
        envelope=HybridEnvelope(
            magic=MHSP_MAGIC,
            version=1,
            flags=0,
            header_bytes=HYBRID_ENVELOPE_BYTES + 76,
            payload_bytes=0,
            n_pos=n_pos,
            tmax=256,
            model_fingerprint=b"\x11" * 32,
            tokenizer_fingerprint=b"\x22" * 32,
            adapter_fingerprint=b"\x33" * 32,
            prefix_token_sha256=tok_sha,
        ),
        header=hdr,
        layers=layers,
        ple_conv=np.zeros((ple_conv_k - 1, ple_ngram, hc, hidden), dtype=np.float32),
        tok_hist=toks,
        last_h_nextn=np.zeros((hc, hidden), dtype=np.float32),
    )
    return encode_mhsp(page, quant=quant)


def _create_synthetic_qwen4_pack(
    pack_dir: Path,
    vo_sha: str,
    *,
    dense: bool = False,
    ple_layer_ids: list[int] | None = None,
    layer_types: list[str] | None = None,
    ple_ngram: int = 3,
) -> None:
    """Create a real DankAttn manifest.json['config']-only Qwen4 pack (NO config.json)."""
    pack_dir.mkdir(parents=True, exist_ok=True)
    vocab = {
        "<unk>": 0,
        "<|im_end|>": 1,
        "<|endoftext|>": 2,
        "<think>": 3,
        "</think>": 4,
        "<tool_call>": 5,
        "</tool_call>": 6,
        "system": 7,
        "user": 8,
        "assistant": 9,
        "hello": 10,
        "world": 11,
        "ok": 12,
        "question": 13,
        "answer": 14,
        "You": 15,
        "are": 16,
        "helpful.": 17,
        "Part": 18,
        "A": 19,
        "B": 20,
    }
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = Whitespace()
    tok.save(str(pack_dir / "tokenizer.json"))
    cfg: dict[str, Any] = {
        "hidden_size": 16,
        "num_hidden_layers": 2,
        "num_key_value_heads": 2,
        "head_dim": 64,
        "vocab_size": 1024,
        "hc_count": 2,
        "indexer_head_dim": 16,
        "indexer_compress_ratio": 4,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 8,
        "linear_value_head_dim": 8,
        "linear_conv_kernel_dim": 4,
        "layer_types": (
            layer_types
            if layer_types is not None
            else ["linear_attention", "full_attention"]
        ),
    }
    if not dense:
        cfg["num_experts"] = 8
        cfg["ple_layer_ids"] = [1] if ple_layer_ids is None else ple_layer_ids
    (pack_dir / "manifest.json").write_text(
        json.dumps({"source": {"repo": "Qwen/Qwen4-35B-A3B"}, "config": cfg}),
        encoding="utf-8",
    )
    if not dense:
        (pack_dir / "ngram.json").write_text(
            json.dumps({"ngram_size": ple_ngram}), encoding="utf-8"
        )
    # Template that enters <think> unless enable_thinking is False so tests prove
    # MongrelKV forces enable_thinking=False before template rendering!
    (pack_dir / "chat_template.jinja").write_text(
        "{% for m in messages %}{{ m.role }} {{ m.content }} {% endfor %}"
        "{% if enable_thinking is not defined or enable_thinking %}<think>{% endif %}",
        encoding="utf-8",
    )
    (pack_dir / BASE_FINGERPRINT_FILENAME).write_text(
        json.dumps(
            {
                "schema": BASE_FINGERPRINT_SCHEMA_V2,
                "vo_basis_sha256": vo_sha,
                "is_oscar_rv_folded": True,
            }
        ),
        encoding="utf-8",
    )


class _RecordingEngine:
    """Minimal fake EngineProc recording submitted kwargs & emitting one token + END."""

    think_end = 4

    def __init__(self) -> None:
        self.default_stops = [1, 2]
        self.think_force = [4]
        self.calls: list[dict[str, Any]] = []
        self._rid = 0

    def ensure_awake(self) -> None:
        return None

    def metered(self, cb: Any) -> Any:
        return cb

    def cancel(self, _rid: int) -> None:
        return None

    async def submit_async(
        self,
        ids: list[int],
        max_new: int,
        spec: bool,
        temp: float,
        top_p: float,
        top_k: int,
        seed: int,
        cb: Any,
        **kw: Any,
    ) -> int:
        self._rid += 1
        self.calls.append(
            {
                "rid": self._rid,
                "ids": list(ids),
                "max_new": max_new,
                "spec": spec,
                "temp": temp,
                "top_p": top_p,
                "top_k": top_k,
                "seed": seed,
                **kw,
            }
        )
        cb(12)  # "ok"
        cb(
            {
                "reused": 0,
                "prompt": len(ids),
                "generated": 1,
                "rounds": 0,
                "accepted": 0,
                "length": False,
                "prefill_ms": 1.0,
                "wall_ms": 2.0,
            }
        )
        return self._rid


class TestDankAttnMongrelKV(unittest.TestCase):
    def test_canonical_package_consumption_and_conformance(self) -> None:
        self.assertTrue(mk_bridge.HAS_MONGRELKV)
        self.assertIs(mk_bridge.load_mongrelkv_page, canonical_mk.load_mongrelkv_page)
        self.assertIs(mk_bridge.parse_mongrelkv_page, canonical_mk.parse_mongrelkv_page)
        self.assertIs(mk_bridge.verify_page_security, canonical_mk.verify_page_security)
        self.assertEqual(
            mk_bridge.escape_untrusted_cache_salt("mongrelkv:spoof"),
            "standard:mongrelkv:spoof",
        )
        self.assertEqual(
            mk_bridge.escape_untrusted_cache_salt("normal-key"), "normal-key"
        )

        conf_dir = _resolve_conformance_dir()
        if conf_dir is None:
            self.skipTest("conformance directory not present")
        report = run_conformance_suite(conf_dir)
        failed = [r for r in report.results if not r.passed]
        self.assertEqual(failed, [], f"Conformance failures: {failed}")
        self.assertGreaterEqual(len(report.results), 45)

    def test_cli_security_args_and_policy_validation(self) -> None:
        ap = argparse.ArgumentParser()
        ef.add_security_args(ap)
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("DANKATTN_MONGREL_KV_DIR", None)
            os.environ.pop("DANKATTN_MONGREL_KV_HMAC_KEY", None)
            ns_default = ap.parse_args([])
        self.assertEqual(ns_default.enable_mongrel_kv_dir, "")
        self.assertEqual(ns_default.mongrel_kv_hmac_key, "")

        with tempfile.TemporaryDirectory() as td:
            ns = ap.parse_args(
                ["--enable-mongrel-kv-dir", td, "--mongrel-kv-hmac-key", "secret-k"]
            )
            pol = mk_bridge.MongrelKVServerPolicy.from_cli(
                allowed_dir=ns.enable_mongrel_kv_dir,
                hmac_key=ns.mongrel_kv_hmac_key,
                supported_arch="qwen4",
            )
            self.assertEqual(pol.allowed_dir, td)
            self.assertEqual(pol.hmac_key, b"secret-k")

        with self.assertRaises(ValueError):
            mk_bridge.MongrelKVServerPolicy.from_cli(
                allowed_dir="/nonexistent/mongrelkv/dir",
                hmac_key=None,
                supported_arch="qwen4",
            )

    def test_engine_proc_opus_flag_mongrel_kv_packing_and_no_resume(self) -> None:
        with patch.object(ef.EngineProc, "_supervise", return_value=None):
            proc = ef.EngineProc(["/bin/false"], default_stops=[1, 2])
        wire = b"MHSP_TEST_PAYLOAD_1234"
        pkt = proc._pack(
            rid=7,
            ids=[10, 11],
            max_new=16,
            flags=ef.FLAG_MONGREL_KV,
            stops=[1, 2],
            temp=0.0,
            top_p=1.0,
            top_k=0,
            seed=42,
            group=None,
            fpr_suffixes=None,
            think_budget=0,
            min_p=None,
            vision_imgs=None,
            top_logprobs=None,
            mongrel_kv=(0, wire),
        )
        # Verify exact binary match with engine/core/proto.h OPUS + FLAG_MONGREL_KV tail!
        magic, rid, n_ids = struct.unpack_from("<III", pkt, 0)
        self.assertEqual(magic, 0x5355504F)
        self.assertEqual(rid, 7)
        self.assertEqual(n_ids, 2)
        off = 12 + 4 * n_ids
        max_new, flags, n_stops = struct.unpack_from("<III", pkt, off)
        self.assertEqual(max_new, 16)
        self.assertEqual(flags, ef.FLAG_MONGREL_KV)
        self.assertEqual(flags & 1, 0)  # speculation MUST be off
        off += 12 + 4 * n_stops
        off += 20  # temp(f), top_p(f), top_k(I), seed(Q)
        pos_offset, plen = struct.unpack_from("<II", pkt, off)
        self.assertEqual(pos_offset, 0)
        self.assertEqual(plen, len(wire))
        self.assertEqual(pkt[off + 8 :], wire)

        # Verify _submit skips self.reqs crash-resume entry and forces spec=False!
        written: list[bytes] = []

        class _FakeStdin:
            def write(self, b: bytes) -> None:
                written.append(b)

            def flush(self) -> None:
                return None

        proc.engine = type("P", (), {"stdin": _FakeStdin(), "poll": lambda _s: None})()
        proc.state["state"] = "up"
        with patch.object(proc, "ensure_awake", return_value=None):
            rid_sent = proc._submit(
                [10, 11],
                16,
                True,  # even if caller passed spec=True, mongrel_kv forces spec=False!
                0.0,
                1.0,
                0,
                42,
                lambda _x: None,
                mongrel_kv=(0, wire),
            )
        self.assertNotIn(rid_sent, proc.reqs)
        sent_bytes = b"".join(written)
        _, sent_flags, _ = struct.unpack_from("<III", sent_bytes, 12 + 8)
        self.assertEqual(sent_flags & ef.FLAG_MONGREL_KV, ef.FLAG_MONGREL_KV)
        self.assertEqual(sent_flags & 1, 0)

    def test_dankattn_server_live_routes_and_security_invariants(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pack_dir = root / "pack"
            page_dir = root / "pages"
            outside_dir = root / "outside"
            page_dir.mkdir()
            outside_dir.mkdir()

            good_vo = hashlib.sha256(b"dankattn-qwen4-vo-good").hexdigest()
            bad_vo = hashlib.sha256(b"dankattn-qwen4-vo-bad").hexdigest()
            hmac_key = b"dankattn-test-hmac-key"
            _create_synthetic_qwen4_pack(pack_dir, good_vo)

            mhsp_v2 = _build_qwen4_mhsp_blob(
                n_pos=8, quant=HybridRecurrentQuant.INT8_G32
            )
            mhsp_v1 = _build_qwen4_mhsp_blob(n_pos=8, quant=HybridRecurrentQuant.FP32)
            mkkv_blob = encode_mkkv_v1(
                scope="donor_23_only",
                n_tokens=2,
                layers_kv={
                    23: (
                        np.zeros((2, 2, 64), dtype=np.float32),
                        np.zeros((2, 2, 64), dtype=np.float32),
                    )
                },
                quant=KvQuantKind.BF16,
            )

            sys_prompt = "You are helpful."
            sys_sha = compute_system_prompt_sha256(sys_prompt)
            raw_doc = b"dankattn canonical source text"
            good_bfp = {
                "schema": BASE_FINGERPRINT_SCHEMA_V2,
                "vo_basis_sha256": good_vo,
                "is_oscar_rv_folded": True,
            }
            bad_bfp = {
                "schema": BASE_FINGERPRINT_SCHEMA_V2,
                "vo_basis_sha256": bad_vo,
                "is_oscar_rv_folded": True,
            }

            def write_bundle(
                stem: str, ext: str, blob: bytes, extra: dict[str, Any]
            ) -> None:
                (page_dir / f"{stem}.{ext}").write_bytes(blob)
                (page_dir / f"{stem}.raw").write_bytes(raw_doc)
                man: dict[str, Any] = {
                    "memory_id": 1,
                    "revision_id": 1,
                    "parent_id": None,
                    "lineage_id": 1,
                    "principal_scope": [0, 0],
                    "policy_generation": 0,
                    "transaction_generation": 0,
                    "valid_from_ts": 0,
                    "valid_to_ts": 0,
                    "content_hash": compute_sha256_hex(raw_doc),
                    "source_byte_ranges": [],
                    "tokenizer_fingerprint": "tok",
                    "token_ids": [],
                    "byte_token_map": [],
                    "embedder_fingerprint": "emb",
                    "representation_kind": (
                        "qwen4_hybrid_state"
                        if ext == "mhsp"
                        else (
                            "nemotron_h_hybrid_state"
                            if ext == "chsp"
                            else "gemma4_sparse_kv"
                        )
                    ),
                    "model_fingerprint": "mod",
                    "adapter_fingerprint": None,
                    "layer_set": [0, 1],
                    "shape": [1],
                    "dtype": "bf16",
                    "quantization": "int8_g32",
                    "position_contract": "pure_nope",
                    "payload_reference": f"{stem}.{ext}",
                    "checksum": compute_combined_page_checksum(raw_doc, blob),
                    **extra,
                }
                man["manifest_hmac_hex"] = sign_manifest_hmac(man, hmac_key)
                (page_dir / f"{stem}.manifest.json").write_text(
                    json.dumps(man), encoding="utf-8"
                )

            write_bundle(
                "q4_valid",
                "mhsp",
                mhsp_v2,
                {
                    "system_prompt_sha256": sys_sha,
                    "base_fingerprint": good_bfp,
                    "enable_thinking": False,
                },
            )
            write_bundle(
                "q4_v1_comp",
                "mhsp",
                mhsp_v1,
                {
                    "base_fingerprint": good_bfp,
                    "enable_thinking": False,
                },
            )
            write_bundle(
                "q4_bad_vo",
                "mhsp",
                mhsp_v2,
                {
                    "system_prompt_sha256": sys_sha,
                    "base_fingerprint": bad_bfp,
                    "enable_thinking": False,
                },
            )
            write_bundle(
                "q4_bad_origin",
                "mhsp",
                mhsp_v2,
                {
                    "base_fingerprint": good_bfp,
                    "captured_token_origin": 4,
                    "enable_thinking": False,
                },
            )
            write_bundle(
                "q4_wrong_geom",
                "mhsp",
                _build_qwen4_mhsp_blob(n_pos=8, hidden=32),
                {"base_fingerprint": good_bfp, "enable_thinking": False},
            )
            write_bundle(
                "bolt_mkkv",
                "mkkv",
                mkkv_blob,
                {"base_fingerprint": good_bfp, "enable_thinking": False},
            )
            (outside_dir / "escape.mhsp").write_bytes(mhsp_v2)
            real_sub = page_dir / "real_sub"
            real_sub.mkdir()
            (real_sub / "nested.mhsp").write_bytes(mhsp_v2)
            (page_dir / "intra_link.mhsp").symlink_to(page_dir / "q4_valid.mhsp")
            (page_dir / "dir_link").symlink_to(real_sub)
            if hasattr(os, "mkfifo"):
                os.mkfifo(page_dir / "fifo.mhsp")

            # Load the real server/dankattn_server.py with our synthetic Qwen4 pack!
            argv_sim = [
                "dankattn_server.py",
                "--pack",
                str(pack_dir),
                "--cap",
                "128",
            ]
            spec = importlib.util.spec_from_file_location(
                "dankattn_server_testmod", SERVER_DIR / "dankattn_server.py"
            )
            assert spec is not None and spec.loader is not None
            fake_eng = _RecordingEngine()
            srv2 = importlib.util.module_from_spec(spec)
            with (
                patch.object(sys, "argv", argv_sim),
                patch.dict(
                    os.environ,
                    {"DANKATTN_MONGREL_KV_DIR": "", "DANKATTN_MONGREL_KV_HMAC_KEY": ""},
                    clear=False,
                ),
                patch.object(ef, "EngineProc", return_value=fake_eng),
            ):
                spec.loader.exec_module(srv2)

            client = TestClient(srv2.app, base_url="http://127.0.0.1:8340")

            # 1. Default no-op chat request without mongrel_kv works unchanged.
            std_chat = {
                "model": "qwen4-35b-a3b",
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": "hello world"},
                ],
                "max_tokens": 4,
            }
            r_std = client.post("/v1/chat/completions", json=std_chat)
            self.assertEqual(r_std.status_code, 200, r_std.text)
            self.assertIsNone(fake_eng.calls[-1].get("mongrel_kv"))

            # 2. Disabled by default -> HTTP 400 before SSE starts!
            r_dis = client.post(
                "/v1/chat/completions",
                json={
                    **std_chat,
                    "stream": True,
                    "mongrel_kv": {"page": "q4_valid.mhsp"},
                },
            )
            self.assertEqual(r_dis.status_code, 400, r_dis.text)
            self.assertEqual(r_dis.headers["content-type"], "application/json")

            # Enable allowlisted directory + HMAC key by reloading with CLI flags!
            fake_eng = _RecordingEngine()
            argv_enabled = [
                "dankattn_server.py",
                "--pack",
                str(pack_dir),
                "--cap",
                "128",
                "--enable-mongrel-kv-dir",
                str(page_dir),
                "--mongrel-kv-hmac-key",
                hmac_key.decode("utf-8"),
            ]
            srv_on = importlib.util.module_from_spec(spec)
            with (
                patch.object(sys, "argv", argv_enabled),
                patch.object(ef, "EngineProc", return_value=fake_eng),
            ):
                spec.loader.exec_module(srv_on)
            client = TestClient(srv_on.app, base_url="http://127.0.0.1:8340")

            # 3. Valid signed MHSP v2 on /v1/chat/completions (non-stream & stream)
            for stream in (False, True):
                r_ok = client.post(
                    "/v1/chat/completions",
                    json={
                        **std_chat,
                        "stream": stream,
                        "mongrel_kv": {
                            "page": "q4_valid.mhsp",
                            "expected_crc32": f"{compute_crc32(mhsp_v2):08x}",
                        },
                    },
                )
                self.assertEqual(r_ok.status_code, 200, r_ok.text)
                call = fake_eng.calls[-1]
                self.assertFalse(call["spec"])
                self.assertIsNotNone(call["mongrel_kv"])
                pos_off, wire = call["mongrel_kv"]
                self.assertEqual(pos_off, 0)
                self.assertEqual(wire, mhsp_v2)
                self.assertEqual(call.get("mongrel_kv_key"), compute_sha256_hex(mhsp_v2))
                # Template did NOT enter <think> (token id 3)!
                self.assertNotIn(3, call["ids"])

            # 4. Valid signed MHSP v1 on /v1/completions (non-stream & stream)
            for stream in (False, True):
                r_comp = client.post(
                    "/v1/completions",
                    json={
                        "model": "qwen4-35b-a3b",
                        "prompt": "hello world",
                        "max_tokens": 4,
                        "stream": stream,
                        "mongrel_kv_page": "q4_v1_comp.mhsp",
                    },
                )
                self.assertEqual(r_comp.status_code, 200, r_comp.text)
                call = fake_eng.calls[-1]
                self.assertFalse(call["spec"])
                self.assertEqual(call["mongrel_kv"], (0, mhsp_v1))
                self.assertEqual(call.get("mongrel_kv_key"), compute_sha256_hex(mhsp_v1))

            # 5. Valid signed MHSP v2 on Anthropic /v1/messages (string & text-block system)
            for sys_field in (sys_prompt, [{"type": "text", "text": sys_prompt}]):
                r_anth = client.post(
                    "/v1/messages",
                    json={
                        "model": "qwen4-35b-a3b",
                        "max_tokens": 4,
                        "system": sys_field,
                        "messages": [{"role": "user", "content": "hello world"}],
                        "mongrel_kv": {"page": "q4_valid.mhsp"},
                    },
                )
                self.assertEqual(r_anth.status_code, 200, r_anth.text)
                self.assertEqual(fake_eng.calls[-1]["mongrel_kv"], (0, mhsp_v2))

            # 6. Adversarial HTTP 400 checks (all MUST fail closed BEFORE SSE starts!)
            bad_chat_cases = [
                # Path confinement: traversal, intra-dir symlink, intermediate dir symlink, FIFO
                {"mongrel_kv": {"page": "../outside/escape.mhsp"}},
                {"mongrel_kv": {"page": "intra_link.mhsp"}},
                {"mongrel_kv": {"page": "dir_link/nested.mhsp"}},
                *(
                    [{"mongrel_kv": {"page": "fifo.mhsp"}}]
                    if hasattr(os, "mkfifo")
                    else []
                ),
                # Integrity & fingerprint mismatches
                {"mongrel_kv": {"page": "q4_valid.mhsp", "expected_crc32": "deadbeef"}},
                {"mongrel_kv": {"page": "q4_bad_vo.mhsp"}},
                {"mongrel_kv": {"page": "q4_bad_origin.mhsp"}},
                {"mongrel_kv": {"page": "q4_wrong_geom.mhsp"}},
                {"mongrel_kv": {"page": "bolt_mkkv.mkkv"}},  # unsupported arch MKKV
                {"mongrel_kv": {"page": "q4_valid.mhsp", "pos_offset": 1}},
                {"mongrel_kv_pos_offset": 2},
                {"mongrel_kv_pages": ["q4_valid.mhsp"]},
                # System prompt mismatch & non-text system block
                {
                    "messages": [
                        {"role": "system", "content": "EVIL SYSTEM PROMPT"},
                        {"role": "user", "content": "hello"},
                    ],
                    "mongrel_kv": {"page": "q4_valid.mhsp"},
                },
                {
                    "messages": [
                        {
                            "role": "system",
                            "content": [
                                {"type": "image_url", "image_url": {"url": "x"}}
                            ],
                        },
                        {"role": "user", "content": "hello"},
                    ],
                    "mongrel_kv": {"page": "q4_valid.mhsp"},
                },
                # Thinking / reasoning bypasses
                {"enable_thinking": True, "mongrel_kv": {"page": "q4_valid.mhsp"}},
                {"enable_thinking": "true", "mongrel_kv": {"page": "q4_valid.mhsp"}},
                {"reasoning_effort": "high", "mongrel_kv": {"page": "q4_valid.mhsp"}},
                {
                    "reasoning_effort": "minimal",
                    "mongrel_kv": {"page": "q4_valid.mhsp"},
                },
                {
                    "chat_template_kwargs": {"reasoning_effort": "high"},
                    "mongrel_kv": {"page": "q4_valid.mhsp"},
                },
                {"thinking_budget": 128, "mongrel_kv": {"page": "q4_valid.mhsp"}},
                {"preserve_thinking": True, "mongrel_kv": {"page": "q4_valid.mhsp"}},
                # Incompatible execution modes
                {"n": 2, "mongrel_kv": {"page": "q4_valid.mhsp"}},
                {
                    "start_group": {"id": "g1", "count": 2, "index": 0},
                    "mongrel_kv": {"page": "q4_valid.mhsp"},
                },
                {
                    "prediction": {"type": "content", "content": "hello"},
                    "mongrel_kv": {"page": "q4_valid.mhsp"},
                },
                {
                    "minds": {"strategy": "weighted_vote", "n": 2},
                    "mongrel_kv": {"page": "q4_valid.mhsp"},
                },
                # Multimodal media
                {
                    "messages": [
                        {"role": "system", "content": sys_prompt},
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "image_url",
                                    "image_url": {"url": "data:image/png;base64,AAAA"},
                                },
                                {"type": "text", "text": "hello"},
                            ],
                        },
                    ],
                    "mongrel_kv": {"page": "q4_valid.mhsp"},
                },
            ]
            for extra in bad_chat_cases:
                payload = {**std_chat, "stream": True, **extra}
                r_bad = client.post("/v1/chat/completions", json=payload)
                self.assertEqual(
                    r_bad.status_code,
                    400,
                    f"expected 400 for {extra!r}, got {r_bad.status_code}: {r_bad.text}",
                )

            # /v1/completions MUST fail closed on a system_prompt_sha256-bound page!
            self.assertEqual(
                client.post(
                    "/v1/completions",
                    json={
                        "model": "qwen4-35b-a3b",
                        "prompt": "hello",
                        "max_tokens": 4,
                        "mongrel_kv_page": "q4_valid.mhsp",
                    },
                ).status_code,
                400,
            )

            # Anthropic /v1/messages thinking enabled/adaptive/custom, output_config.effort, non-text system, and media -> HTTP 400!
            for bad_anth in (
                {"thinking": {"type": "enabled", "budget_tokens": 1024}},
                {"thinking": {"type": "adaptive"}},
                {"thinking": {"type": "custom"}},
                {"output_config": {"effort": "high"}},
                {
                    "system": [
                        {"type": "image", "source": {"type": "base64", "data": "AA"}}
                    ]
                },
                {
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "image",
                                    "source": {"type": "base64", "data": "AA"},
                                },
                                {"type": "text", "text": "hi"},
                            ],
                        }
                    ]
                },
            ):
                r_ba = client.post(
                    "/v1/messages",
                    json={
                        "model": "qwen4-35b-a3b",
                        "max_tokens": 4,
                        "system": sys_prompt,
                        "messages": [{"role": "user", "content": "hello"}],
                        "mongrel_kv": {"page": "q4_valid.mhsp"},
                        **bad_anth,
                    },
                )
                self.assertEqual(
                    r_ba.status_code, 400, f"expected 400 for {bad_anth}: {r_ba.text}"
                )

            # Unsupported endpoints (/v1/responses, /v1/infill, /v1/parallel, /v1/minds/solve, /v1/native/solve) -> HTTP 400!
            for path, body in (
                (
                    "/v1/responses",
                    {
                        "model": "qwen4-35b-a3b",
                        "input": "hello",
                        "mongrel_kv": {"page": "q4_valid.mhsp"},
                    },
                ),
                (
                    "/v1/infill",
                    {"code": "x = [[EDIT:a]]", "mongrel_kv": {"page": "q4_valid.mhsp"}},
                ),
                (
                    "/v1/parallel",
                    {"prompt": "write code", "mongrel_kv": {"page": "q4_valid.mhsp"}},
                ),
                (
                    "/v1/minds/solve",
                    {"prompt": "hello", "mongrel_kv": {"page": "q4_valid.mhsp"}},
                ),
                (
                    "/v1/native/solve",
                    {"prompt": "hello", "mongrel_kv": {"page": "q4_valid.mhsp"}},
                ),
            ):
                r_un = client.post(path, json=body)
                self.assertEqual(
                    r_un.status_code,
                    400,
                    f"expected 400 on {path}, got {r_un.status_code}: {r_un.text}",
                )

            # Non-Qwen4 server policy fails closed!
            nc_pol = mk_bridge.MongrelKVServerPolicy.from_cli(
                allowed_dir=str(page_dir),
                hmac_key=hmac_key,
                supported_arch="",
            )
            with self.assertRaises(mk_bridge.MongrelKVRequestError):
                mk_bridge.prepare_mongrel_kv_request(
                    {"mongrel_kv": {"page": "q4_valid.mhsp"}},
                    nc_pol,
                    model_key="nemochonk",
                    is_chat=True,
                )

    def test_round1_audit_regressions(self) -> None:
        """Targeted regressions for every P0, P1, and P2 finding from Round 1 audit."""
        import asyncio

        import router as router_mod

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pack_dir = root / "pack"
            page_dir = root / "real_pages"
            symlink_root = root / "symlink_pages"
            page_dir.mkdir()
            symlink_root.symlink_to(page_dir)

            good_vo = hashlib.sha256(b"dankattn-r2-vo").hexdigest()
            hmac_key = b"dankattn-r2-hmac-key"
            raw_doc = b"round2 canonical source"
            good_bfp = {
                "schema": BASE_FINGERPRINT_SCHEMA_V2,
                "vo_basis_sha256": good_vo,
                "is_oscar_rv_folded": True,
            }
            _create_synthetic_qwen4_pack(pack_dir, good_vo)
            # Confirm real manifest.json-only pack has NO config.json!
            self.assertFalse((pack_dir / "config.json").exists())

            def write_signed(stem: str, blob: bytes, extra: dict[str, Any]) -> None:
                (page_dir / f"{stem}.mhsp").write_bytes(blob)
                (page_dir / f"{stem}.raw").write_bytes(raw_doc)
                man: dict[str, Any] = {
                    "memory_id": 1,
                    "revision_id": 1,
                    "parent_id": None,
                    "lineage_id": 1,
                    "principal_scope": [0, 0],
                    "policy_generation": 0,
                    "transaction_generation": 0,
                    "valid_from_ts": 0,
                    "valid_to_ts": 0,
                    "content_hash": compute_sha256_hex(raw_doc),
                    "source_byte_ranges": [],
                    "tokenizer_fingerprint": "tok",
                    "token_ids": [],
                    "byte_token_map": [],
                    "embedder_fingerprint": "emb",
                    "representation_kind": "qwen4_hybrid_state",
                    "model_fingerprint": "mod",
                    "adapter_fingerprint": None,
                    "layer_set": [0, 1],
                    "shape": [1],
                    "dtype": "bf16",
                    "quantization": "int8_g32",
                    "position_contract": "pure_nope",
                    "payload_reference": f"{stem}.mhsp",
                    "checksum": compute_combined_page_checksum(raw_doc, blob),
                    "base_fingerprint": good_bfp,
                    "enable_thinking": False,
                    **extra,
                }
                man["manifest_hmac_hex"] = sign_manifest_hmac(man, hmac_key)
                (page_dir / f"{stem}.manifest.json").write_text(
                    json.dumps(man), encoding="utf-8"
                )

            # [P0-3] Non-127-scale Int8Group32 MHSP v2 page: verify bit-exact passthrough!
            base_v2 = bytearray(
                _build_qwen4_mhsp_blob(n_pos=8, quant=HybridRecurrentQuant.INT8_G32)
            )
            # Locate the GDN Int8Group32 state block in MHSP v2 payload:
            # header_bytes (152+76=228) + 2 layer rows (32)
            # + QSA K(2048) + V(2048) + idx_ring(4096) + idx_pool(128)
            # + GDN conv_state(3 * 96 * 4 = 1152) = 9732.
            # Overwrite group 0 (34B: fp16 scale=1.0 + 32 int8 values [1..32], non-127-normalized!).
            state_off = (
                228 + 32 + 2048 + 2048 + 4096 + 128 + 3 * (2 * 2 * 8 + 4 * 8) * 4
            )
            base_v2[state_off : state_off + 2] = struct.pack("<e", 1.0)
            base_v2[state_off + 2 : state_off + 34] = bytes(range(1, 33))
            custom_int8_blob = bytes(base_v2)
            # Confirm decode->re-encode WOULD mutate this blob (proving our test exercises [P0-3]!).
            parsed_custom = canonical_mk.parse_mongrelkv_page(custom_int8_blob)
            self.assertNotEqual(
                encode_mhsp(parsed_custom, quant=HybridRecurrentQuant.INT8_G32),
                custom_int8_blob,
            )
            write_signed("custom_int8", custom_int8_blob, {})

            # [P0-4] Page bound to system_prompt_sha256 == sha256("") MUST still fail on /v1/completions!
            write_signed(
                "empty_sys_bound",
                _build_qwen4_mhsp_blob(n_pos=8, quant=HybridRecurrentQuant.INT8_G32),
                {"system_prompt_sha256": compute_system_prompt_sha256("")},
            )
            # [P0-1] Wrong hidden_size=32 against manifest.json['config'] (hidden_size=16)
            write_signed(
                "wrong_hidden",
                _build_qwen4_mhsp_blob(n_pos=8, hidden=32),
                {},
            )

            # [P1-2] HMAC key file checks: 0600 accepted; 0644, symlink, FIFO, conflict rejected!
            key_file = root / "hmac.key"
            key_file.write_bytes(hmac_key + b"\n")
            os.chmod(key_file, 0o600)
            self.assertEqual(mk_bridge.load_hmac_key_file(key_file), hmac_key)

            bad_mode_key = root / "bad_mode.key"
            bad_mode_key.write_bytes(hmac_key)
            os.chmod(bad_mode_key, 0o644)
            with self.assertRaises(ValueError):
                mk_bridge.load_hmac_key_file(bad_mode_key)

            link_key = root / "link.key"
            link_key.symlink_to(key_file)
            with self.assertRaises(ValueError):
                mk_bridge.load_hmac_key_file(link_key)

            with self.assertRaises(ValueError):
                mk_bridge.MongrelKVServerPolicy.from_cli(
                    allowed_dir=str(page_dir),
                    hmac_key="different-key",
                    hmac_key_file=str(key_file),
                    supported_arch="qwen4",
                )

            # [P2-2] Symlinked allowed_dir root + --mongrel-kv-hmac-key-file work cleanly on live server!
            spec = importlib.util.spec_from_file_location(
                "dankattn_server_r2mod", SERVER_DIR / "dankattn_server.py"
            )
            assert spec is not None and spec.loader is not None
            fake_eng = _RecordingEngine()
            argv_r2 = [
                "dankattn_server.py",
                "--pack",
                str(pack_dir),
                "--cap",
                "128",
                "--enable-mongrel-kv-dir",
                str(symlink_root),
                "--mongrel-kv-hmac-key-file",
                str(key_file),
            ]
            srv = importlib.util.module_from_spec(spec)
            with (
                patch.object(sys, "argv", argv_r2),
                patch.dict(
                    os.environ,
                    {"DANKATTN_MONGREL_KV_HMAC_KEY": ""},
                    clear=False,
                ),
                patch.object(ef, "EngineProc", return_value=fake_eng),
            ):
                spec.loader.exec_module(srv)
            client = TestClient(srv.app, base_url="http://127.0.0.1:8340")

            # [P0-3] + [P2-2] Live request via symlinked allowed_dir passes BIT-EXACT wire bytes!
            r_exact = client.post(
                "/v1/chat/completions",
                json={
                    "model": "qwen4-35b-a3b",
                    "messages": [{"role": "user", "content": "hello world"}],
                    "max_tokens": 4,
                    "mongrel_kv": {"page": "custom_int8.mhsp"},
                },
            )
            self.assertEqual(r_exact.status_code, 200, r_exact.text)
            self.assertEqual(fake_eng.calls[-1]["mongrel_kv"], (0, custom_int8_blob))

            # [P0-1] manifest.json['config']-only mismatch fails HTTP 400 BEFORE SSE starts!
            r_h = client.post(
                "/v1/chat/completions",
                json={
                    "model": "qwen4-35b-a3b",
                    "messages": [{"role": "user", "content": "hello"}],
                    "max_tokens": 4,
                    "stream": True,
                    "mongrel_kv": {"page": "wrong_hidden.mhsp"},
                },
            )
            self.assertEqual(r_h.status_code, 400, r_h.text)
            self.assertEqual(r_h.headers["content-type"], "application/json")

            # [P0-1] Dense pack, wrong ple_layer_ids, wrong layer_types, wrong ple_ngram all fail closed!
            for label, pack_kw in (
                ("dense", {"dense": True}),
                ("wrong_ple", {"ple_layer_ids": [2]}),
                ("wrong_lt", {"layer_types": ["full_attention", "linear_attention"]}),
                ("wrong_ngram", {"ple_ngram": 2}),
            ):
                p_bad = root / f"pack_{label}"
                _create_synthetic_qwen4_pack(p_bad, good_vo, **pack_kw)
                pol_bad = mk_bridge.MongrelKVServerPolicy.from_cli(
                    allowed_dir=str(page_dir),
                    hmac_key=hmac_key,
                    supported_arch="qwen4",
                    pack_dir=str(p_bad),
                    cap=128,
                )
                with self.assertRaises(
                    mk_bridge.MongrelKVRequestError, msg=f"expected fail for {label}"
                ):
                    mk_bridge.prepare_mongrel_kv_request(
                        {"mongrel_kv": {"page": "custom_int8.mhsp"}},
                        pol_bad,
                        model_key="qwen4",
                        messages=[{"role": "user", "content": "hi"}],
                        num_prompt_tokens=4,
                        is_chat=True,
                    )

            # [P0-4] /v1/completions fails closed HTTP 400 even when system_prompt_sha256 == sha256("")!
            r_empty_sys = client.post(
                "/v1/completions",
                json={
                    "model": "qwen4-35b-a3b",
                    "prompt": "EVIL SYSTEM PROMPT\nhello",
                    "max_tokens": 4,
                    "mongrel_kv": {"page": "empty_sys_bound.mhsp"},
                },
            )
            self.assertEqual(r_empty_sys.status_code, 400, r_empty_sys.text)

            # [P1-1] Every thinking/reasoning/budget/chat_template_kwargs bypass returns HTTP 400!
            for extra in (
                {"thinking": True},
                {"thinking": "enabled"},
                {"thinking": {"type": "disabled", "budget_tokens": 2048}},
                {"reasoning": {"effort": "high"}},
                {"output_config": {"effort": "high"}},
                {"output_config": {"effort": 123}},
                {"thinking_token_budget": 1024},
                {"chat_template_kwargs": {"thinking_mode": "enabled"}},
                {"chat_template_kwargs": "bad_string"},
            ):
                r = client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "qwen4-35b-a3b",
                        "messages": [{"role": "user", "content": "hello"}],
                        "max_tokens": 4,
                        "mongrel_kv": {"page": "custom_int8.mhsp"},
                        **extra,
                    },
                )
                self.assertEqual(
                    r.status_code,
                    400,
                    f"/v1/chat/completions expected 400 for {extra!r}, got {r.status_code}: {r.text}",
                )

            for extra in (
                {"thinking": True},
                {"thinking": {"type": "disabled", "budget_tokens": 2048}},
                {"output_config": {"effort": 123}},
                {"enable_thinking": True},
                {"reasoning_effort": "high"},
                {"reasoning": {"effort": "high"}},
                {"thinking_budget": 2048},
                {"preserve_thinking": True},
                {"chat_template_kwargs": {"enable_thinking": True}},
            ):
                r = client.post(
                    "/v1/messages",
                    json={
                        "model": "qwen4-35b-a3b",
                        "max_tokens": 4,
                        "messages": [{"role": "user", "content": "hello"}],
                        "mongrel_kv": {"page": "custom_int8.mhsp"},
                        **extra,
                    },
                )
                self.assertEqual(
                    r.status_code,
                    400,
                    f"/v1/messages expected 400 for {extra!r}, got {r.status_code}: {r.text}",
                )

            for extra in (
                {"enable_thinking": True},
                {"reasoning_effort": "high"},
                {"thinking": {"type": "enabled"}},
            ):
                r = client.post(
                    "/v1/completions",
                    json={
                        "model": "qwen4-35b-a3b",
                        "prompt": "hello",
                        "max_tokens": 4,
                        "mongrel_kv": {"page": "custom_int8.mhsp"},
                        **extra,
                    },
                )
                self.assertEqual(
                    r.status_code,
                    400,
                    f"/v1/completions expected 400 for {extra!r}, got {r.status_code}: {r.text}",
                )

            # [P1-2] router.py forwards MongrelKV flags strictly to Qwen4 backend & keeps raw HMAC key off argv!
            spawned: list[tuple[list[str], dict[str, str]]] = []

            class _FakeProc:
                pid = 99999

                def poll(self) -> None:
                    return None

            def _fake_popen(
                cmd: list[str], *, env: dict[str, str], **_kw: Any
            ) -> _FakeProc:
                spawned.append((list(cmd), dict(env)))
                return _FakeProc()

            qwen_spec = {
                "id": "qwen4",
                "server": str(SERVER_DIR / "dankattn_server.py"),
                "engine": "/tmp/fake-engine",
                "pack": str(pack_dir),
                "port": 18399,
                "cap": 128,
            }
            nc_spec = {
                "id": "nemochonk",
                "server": str(SERVER_DIR / "nemochonk_server.py"),
                "engine": "/tmp/fake-nc",
                "pack": str(pack_dir),
                "port": 18398,
                "cap": 128,
            }
            rtr = router_mod.ModelRouter(
                [qwen_spec, nc_spec],
                sys.executable,
                mongrel_kv_dir=str(page_dir),
                mongrel_kv_hmac_key_file=str(key_file),
            )
            with (
                patch.object(router_mod.subprocess, "Popen", side_effect=_fake_popen),
                patch.object(rtr, "_wait_ready_sync", return_value=True),
                patch.object(rtr, "_stop_active", return_value=None),
            ):
                asyncio.run(rtr._switch_model(qwen_spec))
                asyncio.run(rtr._switch_model(nc_spec))

            q_cmd, _q_env = spawned[0]
            self.assertIn("--enable-mongrel-kv-dir", q_cmd)
            self.assertIn(str(page_dir), q_cmd)
            self.assertIn("--mongrel-kv-hmac-key-file", q_cmd)
            self.assertIn(str(key_file), q_cmd)

            nc_cmd, nc_env = spawned[1]
            self.assertNotIn("--enable-mongrel-kv-dir", nc_cmd)
            self.assertNotIn("--mongrel-kv-hmac-key-file", nc_cmd)
            self.assertNotIn("DANKATTN_MONGREL_KV_DIR", nc_env)
            self.assertNotIn("DANKATTN_MONGREL_KV_HMAC_KEY", nc_env)

            # Raw --mongrel-kv-hmac-key passes via child env, NEVER argv!
            spawned.clear()
            rtr_raw = router_mod.ModelRouter(
                [qwen_spec],
                sys.executable,
                mongrel_kv_dir=str(page_dir),
                mongrel_kv_hmac_key="raw-secret",
            )
            with (
                patch.object(router_mod.subprocess, "Popen", side_effect=_fake_popen),
                patch.object(rtr_raw, "_wait_ready_sync", return_value=True),
                patch.object(rtr_raw, "_stop_active", return_value=None),
            ):
                asyncio.run(rtr_raw._switch_model(qwen_spec))
            q_cmd2, q_env2 = spawned[0]
            self.assertNotIn("raw-secret", q_cmd2)
            self.assertEqual(q_env2.get("DANKATTN_MONGREL_KV_HMAC_KEY"), "raw-secret")

            # Orphan --mongrel-kv-hmac-key without --enable-mongrel-kv-dir must fail closed!
            with self.assertRaises(ValueError):
                mk_bridge.MongrelKVServerPolicy.from_cli(
                    allowed_dir="", hmac_key="orphan-secret", supported_arch="qwen4"
                )

            # GET /props dynamic capability discovery + /v1/mongrelkv/pages tenant isolation!
            import base64

            srv.MONGREL_KV_POLICY = mk_bridge.MongrelKVServerPolicy.from_cli(
                allowed_dir=str(page_dir),
                hmac_key=None,
                supported_arch="qwen4",
                pack_dir=str(pack_dir),
                cap=128,
            )
            pr = client.get("/props")
            self.assertEqual(pr.status_code, 200)
            pj = pr.json()
            self.assertTrue(pj["supports_mongrel_kv"])
            self.assertTrue(pj["supports_mongrel_kv_hybrid"])
            self.assertEqual(pj["mongrel_kv_format"], "mhsp")
            self.assertEqual(pj["mongrel_kv_attn_layers"], [1])
            self.assertEqual(pj["mongrel_kv_recr_layers"], [0])

            # Registering unsigned binary page fails closed while local base_fingerprint is enforced!
            mhsp_b64 = base64.b64encode(custom_int8_blob).decode("ascii")
            reg_blocked = client.post(
                "/v1/mongrelkv/pages",
                json={"page_b64": mhsp_b64},
                headers={"X-Tenant-Id": "tenant-a"},
            )
            self.assertEqual(reg_blocked.status_code, 400)

            # Without local base_fingerprint / HMAC policy, register MHSP v2 page for tenant-a,
            # reject MKKV/CHSP, verify tenant-b isolation, and delete!
            srv.MONGREL_KV_POLICY = mk_bridge.MongrelKVServerPolicy(
                allowed_dir=srv.MONGREL_KV_POLICY.allowed_dir,
                supported_arch="qwen4",
                pack_config=srv.MONGREL_KV_POLICY.pack_config,
                cap=128,
            )
            reg = client.post(
                "/v1/mongrelkv/pages",
                json={"page_b64": mhsp_b64},
                headers={"X-Tenant-Id": "tenant-a"},
            )
            self.assertEqual(reg.status_code, 200, reg.text)
            handle = reg.json()["handle"]

            # MKKV rejected fail-closed on Qwen4 page cache
            conf_dir = _resolve_conformance_dir()
            mkkv_sample = (
                (conf_dir / "positive" / "mkkv_v2_mixed_l23q8_restq4.mkkv").read_bytes()
                if conf_dir is not None
                else b"MKKV\x02\x00" + b"\x00" * 64
            )
            bad_reg = client.post(
                "/v1/mongrelkv/pages",
                json={"page_b64": base64.b64encode(mkkv_sample).decode("ascii")},
                headers={"X-Tenant-Id": "tenant-a"},
            )
            self.assertEqual(bad_reg.status_code, 400)

            # Empty reasoning: {} and effort/max_thinking_tokens fail closed
            for bad_extra in (
                {"reasoning": {}},
                {"effort": "high"},
                {"max_thinking_tokens": 16},
            ):
                r_bad = client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "qwen4-35b-a3b",
                        "messages": [{"role": "user", "content": "hi"}],
                        "mongrel_kv_page_handle": handle,
                        **bad_extra,
                    },
                    headers={"X-Tenant-Id": "tenant-a"},
                )
                self.assertEqual(r_bad.status_code, 400, f"expected 400 for {bad_extra}")

            # Cross-tenant lookup fails 400, owning tenant succeeds 200
            r_x = client.post(
                "/v1/chat/completions",
                json={
                    "model": "qwen4-35b-a3b",
                    "messages": [{"role": "user", "content": "hi"}],
                    "mongrel_kv_page_handle": handle,
                },
                headers={"X-Tenant-Id": "tenant-b"},
            )
            self.assertEqual(r_x.status_code, 400)

            r_ok = client.post(
                "/v1/chat/completions",
                json={
                    "model": "qwen4-35b-a3b",
                    "messages": [{"role": "user", "content": "hi"}],
                    "mongrel_kv_page_handle": handle,
                },
                headers={"X-Tenant-Id": "tenant-a"},
            )
            self.assertEqual(r_ok.status_code, 200, r_ok.text)

            # Cross-tenant DELETE fails 404, owning tenant succeeds 200
            self.assertEqual(
                client.delete(f"/v1/mongrelkv/pages/{handle}", headers={"X-Tenant-Id": "tenant-b"}).status_code,
                404,
            )
            self.assertEqual(
                client.delete(f"/v1/mongrelkv/pages/{handle}", headers={"X-Tenant-Id": "tenant-a"}).status_code,
                200,
            )

    def test_pr_review_regressions(self) -> None:
        """Regressions for router /props, Anthropic handle forwarding, and strict option typing."""
        import anthropic_compat
        from mongrel_kv_bridge import (
            MongrelKVRequestError,
            MongrelKVServerPolicy,
            mongrel_kv_capabilities,
            normalize_mongrel_kv_request,
        )
        import router as router_mod

        # 1. router.py GET /props must not raise NameError and must report page_cache truthfully.
        with tempfile.TemporaryDirectory() as td:
            pack_dir = Path(td) / "qwen4-pack"
            pack_dir.mkdir()
            specs = [
                {
                    "id": "qwen4-35b-a3b",
                    "server": "/opt/dankattn/server/dankattn_server.py",
                    "engine": "/opt/dankattn/build/dankattn",
                    "pack": str(pack_dir),
                    "port": 18081,
                },
                {
                    "id": "nemochonk-120b",
                    "server": "/opt/dankattn/server/nemochonk_server.py",
                    "engine": "/opt/dankattn/build/nemochonk",
                    "pack": str(pack_dir),
                    "port": 18082,
                },
            ]
            rt = router_mod.ModelRouter(specs, sys.executable, mongrel_kv_dir=td)
            rt.active_id = "qwen4-35b-a3b"
            rc = TestClient(router_mod.build_app(rt), base_url="http://127.0.0.1")
            p = rc.get("/props")
            self.assertEqual(p.status_code, 200, p.text)
            self.assertTrue(p.json()["supports_mongrel_kv"])
            self.assertTrue(p.json()["mongrel_kv_page_cache"])

            # HMAC key disables resident page cache in both router /props and bridge capabilities.
            rt_hmac = router_mod.ModelRouter(
                specs, sys.executable, mongrel_kv_dir=td, mongrel_kv_hmac_key="secret"
            )
            rt_hmac.active_id = "qwen4-35b-a3b"
            p_hmac = TestClient(router_mod.build_app(rt_hmac), base_url="http://127.0.0.1").get("/props")
            self.assertEqual(p_hmac.status_code, 200)
            self.assertTrue(p_hmac.json()["supports_mongrel_kv"])
            self.assertFalse(p_hmac.json()["mongrel_kv_page_cache"])

            pol_hmac = MongrelKVServerPolicy.from_cli(
                allowed_dir=td, hmac_key="secret", supported_arch="qwen4", pack_dir=str(pack_dir)
            )
            self.assertFalse(mongrel_kv_capabilities(pol_hmac)["mongrel_kv_page_cache"])

            # Non-Qwen4 active model fails closed in router /props.
            rt.active_id = "nemochonk-120b"
            p_nc = rc.get("/props")
            self.assertEqual(p_nc.status_code, 200)
            self.assertFalse(p_nc.json()["supports_mongrel_kv"])
            self.assertFalse(p_nc.json()["mongrel_kv_page_cache"])

        # 2. Anthropic translation preserves resident page handles and tenant_id.
        oai = anthropic_compat.anthropic_to_openai(
            {
                "model": "qwen4-35b-a3b",
                "messages": [{"role": "user", "content": "hi"}],
                "mongrel_kv_page_handle": "mkp_abc123",
                "tenant_id": "tenant-a",
            },
            "qwen4-35b-a3b",
        )
        self.assertEqual(oai.get("mongrel_kv_page_handle"), "mkp_abc123")
        self.assertEqual(oai.get("tenant_id"), "tenant-a")

        # 3. Malformed option types fail closed with MongrelKVRequestError (HTTP 400, never 500).
        for bad in (
            {"mongrel_kv": {"page": "a.mhsp", "tenant_id": 123}},
            {"mongrel_kv": {"page": "a.mhsp", "tenant_id": "bad\x00tenant"}},
            {"mongrel_kv": {"page": "a.mhsp", "expected_crc32": True}},
            {"mongrel_kv": {"page": "a.mhsp", "expected_sha256": 999}},
            {"mongrel_kv_page": "a.mhsp", "tenant_id": "bad\x00tenant"},
        ):
            with self.assertRaises(MongrelKVRequestError):
                normalize_mongrel_kv_request(bad)

        # 4. Pass 2 regressions: reasoning.enabled=True, nested chat_template_kwargs.{reasoning,output_config,effort,budget},
        #    top-level budget_tokens, and malformed X-Tenant-Id headers MUST fail closed.
        from mongrel_kv_bridge import enforce_chat_thinking_disabled, prepare_mongrel_kv_request

        for bad_think in (
            {"reasoning": {"enabled": True}},
            {"budget_tokens": 128},
            {"chat_template_kwargs": {"reasoning": {"enabled": True}}},
            {"chat_template_kwargs": {"reasoning": {"effort": "high"}}},
            {"chat_template_kwargs": {"reasoning": {}}},
            {"chat_template_kwargs": {"output_config": {"effort": "medium"}}},
            {"chat_template_kwargs": {"output_config": "high"}},
            {"chat_template_kwargs": {"effort": "low"}},
            {"chat_template_kwargs": {"effort_name": "high"}},
            {"chat_template_kwargs": {"max_thinking_tokens": 64}},
            {"chat_template_kwargs": {"budget_tokens": 64}},
            {"chat_template_kwargs": {"thinking": {"type": "enabled"}}},
            {"chat_template_kwargs": {"thinking": {"type": "disabled", "budget_tokens": 64}}},
        ):
            with self.assertRaises(MongrelKVRequestError, msg=f"Failed to reject {bad_think}"):
                enforce_chat_thinking_disabled(bad_think)

        enforce_chat_thinking_disabled(
            {
                "reasoning": {"enabled": False, "effort": "none"},
                "chat_template_kwargs": {
                    "enable_thinking": False,
                    "thinking": {"type": "disabled"},
                    "reasoning": {"enabled": False, "effort": "none"},
                    "output_config": {"effort": "none"},
                },
            }
        )

        with tempfile.TemporaryDirectory() as td:
            pol = MongrelKVServerPolicy.from_cli(allowed_dir=td, supported_arch="qwen4")
            for bad_hdr in ("bad\x00tenant", "t" * 257):
                with self.assertRaises(MongrelKVRequestError):
                    prepare_mongrel_kv_request(
                        {"mongrel_kv_page": "missing.mhsp"},
                        pol,
                        model_key="qwen4",
                        tenant_header=bad_hdr,
                    )

    def test_resident_page_handle_metadata_cache_fast_path(self) -> None:
        """Resident page_handle hits MUST use cached metadata without re-parsing or re-hashing."""
        blob = _build_qwen4_mhsp_blob(n_pos=8, quant=HybridRecurrentQuant.INT8_G32)
        blob_sha = compute_sha256_hex(blob)
        blob_crc = compute_crc32(blob)
        parsed = canonical_mk.parse_mongrelkv_page(blob)
        tok_fp = parsed.envelope.tokenizer_fingerprint.hex()
        adp_fp = parsed.envelope.adapter_fingerprint.hex()

        pack_cfg = {
            "num_experts": 16,
            "ple_layer_ids": [1],
            "_pack_ple_ngram": 3,
            "hidden_size": 16,
            "num_hidden_layers": 2,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "vocab_size": 1024,
            "hc_count": 2,
            "indexer_head_dim": 16,
            "indexer_compress_ratio": 4,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 8,
            "linear_value_head_dim": 8,
            "linear_conv_kernel_dim": 4,
            "layer_types": ["linear_attention", "full_attention"],
        }

        with tempfile.TemporaryDirectory() as td:
            policy = mk_bridge.MongrelKVServerPolicy(
                allowed_dir=td,
                supported_arch="qwen4",
                pack_config=pack_cfg,
                cap=128,
            )
            store = mk_bridge.MongrelKVPageStore()
            entry = store.register(blob, policy=policy, tenant_id="tenant-fast")
            self.assertIsNotNone(entry.envelope)
            self.assertIsNotNone(entry.header)
            self.assertEqual(len(entry.layer_types), 2)

            # On resident handle hits, neither parse_mongrelkv_page nor verify_page_security may run!
            with (
                patch.object(
                    mk_bridge,
                    "parse_mongrelkv_page",
                    side_effect=AssertionError("must not re-parse on handle hit"),
                ),
                patch.object(
                    mk_bridge,
                    "verify_page_security",
                    side_effect=AssertionError("must not re-hash on handle hit"),
                ),
            ):
                prep = mk_bridge.prepare_mongrel_kv_request(
                    {
                        "mongrel_kv": {
                            "page_handle": entry.handle,
                            "expected_crc32": blob_crc,
                            "expected_sha256": blob_sha,
                            "expected_tokenizer_fingerprint": tok_fp,
                            "expected_adapter_fingerprint": adp_fp,
                        }
                    },
                    policy,
                    model_key="qwen4-fast",
                    num_prompt_tokens=4,
                    is_chat=True,
                    page_store=store,
                    tenant_header="tenant-fast",
                )
                self.assertIsNotNone(prep)
                assert prep is not None
                self.assertEqual(prep.n_pos, 8)
                self.assertEqual(prep.page_sha256, blob_sha)
                self.assertEqual(prep.wire_bytes, blob)

                # Fail-closed checks still enforced in O(1) against cached metadata!
                for bad_opts in (
                    {"expected_crc32": blob_crc ^ 1},
                    {"expected_sha256": "0" * 64},
                    {"expected_base_fingerprint": "1" * 64},
                    {"expected_tokenizer_fingerprint": "f" * 64},
                    {"expected_adapter_fingerprint": "e" * 64},
                    {"pos_offset": 1},
                ):
                    with self.assertRaises(mk_bridge.MongrelKVRequestError):
                        mk_bridge.prepare_mongrel_kv_request(
                            {"mongrel_kv": {"page_handle": entry.handle, **bad_opts}},
                            policy,
                            model_key="qwen4-fast",
                            num_prompt_tokens=4,
                            is_chat=True,
                            page_store=store,
                            tenant_header="tenant-fast",
                        )

                # Geometry mismatch against a mutated pack_config still fails closed without re-parsing!
                bad_policy = mk_bridge.MongrelKVServerPolicy(
                    allowed_dir=td,
                    supported_arch="qwen4",
                    pack_config={**pack_cfg, "hidden_size": 32},
                    cap=128,
                )
                with self.assertRaises(mk_bridge.MongrelKVRequestError):
                    mk_bridge.prepare_mongrel_kv_request(
                        {"mongrel_kv_page_handle": entry.handle},
                        bad_policy,
                        model_key="qwen4-fast",
                        num_prompt_tokens=4,
                        is_chat=True,
                        page_store=store,
                        tenant_header="tenant-fast",
                    )

    def test_wave3_zero_double_decode_temporal_window_and_engine_cache(self) -> None:
        """Wave 3 regressions: I3 temporal windows, I5 non-blanket drain, I6 zero double decode + digest cache, I7 key-only OPUS + retry."""
        import threading
        import time

        blob = _build_qwen4_mhsp_blob(n_pos=8, quant=HybridRecurrentQuant.INT8_G32)
        blob_sha = compute_sha256_hex(blob)
        blob_crc = compute_crc32(blob)
        raw_doc = b"wave3 dankattn canonical source"
        hmac_key = b"wave3-dankattn-hmac-key"
        now_ts = int(time.time())

        pack_cfg = {
            "num_experts": 16,
            "ple_layer_ids": [1],
            "_pack_ple_ngram": 3,
            "hidden_size": 16,
            "num_hidden_layers": 2,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "vocab_size": 1024,
            "hc_count": 2,
            "indexer_head_dim": 16,
            "indexer_compress_ratio": 4,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 8,
            "linear_value_head_dim": 8,
            "linear_conv_kernel_dim": 4,
            "layer_types": ["linear_attention", "full_attention"],
        }

        def _write_signed_page(
            d: Path, stem: str, data: bytes, vf: int, vt: int
        ) -> None:
            (d / f"{stem}.mhsp").write_bytes(data)
            (d / f"{stem}.raw").write_bytes(raw_doc)
            man: dict[str, Any] = {
                "memory_id": 1,
                "revision_id": 1,
                "parent_id": None,
                "lineage_id": 1,
                "principal_scope": [0, 0],
                "policy_generation": 0,
                "transaction_generation": 0,
                "valid_from_ts": vf,
                "valid_to_ts": vt,
                "content_hash": compute_sha256_hex(raw_doc),
                "source_byte_ranges": [],
                "tokenizer_fingerprint": "tok",
                "token_ids": [],
                "byte_token_map": [],
                "embedder_fingerprint": "emb",
                "representation_kind": "qwen4_hybrid_state",
                "model_fingerprint": "mod",
                "adapter_fingerprint": None,
                "layer_set": [0, 1],
                "shape": [1],
                "dtype": "bf16",
                "quantization": "int8_g32",
                "position_contract": "pure_nope",
                "payload_reference": f"{stem}.mhsp",
                "checksum": compute_combined_page_checksum(raw_doc, data),
                "enable_thinking": False,
            }
            man["manifest_hmac_hex"] = sign_manifest_hmac(man, hmac_key)
            (d / f"{stem}.manifest.json").write_text(
                json.dumps(man), encoding="utf-8"
            )

        with tempfile.TemporaryDirectory() as td:
            page_dir = Path(td)
            _write_signed_page(page_dir, "active_win", blob, now_ts - 300, now_ts + 300)
            _write_signed_page(page_dir, "expired_win", blob, 100, 200)
            _write_signed_page(page_dir, "future_win", blob, now_ts + 3600, now_ts + 7200)
            (page_dir / "manifestless.mhsp").write_bytes(blob)

            policy = mk_bridge.MongrelKVServerPolicy(
                allowed_dir=str(page_dir),
                hmac_key=hmac_key,
                supported_arch="qwen4",
                pack_config=pack_cfg,
                cap=128,
            )
            policy_no_hmac = mk_bridge.MongrelKVServerPolicy(
                allowed_dir=str(page_dir),
                hmac_key=None,
                supported_arch="qwen4",
                pack_config=pack_cfg,
                cap=128,
            )
            meta_cache = mk_bridge.MongrelKVMetadataCache(immutable_page_cache=False)

            # I6: Zero Python-side 30L CPU FP32 GDN decode during BOTH resident register & disk load!
            real_parse_meta = mk_bridge.parse_mongrelkv_page_metadata
            with (
                patch.object(
                    canonical_mk,
                    "dequantize_recurrent_state",
                    side_effect=AssertionError("Python MUST NOT decode GDN FP32 recurrent tensors"),
                ),
                patch.object(
                    mk_bridge,
                    "parse_mongrelkv_page",
                    side_effect=AssertionError("Python MUST use parse_mongrelkv_page_metadata (decode_tensors=False)"),
                ),
                patch.object(
                    mk_bridge,
                    "parse_mongrelkv_page_metadata",
                    wraps=real_parse_meta,
                ) as spy_meta,
            ):
                store = mk_bridge.MongrelKVPageStore()
                reg_entry = store.register(blob, policy=policy_no_hmac, tenant_id="t1")
                self.assertEqual(reg_entry.n_pos, 8)
                self.assertEqual(spy_meta.call_count, 1)

                # Cold disk load parses metadata once & populates digest cache.
                p1 = mk_bridge.prepare_mongrel_kv_request(
                    {"mongrel_kv": {"page": "active_win.mhsp", "expected_crc32": blob_crc}},
                    policy,
                    model_key="qwen4",
                    num_prompt_tokens=4,
                    is_chat=True,
                    metadata_cache=meta_cache,
                )
                assert p1 is not None
                self.assertEqual(p1.page_sha256, blob_sha)
                self.assertEqual(spy_meta.call_count, 2)
                self.assertEqual(meta_cache.digest_misses, 1)
                self.assertEqual(meta_cache.digest_hits, 0)

                # Warm disk load hits TOCTOU-safe digest cache without re-parsing metadata!
                p2 = mk_bridge.prepare_mongrel_kv_request(
                    {"mongrel_kv": {"page": "active_win.mhsp", "expected_sha256": blob_sha}},
                    policy,
                    model_key="qwen4",
                    num_prompt_tokens=4,
                    is_chat=True,
                    metadata_cache=meta_cache,
                )
                assert p2 is not None
                self.assertEqual(spy_meta.call_count, 2)
                self.assertEqual(meta_cache.digest_hits, 1)

                # I3: Temporal window [valid_from_ts, valid_to_ts] enforced EVEN ON digest cache hits!
                with self.assertRaises(mk_bridge.MongrelKVRequestError):
                    mk_bridge.prepare_mongrel_kv_request(
                        {"mongrel_kv": {"page": "active_win.mhsp"}},
                        policy,
                        model_key="qwen4",
                        num_prompt_tokens=4,
                        is_chat=True,
                        current_unix_ts=now_ts - 600,
                        metadata_cache=meta_cache,
                    )
                with self.assertRaises(mk_bridge.MongrelKVRequestError):
                    mk_bridge.prepare_mongrel_kv_request(
                        {"mongrel_kv": {"page": "active_win.mhsp"}},
                        policy,
                        model_key="qwen4",
                        num_prompt_tokens=4,
                        is_chat=True,
                        current_unix_ts=now_ts + 600,
                        metadata_cache=meta_cache,
                    )
                # Expired & future manifests fail closed AUTOMATICALLY even when current_unix_ts is omitted!
                for bad_page in ("expired_win.mhsp", "future_win.mhsp"):
                    with self.assertRaises(mk_bridge.MongrelKVRequestError):
                        mk_bridge.prepare_mongrel_kv_request(
                            {"mongrel_kv": {"page": bad_page}},
                            policy,
                            model_key="qwen4",
                            num_prompt_tokens=4,
                            is_chat=True,
                            metadata_cache=meta_cache,
                        )
                # Explicit current_unix_ts on a manifestless page fails closed!
                with self.assertRaises(mk_bridge.MongrelKVRequestError):
                    mk_bridge.prepare_mongrel_kv_request(
                        {"mongrel_kv": {"page": "manifestless.mhsp"}},
                        policy_no_hmac,
                        model_key="qwen4",
                        num_prompt_tokens=4,
                        is_chat=True,
                        current_unix_ts=now_ts,
                        metadata_cache=meta_cache,
                    )

                # TOCTOU-safe default (immutable_page_cache=False) IMMEDIATELY catches on-disk tampering!
                tampered = bytearray(blob)
                tampered[-1] ^= 0xFF
                (page_dir / "active_win.mhsp").write_bytes(bytes(tampered))
                with self.assertRaises(mk_bridge.MongrelKVRequestError):
                    mk_bridge.prepare_mongrel_kv_request(
                        {"mongrel_kv": {"page": "active_win.mhsp"}},
                        policy,
                        model_key="qwen4",
                        num_prompt_tokens=4,
                        is_chat=True,
                        metadata_cache=meta_cache,
                    )
                (page_dir / "active_win.mhsp").write_bytes(blob)

                # Opt-in immutable_page_cache=True skips disk reads on repeat hits while still checking pins & time!
                imm_cache = mk_bridge.MongrelKVMetadataCache(immutable_page_cache=True)
                mk_bridge.prepare_mongrel_kv_request(
                    {"mongrel_kv": {"page": "active_win.mhsp"}},
                    policy,
                    model_key="qwen4",
                    num_prompt_tokens=4,
                    is_chat=True,
                    metadata_cache=imm_cache,
                )
                mk_bridge.prepare_mongrel_kv_request(
                    {"mongrel_kv": {"page": "active_win.mhsp", "expected_crc32": blob_crc}},
                    policy,
                    model_key="qwen4",
                    num_prompt_tokens=4,
                    is_chat=True,
                    metadata_cache=imm_cache,
                )
                self.assertEqual(imm_cache.path_hits, 1)
                with self.assertRaises(mk_bridge.MongrelKVRequestError):
                    mk_bridge.prepare_mongrel_kv_request(
                        {"mongrel_kv": {"page": "active_win.mhsp", "expected_crc32": blob_crc ^ 1}},
                        policy,
                        model_key="qwen4",
                        num_prompt_tokens=4,
                        is_chat=True,
                        metadata_cache=imm_cache,
                    )

        # I7: EngineProc FLAG_MONGREL_KV_CACHE_KEY 40B warm framing + transparent MK_CACHE_MISS one-shot retry!
        with patch.object(ef.EngineProc, "_supervise", return_value=None):
            proc = ef.EngineProc(["/bin/false"], default_stops=[1, 2])
        wire = b"MHSP_CACHE_TEST_" + b"X" * 256
        key_hex = hashlib.sha256(wire).hexdigest()
        key_raw = bytes.fromhex(key_hex)

        r_out, w_out = os.pipe()
        stdout_r = os.fdopen(r_out, "rb", buffering=0)
        stdout_w = os.fdopen(w_out, "wb", buffering=0)
        written_pkts: list[bytes] = []
        write_ev = threading.Event()

        class _FakeStdin:
            def write(self, b: bytes) -> None:
                written_pkts.append(bytes(b))
                write_ev.set()

            def flush(self) -> None:
                return None

        fake_p = type("P", (), {"stdin": _FakeStdin(), "stdout": stdout_r, "pid": 12345, "poll": lambda _s: None})()
        proc.engine = fake_p
        proc.state["state"] = "up"
        demux_t = threading.Thread(target=proc._demux, args=(fake_p,), daemon=True)
        demux_t.start()

        def _send_tok(rid_v: int, tok_v: int) -> None:
            stdout_w.write(struct.pack("<II", rid_v, tok_v))
            stdout_w.flush()

        def _send_end(rid_v: int) -> None:
            stdout_w.write(struct.pack("<II6I2f", rid_v, 0xFFFFFFFF, 0, 2, 1, 0, 0, 0, 1.0, 2.0))
            stdout_w.flush()

        def _send_err(rid_v: int, msg: str) -> None:
            b = msg.encode("utf-8")
            stdout_w.write(struct.pack("<III", rid_v, 0xFFFFFFFE, len(b)) + b)
            stdout_w.flush()

        def _parse_mk_tail(pkt: bytes) -> tuple[int, int, int, bytes, bytes]:
            _, rid_v, n_ids = struct.unpack_from("<III", pkt, 0)
            off = 12 + 4 * n_ids
            _, flg, n_st = struct.unpack_from("<III", pkt, off)
            off += 12 + 4 * n_st + 20
            pos_off, plen = struct.unpack_from("<II", pkt, off)
            k_bytes = pkt[off + 8 : off + 40]
            payload = pkt[off + 40 :]
            return rid_v, flg, pos_off, k_bytes, payload

        try:
            # 1) Cold request sends full wire payload with FLAG_MONGREL_KV | FLAG_MONGREL_KV_CACHE_KEY.
            ev1 = threading.Event()
            got1: list[Any] = []
            with patch.object(proc, "ensure_awake", return_value=None):
                rid1 = proc._submit(
                    [10, 11], 8, False, 0.0, 1.0, 0, 1,
                    lambda x: (got1.append(x), ev1.set() if isinstance(x, dict) else None),
                    mongrel_kv=(0, wire), mongrel_kv_key=key_hex,
                )
            _, flg1, pos1, kb1, pl1 = _parse_mk_tail(written_pkts[-1])
            self.assertEqual(flg1, ef.FLAG_MONGREL_KV | ef.FLAG_MONGREL_KV_CACHE_KEY)
            self.assertEqual(pos1, 0)
            self.assertEqual(kb1, key_raw)
            self.assertEqual(pl1, wire)
            _send_tok(rid1, 12)
            _send_end(rid1)
            self.assertTrue(ev1.wait(timeout=2.0))
            self.assertEqual(got1[0], 12)
            self.assertIn(key_hex, proc._mk_cached_keys)

            # 2) Warm request sends ONLY the 40-byte key-only tail (payload == b"")!
            ev2 = threading.Event()
            got2: list[Any] = []
            with patch.object(proc, "ensure_awake", return_value=None):
                rid2 = proc._submit(
                    [10, 11], 8, False, 0.0, 1.0, 0, 2,
                    lambda x: (got2.append(x), ev2.set() if isinstance(x, dict) else None),
                    mongrel_kv=(0, wire), mongrel_kv_key=key_hex,
                )
            _, flg2, _, kb2, pl2 = _parse_mk_tail(written_pkts[-1])
            self.assertEqual(flg2, ef.FLAG_MONGREL_KV | ef.FLAG_MONGREL_KV_CACHE_KEY)
            self.assertEqual(kb2, key_raw)
            self.assertEqual(pl2, b"")
            _send_tok(rid2, 13)
            _send_end(rid2)
            self.assertTrue(ev2.wait(timeout=2.0))
            self.assertEqual(got2[0], 13)

            # 3) Warm request encountering engine LRU eviction (MK_CACHE_MISS) transparently retries ONCE with full payload!
            ev3 = threading.Event()
            got3: list[Any] = []
            write_ev.clear()
            with patch.object(proc, "ensure_awake", return_value=None):
                rid3 = proc._submit(
                    [10, 11], 8, False, 0.0, 1.0, 0, 3,
                    lambda x: (got3.append(x), ev3.set() if isinstance(x, dict) else None),
                    mongrel_kv=(0, wire), mongrel_kv_key=key_hex,
                )
            _, _, _, _, pl3_initial = _parse_mk_tail(written_pkts[-1])
            self.assertEqual(pl3_initial, b"")
            n_before_miss = len(written_pkts)
            write_ev.clear()
            _send_err(rid3, f"MK_CACHE_MISS:{key_hex}")
            self.assertTrue(write_ev.wait(timeout=2.0))
            self.assertEqual(len(written_pkts), n_before_miss + 1)
            rid3_retry, flg3_retry, _, kb3_retry, pl3_retry = _parse_mk_tail(written_pkts[-1])
            self.assertEqual(rid3_retry, rid3)
            self.assertEqual(flg3_retry, ef.FLAG_MONGREL_KV | ef.FLAG_MONGREL_KV_CACHE_KEY)
            self.assertEqual(kb3_retry, key_raw)
            self.assertEqual(pl3_retry, wire)
            _send_tok(rid3, 14)
            _send_end(rid3)
            self.assertTrue(ev3.wait(timeout=2.0))
            self.assertEqual(got3[0], 14)
            self.assertNotIn("error", got3[-1])
            self.assertIn(key_hex, proc._mk_cached_keys)
        finally:
            stdout_w.close()
            demux_t.join(timeout=2.0)
            stdout_r.close()

        # I5 & Issue 11: serve.inc full_slot no longer drains all pool lanes unconditionally & calls warmup_mongrelkv()!
        serve_inc = (REPO_ROOT / "engine" / "serve.inc").read_text(encoding="utf-8")
        self.assertNotIn("return (q.flags & (FLAG_THOUSAND_MINDS | FLAG_MONGREL_KV))", serve_inc)
        self.assertIn("if (q.flags & FLAG_MONGREL_KV) return !mongrel_kv_fits_loan(q);", serve_inc)
        self.assertIn("warmup_mongrelkv()", serve_inc)

    def test_decoded_cap_hints_scope8_mla9_fwht_and_stat_fast_path(self) -> None:
        """Verify MONGRELKV_MAX_DECODED_BYTES exact-min hints, scope_id=8/9/FWHT wiring, and TOCTOU-safe stat fast path."""
        import itertools
        import struct
        import threading
        import time
        from collections import OrderedDict
        from types import SimpleNamespace
        import numpy as np
        import mongrelkv as mk
        import mongrel_kv_bridge as mkb
        import engine_frontend as ef

        rng = np.random.default_rng(4242)

        # 1. MONGRELKV_MAX_BLOB_BYTES & MONGRELKV_MAX_DECODED_BYTES env overrides + exact-min ceiling hints
        self.assertEqual(mkb.resolve_max_blob_bytes(), 1024 * 1024 * 1024)
        self.assertEqual(mkb.resolve_max_decoded_bytes(), 4 * 1024 * 1024 * 1024)
        with patch.dict(os.environ, {"MONGRELKV_MAX_DECODED_BYTES": "not-an-int"}):
            with self.assertRaises(mk.MongrelKVValidationError):
                mkb.resolve_max_decoded_bytes()

        # 2. scope_id=8 (generic_global), scope_id=9 (generic_mla), and FWHT (4..7) wiring
        g8_blob = mk.encode_mkkv_v2(
            scope="generic_global",
            n_tokens=4,
            layers_kv={
                5: (
                    rng.standard_normal((4, 2, 64)).astype(np.float32),
                    rng.standard_normal((4, 2, 64)).astype(np.float32),
                ),
                11: (
                    rng.standard_normal((4, 2, 64)).astype(np.float32),
                    rng.standard_normal((4, 2, 64)).astype(np.float32),
                ),
            },
            layer_quants={
                5: mk.KvQuantKind.K_INT8_V_INT4_G32_FWHT,
                11: mk.KvQuantKind.K_INT4_V_INT4_G32_FWHT,
            },
            n_kv_heads=2,
        )
        g8_meta = mkb.inspect_mkkv_wire_metadata(g8_blob)
        self.assertEqual(g8_meta["scope"], "generic_global")
        self.assertEqual(g8_meta["scope_id"], 8)
        self.assertFalse(g8_meta["is_mla"])
        self.assertTrue(g8_meta["has_fwht"])
        self.assertEqual(g8_meta["layer_ids"], (5, 11))
        self.assertEqual(
            g8_meta["layer_quants"],
            ("k_int8_v_int4_g32_fwht", "k_int4_v_int4_g32_fwht"),
        )
        with self.assertRaises(mkb.MongrelKVRequestError):
            mkb.inspect_mkkv_wire_metadata(g8_blob, allow_kv_int4_fwht=False)

        # Exact decoded minimum for g8_blob: 2 layers * 4 tok * 2 heads * 64 dim * 2 planes * 4 bytes = 8192 bytes
        exp_g8_decoded = 2 * 4 * 2 * 64 * 2 * 4
        with patch.dict(os.environ, {"MONGRELKV_MAX_DECODED_BYTES": str(exp_g8_decoded - 1)}):
            with self.assertRaises(mkb.MongrelKVRequestError) as ctx:
                mkb.inspect_mkkv_wire_metadata(g8_blob)
            self.assertIn(f"MONGRELKV_MAX_DECODED_BYTES to at least {exp_g8_decoded}", str(ctx.exception))
        with patch.dict(os.environ, {"MONGRELKV_MAX_DECODED_BYTES": str(exp_g8_decoded)}):
            self.assertEqual(mkb.inspect_mkkv_wire_metadata(g8_blob)["scope_id"], 8)

        # scope_id=9 (generic_mla) with MLA FWHT B512 (head_dim=576)
        mla9_blob = mk.encode_mkkv_v2(
            scope="generic_mla",
            n_tokens=2,
            layers_kv={
                0: (rng.standard_normal((2, 1, 576)).astype(np.float32), None),
            },
            layer_quants={0: mk.KvQuantKind.MLA_INT4_G32_FWHT_B512},
            n_kv_heads=1,
        )
        mla9_meta = mkb.inspect_mkkv_wire_metadata(mla9_blob)
        self.assertEqual(mla9_meta["scope"], "generic_mla")
        self.assertEqual(mla9_meta["scope_id"], 9)
        self.assertTrue(mla9_meta["is_mla"])
        self.assertTrue(mla9_meta["has_fwht"])
        with self.assertRaises(mkb.MongrelKVRequestError):
            mkb.inspect_mkkv_wire_metadata(mla9_blob, allow_mla_int4_fwht=False)

        # Exact decoded minimum for MLA9 (1 plane!): 1 * 2 * 1 * 576 * 1 * 4 = 4608 bytes
        exp_mla9_decoded = 2 * 576 * 4
        with patch.dict(os.environ, {"MONGRELKV_MAX_DECODED_BYTES": str(exp_mla9_decoded - 1)}):
            with self.assertRaises(mkb.MongrelKVRequestError) as ctx:
                mkb.inspect_mkkv_wire_metadata(mla9_blob)
            self.assertIn(f"MONGRELKV_MAX_DECODED_BYTES to at least {exp_mla9_decoded}", str(ctx.exception))

        # PageStore.register reports exact MONGRELKV_MAX_BLOB_BYTES minimum hint when cap exceeded
        with tempfile.TemporaryDirectory() as td:
            pages = Path(td)
            pol = mkb.MongrelKVServerPolicy.from_cli(
                allowed_dir=str(pages),
                supported_arch="qwen4",
                pack_dir=None,
                cap=4096,
            )
            store = mkb.MongrelKVPageStore()
            with patch.dict(os.environ, {"MONGRELKV_MAX_BLOB_BYTES": str(len(g8_blob) - 1)}):
                with self.assertRaises(mkb.MongrelKVRequestError) as ctx:
                    store.register(g8_blob, policy=pol)
                self.assertIn(
                    f"MONGRELKV_MAX_BLOB_BYTES to at least {len(g8_blob)}",
                    str(ctx.exception),
                )

        # 3. TOCTOU-safe stat-verified hydrated-first fast path + lazy wire_loader retry
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pages = root / "pages"
            pages.mkdir()
            mhsp_wire = _build_qwen4_mhsp_blob(
                n_pos=8, quant=HybridRecurrentQuant.INT8_G32
            )
            page_path = pages / "warm.mhsp"
            page_path.write_bytes(mhsp_wire)
            expected_sha = hashlib.sha256(mhsp_wire).hexdigest()

            pol = mkb.MongrelKVServerPolicy.from_cli(
                allowed_dir=str(pages),
                supported_arch="qwen4",
                pack_dir=None,
                cap=4096,
            )
            mcache = mkb.MongrelKVMetadataCache(immutable_page_cache=False)
            warm_keys: set[str] = set()

            req_body = {
                "messages": [{"role": "user", "content": "hi"}],
                "mongrel_kv": {"page": "warm.mhsp"},
            }

            # Cold load reads disk, populates path_meta, hydrated_key_checker is False.
            prep1 = mkb.prepare_mongrel_kv_request(
                req_body,
                pol,
                model_key="qwen4-test",
                messages=req_body["messages"],
                num_prompt_tokens=8,
                is_chat=True,
                metadata_cache=mcache,
                hydrated_key_checker=lambda k: k in warm_keys,
            )
            self.assertIsNotNone(prep1)
            self.assertEqual(prep1.page_sha256, expected_sha)
            self.assertEqual(prep1.wire_bytes, mhsp_wire)
            self.assertFalse(prep1.stat_fast_path_hit)
            self.assertIsNone(prep1.wire_loader)
            self.assertEqual(mcache.stat_fast_path_hits, 0)

            # Still unhydrated -> hydrated-first gate MUST NOT skip disk read!
            prep_unhydrated = mkb.prepare_mongrel_kv_request(
                req_body,
                pol,
                model_key="qwen4-test",
                messages=req_body["messages"],
                num_prompt_tokens=8,
                is_chat=True,
                metadata_cache=mcache,
                hydrated_key_checker=lambda k: k in warm_keys,
            )
            self.assertFalse(prep_unhydrated.stat_fast_path_hit)
            self.assertEqual(mcache.stat_fast_path_hits, 0)

            # Engine caches hydrated key -> warm request takes stat-verified hydrated-first fast path
            # with ZERO disk content reads and ZERO SHA-256 hashing!
            warm_keys.add(expected_sha)
            with patch.object(
                mkb,
                "_read_confined_leaf_with_id",
                side_effect=AssertionError("must not read disk bytes on stat-verified fast hit"),
            ):
                prep2 = mkb.prepare_mongrel_kv_request(
                    req_body,
                    pol,
                    model_key="qwen4-test",
                    messages=req_body["messages"],
                    num_prompt_tokens=8,
                    is_chat=True,
                    metadata_cache=mcache,
                    hydrated_key_checker=lambda k: k in warm_keys,
                )
            self.assertTrue(prep2.stat_fast_path_hit)
            self.assertEqual(prep2.page_sha256, expected_sha)
            self.assertEqual(prep2.wire_bytes, b"")
            self.assertIsNotNone(prep2.wire_loader)
            self.assertEqual(mcache.stat_fast_path_hits, 1)

            # Lazy wire_loader returns exact verified bytes when invoked (e.g. on MK_CACHE_MISS).
            self.assertEqual(prep2.wire_loader(), mhsp_wire)

            # Per-request constraint mismatch still fails closed on stat-fast hit.
            bad_req = {
                "messages": [{"role": "user", "content": "hi"}],
                "mongrel_kv": {"page": "warm.mhsp", "expected_sha256": "0" * 64},
            }
            with self.assertRaises(mkb.MongrelKVRequestError):
                mkb.prepare_mongrel_kv_request(
                    bad_req,
                    pol,
                    model_key="qwen4-test",
                    messages=bad_req["messages"],
                    num_prompt_tokens=8,
                    is_chat=True,
                    metadata_cache=mcache,
                    hydrated_key_checker=lambda k: k in warm_keys,
                )

            # ctime change (chmod) MUST evict stale path-meta and re-read from disk!
            os.chmod(page_path, 0o640)
            evict_before = mcache.stat_stale_evictions
            prep3 = mkb.prepare_mongrel_kv_request(
                req_body,
                pol,
                model_key="qwen4-test",
                messages=req_body["messages"],
                num_prompt_tokens=8,
                is_chat=True,
                metadata_cache=mcache,
                hydrated_key_checker=lambda k: k in warm_keys,
            )
            self.assertFalse(prep3.stat_fast_path_hit)
            self.assertEqual(mcache.stat_stale_evictions, evict_before + 1)

            # MONGRELKV_STRICT_DISK_REVERIFY=1 bypasses stat-fast; malformed value fails closed.
            with patch.dict(os.environ, {"MONGRELKV_STRICT_DISK_REVERIFY": "tru"}):
                with self.assertRaises(mkb.MongrelKVRequestError):
                    mkb.prepare_mongrel_kv_request(
                        req_body,
                        pol,
                        model_key="qwen4-test",
                        messages=req_body["messages"],
                        num_prompt_tokens=8,
                        is_chat=True,
                        metadata_cache=mcache,
                        hydrated_key_checker=lambda k: k in warm_keys,
                    )
            with patch.dict(os.environ, {"MONGRELKV_STRICT_DISK_REVERIFY": "1"}):
                hits_before = mcache.stat_fast_path_hits
                prep4 = mkb.prepare_mongrel_kv_request(
                    req_body,
                    pol,
                    model_key="qwen4-test",
                    messages=req_body["messages"],
                    num_prompt_tokens=8,
                    is_chat=True,
                    metadata_cache=mcache,
                    hydrated_key_checker=lambda k: k in warm_keys,
                )
                self.assertFalse(prep4.stat_fast_path_hit)
                self.assertEqual(mcache.stat_fast_path_hits, hits_before)

            # Symlink replacement fails closed immediately on stat path!
            outside = root / "outside.mhsp"
            outside.write_bytes(mhsp_wire)
            page_path.unlink()
            page_path.symlink_to(outside)
            with self.assertRaises(mkb.MongrelKVRequestError):
                mkb.prepare_mongrel_kv_request(
                    req_body,
                    pol,
                    model_key="qwen4-test",
                    messages=req_body["messages"],
                    num_prompt_tokens=8,
                    is_chat=True,
                    metadata_cache=mcache,
                    hydrated_key_checker=lambda k: k in warm_keys,
                )

            # 4. EngineProc._submit with 4-tuple (stat-fast empty wire_bytes + lazy wire_loader):
            #    uses key-only frame when warm, and lazily calls wire_loader() on MK_CACHE_MISS!
            page_path.unlink()
            page_path.write_bytes(mhsp_wire)
            loader_calls = [0]

            def _counting_loader() -> bytes:
                loader_calls[0] += 1
                return mhsp_wire

            with patch.object(ef.EngineProc, "_supervise", return_value=None):
                proc = ef.EngineProc(["/bin/false"], default_stops=[1, 2])
            proc._mk_cached_keys = OrderedDict([(expected_sha, None)])
            self.assertTrue(proc.has_cached_mongrel_kv_key(expected_sha))
            self.assertFalse(proc.has_cached_mongrel_kv_key("0" * 64))

            written: list[bytes] = []
            write_ev = threading.Event()

            class _FakeStdin:
                def write(self, data: bytes) -> None:
                    written.append(bytes(data))
                    write_ev.set()
                def flush(self) -> None:
                    return None

            r_fd, w_fd = os.pipe()
            stdout_r = os.fdopen(r_fd, "rb", buffering=0)
            stdout_w = os.fdopen(w_fd, "wb", buffering=0)
            fake_p = type("P", (), {"stdin": _FakeStdin(), "stdout": stdout_r, "pid": 12346, "poll": lambda _s: None})()
            proc.engine = fake_p
            proc.state["state"] = "up"
            demux_t = threading.Thread(target=proc._demux, args=(fake_p,), daemon=True)
            demux_t.start()
            try:
                ev_ok = threading.Event()
                got_ok: list[Any] = []
                with patch.object(proc, "ensure_awake", return_value=None):
                    rid = proc._submit(
                        [10, 11], 8, False, 0.0, 1.0, 0, 1,
                        lambda x: (got_ok.append(x), ev_ok.set() if isinstance(x, dict) else None),
                        mongrel_kv=(0, b"", expected_sha, _counting_loader),
                    )
                # Initial send is key-only, so wire_loader was NOT invoked!
                self.assertEqual(loader_calls[0], 0)
                # Simulate engine eviction -> MK_CACHE_MISS triggers lazy wire_loader() once!
                write_ev.clear()
                err_b = f"MK_CACHE_MISS:{expected_sha}".encode("utf-8")
                stdout_w.write(struct.pack("<III", rid, 0xFFFFFFFE, len(err_b)) + err_b)
                stdout_w.flush()
                self.assertTrue(write_ev.wait(timeout=2.0))
                self.assertEqual(loader_calls[0], 1)
                self.assertIn(mhsp_wire, written[-1])
                stdout_w.write(struct.pack("<II", rid, 15))
                stdout_w.write(struct.pack("<II6I2f", rid, 0xFFFFFFFF, 0, 2, 1, 0, 0, 0, 1.0, 2.0))
                stdout_w.flush()
                self.assertTrue(ev_ok.wait(timeout=2.0))
                self.assertEqual(got_ok[0], 15)
            finally:
                stdout_w.close()
                demux_t.join(timeout=2.0)
                stdout_r.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
