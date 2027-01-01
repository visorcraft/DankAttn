// Single-translation-unit implementation consuming canonical <mongrelkv.h>.
#define MONGRELKV_IMPLEMENTATION
#include "mongrelkv.h"

#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <thread>

#if defined(__APPLE__)
#include <dispatch/dispatch.h>
#endif

namespace dankattn::mongrelkv {

struct HydratedQwen4CacheEntry {
  struct QsaLayer {
    uint32_t lid = 0;
    std::vector<uint16_t> k_bf16;
    std::vector<uint16_t> v_bf16;
    std::vector<int8_t> k_q8;
    std::vector<uint16_t> k_scales;
    std::vector<int8_t> v_q8;
    std::vector<uint16_t> v_scales;
    std::vector<uint16_t> rawk_bf16;
    std::vector<float> bk_f32;
    uint32_t n_pool = 0;
  };
  struct GdnLayer {
    uint32_t lid = 0;
    std::vector<float> conv_f32;
    std::vector<float> state_f32;
  };

  uint32_t version = 0;
  uint32_t n_pos = 0;
  uint32_t ple_index = 0;
  bool kv8 = false;
  bool mtp_present = false;
  std::vector<uint32_t> tok_hist;
  std::vector<float> ple_conv_f32;
  std::vector<float> h_last_row_f32;
  std::vector<QsaLayer> qsa;
  std::vector<GdnLayer> gdn;
  size_t total_bytes = 0;
};

namespace {

inline void set_err(std::string* out, const std::string& msg) {
  if (out) *out = msg;
}

inline uint64_t geom_signature(const Qwen4Geometry& g) {
  uint64_t h = 1469598103934665603ull;
  auto mix = [&](uint64_t v) {
    h ^= v;
    h *= 1099511628211ull;
  };
  mix(g.H); mix(g.HC); mix(g.nL); mix(g.vocab);
  mix(g.nkv); mix(g.hd); mix(g.ihd); mix(g.ratio);
  mix(g.nk); mix(g.nv); mix(g.dk); mix(g.dv);
  mix(g.dconv); mix(g.ple_conv_k); mix(g.ple_ngram);
  for (uint8_t b : g.is_attn) mix(b);
  mix(0xFF01u);
  for (uint8_t b : g.is_ple) mix(b);
  return h;
}

inline size_t env_size_or(const char* name, size_t fallback, size_t scale) {
  const char* raw = std::getenv(name);
  if (!raw || !*raw) return fallback;
  char* end = nullptr;
  const unsigned long long v = std::strtoull(raw, &end, 10);
  if (end == raw || (end && *end != '\0')) return fallback;
  if (scale > 1u && v > (std::numeric_limits<size_t>::max() / scale)) return fallback;
  return static_cast<size_t>(v) * scale;
}

#if DANKATTN_HAS_MONGRELKV

struct MhspGuard {
  mk_mhsp_page_t page{};
  bool valid = false;
  ~MhspGuard() {
    if (valid) mk_mhsp_page_free(&page);
  }
};

struct ChspGuard {
  mk_chsp_page_t page{};
  bool valid = false;
  ~ChspGuard() {
    if (valid) mk_chsp_page_free(&page);
  }
};

struct MkkvGuard {
  mk_mkkv_page_t page{};
  bool valid = false;
  ~MkkvGuard() {
    if (valid) mk_mkkv_page_free(&page);
  }
};

inline bool all_finite(const float* p, size_t n) {
  for (size_t i = 0; i < n; ++i) {
    if (!std::isfinite(p[i])) return false;
  }
  return true;
}

template <typename Fn>
void parallel_for_items(size_t count, Fn&& fn) {
  if (count == 0u) return;
  if (count == 1u) {
    fn(0u);
    return;
  }
#if defined(__APPLE__)
  struct Ctx {
    Fn* f;
  };
  Ctx ctx{&fn};
  dispatch_apply_f(count, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &ctx,
                   [](void* p, size_t idx) { (*static_cast<Ctx*>(p)->f)(idx); });
#else
  const unsigned hw = std::thread::hardware_concurrency();
  const size_t n_threads = std::min<size_t>(count, std::max<size_t>(1u, size_t(hw ? hw : 4u)));
  if (n_threads <= 1u) {
    for (size_t i = 0; i < count; ++i) fn(i);
    return;
  }
  std::atomic<size_t> next_idx{0u};
  struct JoinAll {
    std::vector<std::thread> threads;
    ~JoinAll() {
      for (auto& t : threads) {
        if (t.joinable()) t.join();
      }
    }
  } pool;
  pool.threads.reserve(n_threads - 1u);
  auto worker = [&]() {
    while (true) {
      const size_t i = next_idx.fetch_add(1u, std::memory_order_relaxed);
      if (i >= count) break;
      fn(i);
    }
  };
  for (size_t t = 0; t + 1u < n_threads; ++t) {
    pool.threads.emplace_back(worker);
  }
  worker();
#endif
}

// Convert MHSP F16 or Q8_0 wire KV bytes directly into DankAttn's BF16 Kc or vperm'd Vc layout
// without materializing a full-layer FP32 tensor.
bool pack_wire_kv_to_bf16(const uint8_t* wire,
                          size_t wire_len,
                          uint8_t kv_type,
                          uint32_t n_pos,
                          uint32_t nkv,
                          uint32_t hd,
                          bool apply_vperm,
                          std::vector<uint16_t>& dst,
                          std::string* out_err) {
  if (!wire || hd == 0u || (apply_vperm && (hd % 32u) != 0u)) {
    set_err(out_err, "invalid MHSP KV wire buffer or head_dim");
    return false;
  }
  const size_t rows = size_t(n_pos) * nkv;
  const size_t total = rows * hd;
  if (kv_type == MK_HYBRID_KV_F16) {
    if (wire_len != total * 2u) {
      set_err(out_err, "MHSP F16 KV wire byte length mismatch");
      return false;
    }
    dst.resize(total);
    for (size_t row = 0; row < rows; ++row) {
      const uint8_t* src_r = wire + row * hd * 2u;
      uint16_t* dst_r = dst.data() + row * hd;
      for (uint32_t d = 0; d < hd; ++d) {
        const uint16_t f16_bits =
            uint16_t(src_r[d * 2u]) | (uint16_t(src_r[d * 2u + 1u]) << 8u);
        float v = 0.0f;
        if (mk_f16_to_f32_finite(f16_bits, &v) != MK_OK) {
          set_err(out_err, "non-finite FP16 value during direct BF16 KV packing");
          return false;
        }
        uint16_t bf = 0;
        if (mk_f32_to_bf16_finite(v, &bf) != MK_OK) {
          set_err(out_err, "non-finite value or BF16 overflow during KV packing");
          return false;
        }
        dst_r[apply_vperm ? vperm(d) : d] = bf;
      }
    }
    return true;
  }
  if (kv_type == MK_HYBRID_KV_Q8_0) {
    if ((hd % 32u) != 0u) {
      set_err(out_err, "MHSP Q8_0 KV requires head_dim to be a multiple of 32");
      return false;
    }
    const size_t total_blocks = rows * size_t(hd / 32u);
    if (wire_len != total_blocks * 34u) {
      set_err(out_err, "MHSP Q8_0 KV wire byte length mismatch");
      return false;
    }
    dst.resize(total);
    for (size_t b = 0; b < total_blocks; ++b) {
      const uint8_t* blk = wire + b * 34u;
      const uint16_t s_bits = uint16_t(blk[0]) | (uint16_t(blk[1]) << 8u);
      float scale = 0.0f;
      if (mk_f16_to_f32_finite(s_bits, &scale) != MK_OK) {
        set_err(out_err, "non-finite FP16 scale during direct Q8_0->BF16 KV packing");
        return false;
      }
      uint16_t* dst_blk = dst.data() + b * 32u;
      const uint8_t* q_src = blk + 2u;
      for (uint32_t j = 0; j < 32u; ++j) {
        int8_t qv = 0;
        std::memcpy(&qv, q_src + j, 1u);
        uint16_t bf = 0;
        if (mk_f32_to_bf16_finite(float(qv) * scale, &bf) != MK_OK) {
          set_err(out_err, "non-finite value or BF16 overflow during Q8_0->BF16 KV packing");
          return false;
        }
        dst_blk[apply_vperm ? vperm(j) : j] = bf;
      }
    }
    return true;
  }
  set_err(out_err, "unsupported MHSP wire kv_type");
  return false;
}

// Convert MHSP F16 or Q8_0 wire KV bytes directly into DankAttn's kv8 (Q8_0) layout
// matching attn.metal:116-125 without materializing a full-layer FP32 tensor:
//   data:   [n_pos][nkv][hd] int8 (with vperm(d) for Vc, staying inside each 32-dim group)
//   scales: [n_pos][nkv][hd / 32] IEEE-754 FP16 (written after kv_cap * nkv * hd bytes)
bool pack_wire_kv_to_kv8(const uint8_t* wire,
                         size_t wire_len,
                         uint8_t kv_type,
                         uint32_t n_pos,
                         uint32_t nkv,
                         uint32_t hd,
                         bool apply_vperm,
                         std::vector<int8_t>& out_q,
                         std::vector<uint16_t>& out_scales,
                         std::string* out_err) {
  if (!wire || hd == 0u || (hd % 32u) != 0u) {
    set_err(out_err, "kv8 packing requires head_dim to be a non-zero multiple of 32");
    return false;
  }
  const uint32_t ng = hd / 32u;
  const size_t rows = size_t(n_pos) * nkv;
  const size_t total_blocks = rows * ng;

  if (kv_type == MK_HYBRID_KV_Q8_0) {
    if (wire_len != total_blocks * 34u) {
      set_err(out_err, "MHSP Q8_0 KV wire byte length mismatch");
      return false;
    }
    out_q.resize(rows * hd);
    out_scales.resize(total_blocks);
    for (size_t b = 0; b < total_blocks; ++b) {
      const uint8_t* blk = wire + b * 34u;
      const uint16_t s_bits = uint16_t(blk[0]) | (uint16_t(blk[1]) << 8u);
      if ((s_bits & 0x7C00u) == 0x7C00u) {
        set_err(out_err, "non-finite FP16 scale during direct kv8 KV packing");
        return false;
      }
      out_scales[b] = s_bits;
      int8_t* dst_blk = out_q.data() + b * 32u;
      if (!apply_vperm) {
        std::memcpy(dst_blk, blk + 2u, 32u);
      } else {
        const uint8_t* q_src = blk + 2u;
        for (uint32_t j = 0; j < 32u; ++j) {
          int8_t qv = 0;
          std::memcpy(&qv, q_src + j, 1u);
          dst_blk[vperm(j)] = qv;
        }
      }
    }
    return true;
  }

  if (kv_type == MK_HYBRID_KV_F16) {
    if (wire_len != rows * hd * 2u) {
      set_err(out_err, "MHSP F16 KV wire byte length mismatch");
      return false;
    }
    out_q.resize(rows * hd);
    out_scales.resize(total_blocks);
    for (size_t b = 0; b < total_blocks; ++b) {
      float vals[32];
      float amax = 0.0f;
      const uint8_t* f16_blk = wire + b * 64u;
      for (uint32_t j = 0; j < 32u; ++j) {
        const uint16_t bits =
            uint16_t(f16_blk[j * 2u]) | (uint16_t(f16_blk[j * 2u + 1u]) << 8u);
        float v = 0.0f;
        if (mk_f16_to_f32_finite(bits, &v) != MK_OK) {
          set_err(out_err, "non-finite FP16 value during kv8 KV packing");
          return false;
        }
        vals[j] = v;
        const float av = std::fabs(v);
        if (av > amax) amax = av;
      }
      const float raw_scale = std::min(amax / 127.0f, 65504.0f);
      uint16_t s_f16 = 0;
      if (mk_f32_to_f16_finite(raw_scale, &s_f16) != MK_OK) {
        set_err(out_err, "FP16 scale overflow during kv8 KV packing");
        return false;
      }
      float sd = mk_f16_to_f32(s_f16);
      if (amax > 0.0f && sd == 0.0f) {
        s_f16 = 0x0001u;
        sd = mk_f16_to_f32(s_f16);
      }
      out_scales[b] = s_f16;
      int8_t* dst_blk = out_q.data() + b * 32u;
      for (uint32_t j = 0; j < 32u; ++j) {
        int q = 0;
        if (sd > 0.0f) {
          const float scaled = std::rint(vals[j] / sd);
          const float clamped = std::max(-127.0f, std::min(127.0f, scaled));
          q = static_cast<int>(clamped);
        }
        dst_blk[apply_vperm ? vperm(j) : j] = static_cast<int8_t>(q);
      }
    }
    return true;
  }

  set_err(out_err, "unsupported MHSP wire kv_type");
  return false;
}

inline uint16_t read_u16_le(const uint8_t* p) {
  return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8u);
}

inline uint32_t read_u32_le(const uint8_t* p) {
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8u) |
         (static_cast<uint32_t>(p[2]) << 16u) | (static_cast<uint32_t>(p[3]) << 24u);
}

inline std::string format_mkkv_limit_hint(const char* env_name, uint64_t required_bytes) {
  constexpr uint64_t kHardMaxConfigurable = 1ull << 40;
  if (required_bytes > kHardMaxConfigurable) {
    return "exceeds hard maximum " + std::to_string(kHardMaxConfigurable) + " bytes";
  }
  return std::string("set ") + env_name + " to at least " +
         std::to_string(required_bytes) + " to override";
}

// Compute exact full-page FP32 decoded byte requirement from an MKKV v1/v2 header and
// layer descriptors (supports scope_id=8 generic_global, scope_id=9 generic_mla, FWHT 4..7).
bool compute_mkkv_required_decoded_bytes(const uint8_t* wire,
                                         size_t wire_len,
                                         uint64_t* out_decoded) {
  if (!wire || !out_decoded || wire_len < 20u) return false;
  if (std::memcmp(wire, "MKKV", 4u) != 0) return false;
  const uint16_t version = read_u16_le(wire + 4u);
  const uint8_t scope_id = wire[6u];
  const uint16_t n_kv_heads = read_u16_le(wire + 10u);
  const uint32_t n_tokens = read_u32_le(wire + 12u);
  const uint16_t n_layers = read_u16_le(wire + 16u);
  if ((version != 1u && version != 2u) || n_kv_heads == 0u || n_tokens == 0u || n_layers == 0u) {
    return false;
  }
  const size_t desc_size = (version == 1u) ? 22u : 24u;
  const uint64_t planes = (scope_id == 9u) ? 1ull : 2ull;
  size_t pos = 20u;
  uint64_t total = 0ull;
  for (uint16_t i = 0; i < n_layers; ++i) {
    if (pos + desc_size > wire_len) return false;
    const uint16_t hd = read_u16_le(wire + pos + 2u);
    const size_t lens_off = (version == 1u) ? 6u : 8u;
    const uint32_t k_len = read_u32_le(wire + pos + lens_off);
    const uint32_t v_len = read_u32_le(wire + pos + lens_off + 4u);
    const uint32_t ks_len = read_u32_le(wire + pos + lens_off + 8u);
    const uint32_t vs_len = read_u32_le(wire + pos + lens_off + 12u);
    pos += desc_size;
    const uint64_t payload_bytes =
        static_cast<uint64_t>(k_len) + static_cast<uint64_t>(v_len) +
        static_cast<uint64_t>(ks_len) + static_cast<uint64_t>(vs_len);
    if (payload_bytes > wire_len - pos) return false;
    pos += static_cast<size_t>(payload_bytes);
    if (hd == 0u) return false;
    const uint64_t per_tok = static_cast<uint64_t>(n_kv_heads) * static_cast<uint64_t>(hd);
    if (per_tok > (std::numeric_limits<uint64_t>::max() / (planes * 4ull))) return false;
    const uint64_t row_bytes = per_tok * planes * 4ull;
    if (static_cast<uint64_t>(n_tokens) > (std::numeric_limits<uint64_t>::max() / row_bytes)) {
      return false;
    }
    const uint64_t layer_decoded = static_cast<uint64_t>(n_tokens) * row_bytes;
    if (layer_decoded > std::numeric_limits<uint64_t>::max() - total) return false;
    total += layer_decoded;
  }
  if (pos != wire_len) return false;
  *out_decoded = total;
  return true;
}

bool validate_mkkv_wire_fail_closed(const uint8_t* wire,
                                    size_t wire_len,
                                    std::string* out_err,
                                    bool strict_bolt_geometry = false,
                                    MkkvWireSummary* out_summary = nullptr) {
  size_t max_blob = MK_MAX_PAGE_BYTES;
  const mk_status_t st_b = mk_resolve_max_page_bytes(&max_blob);
  if (st_b != MK_OK) {
    set_err(out_err, std::string("invalid MONGRELKV_MAX_BLOB_BYTES: ") + mk_status_str(st_b));
    return false;
  }
  size_t max_decoded = MK_MAX_DECODED_BYTES;
  const mk_status_t st_d = mk_resolve_max_decoded_bytes(&max_decoded);
  if (st_d != MK_OK) {
    set_err(out_err, std::string("invalid MONGRELKV_MAX_DECODED_BYTES: ") + mk_status_str(st_d));
    return false;
  }
  if (wire_len > max_blob) {
    set_err(out_err, "invalid MKKV payload: blob length " + std::to_string(wire_len) +
                         " exceeds " + std::to_string(max_blob) + " bytes (" +
                         format_mkkv_limit_hint("MONGRELKV_MAX_BLOB_BYTES",
                                                static_cast<uint64_t>(wire_len)) +
                         ")");
    return false;
  }
  MkkvGuard mg;
  const mk_status_t st =
      mk_mkkv_parse(wire, wire_len, strict_bolt_geometry ? 1 : 0, &mg.page);
  if (st != MK_OK) {
    if (st == MK_ERR_SIZE_LIMIT) {
      uint64_t req_decoded = 0ull;
      if (compute_mkkv_required_decoded_bytes(wire, wire_len, &req_decoded) &&
          req_decoded > static_cast<uint64_t>(max_decoded)) {
        set_err(out_err, "invalid MKKV payload: decoded FP32 size " +
                             std::to_string(req_decoded) + " exceeds " +
                             std::to_string(max_decoded) + " bytes (" +
                             format_mkkv_limit_hint("MONGRELKV_MAX_DECODED_BYTES", req_decoded) +
                             ")");
        return false;
      }
    }
    set_err(out_err, std::string("invalid MKKV payload: ") + mk_status_str(st));
    return false;
  }
  mg.valid = true;
  if (out_summary) {
    MkkvWireSummary s{};
    s.version = mg.page.version;
    s.scope_id = static_cast<uint8_t>(mg.page.scope);
    s.is_mla = (mg.page.scope == MK_SCOPE_GENERIC_MLA);
    s.n_kv_heads = mg.page.n_kv_heads;
    s.n_tokens = mg.page.n_tokens;
    s.n_layers = mg.page.n_layers;
    const uint64_t planes = s.is_mla ? 1ull : 2ull;
    for (size_t i = 0; i < mg.page.n_layers; ++i) {
      const auto& lv = mg.page.layers[i];
      if (lv.quant == MK_MKKV_QUANT_K_INT8_V_INT4_G32_FWHT ||
          lv.quant == MK_MKKV_QUANT_K_INT4_V_INT4_G32_FWHT ||
          lv.quant == MK_MKKV_QUANT_MLA_INT4_G32_FWHT ||
          lv.quant == MK_MKKV_QUANT_MLA_INT4_G32_FWHT_B512) {
        s.has_fwht = true;
      }
      s.decoded_fp32_bytes += static_cast<uint64_t>(mg.page.n_tokens) *
                              static_cast<uint64_t>(mg.page.n_kv_heads) *
                              static_cast<uint64_t>(lv.head_dim) * planes * 4ull;
    }
    *out_summary = s;
  }
  return true;
}

bool validate_chsp_wire_fail_closed(const uint8_t* wire, size_t wire_len, std::string* out_err) {
  ChspGuard cg;
  const mk_status_t st = mk_chsp_decode(wire, wire_len, &cg.page);
  if (st != MK_OK) {
    set_err(out_err, std::string("invalid CHSP payload: ") + mk_status_str(st));
    return false;
  }
  cg.valid = true;
  return true;
}

#endif  // DANKATTN_HAS_MONGRELKV

#if DANKATTN_HAS_MONGRELKV
bool validate_and_commit_entry(const Qwen4Geometry& geom,
                               const Qwen4SlotView& slot,
                               const HydratedQwen4CacheEntry& entry,
                               uint32_t pos_offset,
                               size_t suffix_len,
                               HydratedQwen4Info* out_info,
                               std::string* out_err) {
  if (pos_offset != 0u) {
    set_err(out_err, "non-zero pos_offset is unsupported for MHSP hybrid recurrent-state pages");
    return false;
  }
  if (slot.kv8 != entry.kv8) {
    set_err(out_err, "cached hydrated MHSP kv8 layout mismatch");
    return false;
  }
  const uint32_t n_pos = entry.n_pos;
  if (geom.nL == 0 || geom.is_attn.size() != geom.nL || geom.is_ple.size() != geom.nL ||
      slot.layers.size() != geom.nL) {
    set_err(out_err, "Qwen4 slot geometry or view vector size mismatch");
    return false;
  }
  if (n_pos == 0 || geom.cap < 9u || size_t(n_pos) > size_t(geom.cap) - 9u ||
      suffix_len > size_t(geom.cap) - 9u - size_t(n_pos)) {
    set_err(out_err, "MHSP n_pos + prompt suffix exceeds serving context capacity");
    return false;
  }
  if (n_pos > slot.kv_cap) {
    set_err(out_err, "MHSP n_pos exceeds allocated Qwen4 KV buffer capacity");
    return false;
  }
  if (entry.ple_index >= geom.nL || !geom.is_ple[entry.ple_index]) {
    set_err(out_err, "cached MHSP ple_index mismatches loaded Qwen4 pack PLE layer");
    return false;
  }
  const auto& ple_view = slot.layers[entry.ple_index];
  const size_t ple_elems = entry.ple_conv_f32.size();
  if (!ple_view.plehist || ple_view.plehist_bytes < 2u * ple_elems * sizeof(float)) {
    set_err(out_err, "target Qwen4 PLE history buffer is null or too small");
    return false;
  }
  const size_t nextn_elems = entry.h_last_row_f32.size();
  if (slot.h_last_row && slot.h_last_row_bytes < nextn_elems * sizeof(float)) {
    set_err(out_err, "target Qwen4 h_last_row buffer is too small");
    return false;
  }

  const size_t kv_elems = size_t(n_pos) * geom.nkv * geom.hd;
  const size_t kv_min_bytes = slot.kv8
      ? size_t(slot.kv_cap) * geom.nkv * geom.hd +
            size_t(n_pos) * geom.nkv * (geom.hd / 32u) * sizeof(uint16_t)
      : kv_elems * sizeof(uint16_t);
  for (const auto& sq : entry.qsa) {
    if (sq.lid >= geom.nL || !geom.is_attn[sq.lid]) {
      set_err(out_err, "cached MHSP QSA layer_id mismatches loaded Qwen4 pack");
      return false;
    }
    const Qwen4LayerView& lv = slot.layers[sq.lid];
    if (!lv.Kc || !lv.Vc || lv.Kc_bytes < kv_min_bytes || lv.Vc_bytes < kv_min_bytes) {
      set_err(out_err, "target Qwen4 Kc/Vc buffer is null or too small");
      return false;
    }
    if (!lv.rawk || lv.rawk_bytes < sq.rawk_bf16.size() * sizeof(uint16_t)) {
      set_err(out_err, "target Qwen4 rawk buffer is null or too small");
      return false;
    }
    if (!lv.bk || lv.bk_bytes < sq.bk_f32.size() * sizeof(float)) {
      set_err(out_err, "target Qwen4 bk buffer is null or too small");
      return false;
    }
  }
  for (const auto& sg : entry.gdn) {
    if (sg.lid >= geom.nL || geom.is_attn[sg.lid]) {
      set_err(out_err, "cached MHSP GDN layer_id mismatches loaded Qwen4 pack");
      return false;
    }
    const Qwen4LayerView& lv = slot.layers[sg.lid];
    if (!lv.S || lv.S_bytes < sg.state_f32.size() * sizeof(float) ||
        !lv.convh || lv.convh_bytes < 2u * sg.conv_f32.size() * sizeof(float)) {
      set_err(out_err, "target Qwen4 GDN S or convh buffer is null or too small");
      return false;
    }
  }

  // Phase 2: Atomic parallel memcpy commit into target slot buffers (disjoint layers).
  parallel_for_items(entry.qsa.size(), [&](size_t idx) {
    const auto& sq = entry.qsa[idx];
    const Qwen4LayerView& lv = slot.layers[sq.lid];
    if (slot.kv8) {
      const size_t stride_bytes = size_t(slot.kv_cap) * geom.nkv * geom.hd;
      std::memcpy(lv.Kc, sq.k_q8.data(), sq.k_q8.size());
      std::memcpy(static_cast<uint8_t*>(lv.Kc) + stride_bytes,
                  sq.k_scales.data(), sq.k_scales.size() * sizeof(uint16_t));
      std::memcpy(lv.Vc, sq.v_q8.data(), sq.v_q8.size());
      std::memcpy(static_cast<uint8_t*>(lv.Vc) + stride_bytes,
                  sq.v_scales.data(), sq.v_scales.size() * sizeof(uint16_t));
    } else {
      std::memcpy(lv.Kc, sq.k_bf16.data(), sq.k_bf16.size() * sizeof(uint16_t));
      std::memcpy(lv.Vc, sq.v_bf16.data(), sq.v_bf16.size() * sizeof(uint16_t));
    }
    std::memcpy(lv.rawk, sq.rawk_bf16.data(), sq.rawk_bf16.size() * sizeof(uint16_t));
    if (!sq.bk_f32.empty()) {
      std::memcpy(lv.bk, sq.bk_f32.data(), sq.bk_f32.size() * sizeof(float));
    }
    const size_t bk_used_bytes = sq.bk_f32.size() * sizeof(float);
    if (lv.bk_bytes > bk_used_bytes) {
      const size_t pad_bytes = std::min<size_t>(
          lv.bk_bytes - bk_used_bytes, size_t(128u) * geom.ihd * sizeof(float));
      std::memset(reinterpret_cast<uint8_t*>(lv.bk) + bk_used_bytes, 0, pad_bytes);
    }
  });

  parallel_for_items(entry.gdn.size(), [&](size_t idx) {
    const auto& sg = entry.gdn[idx];
    const Qwen4LayerView& lv = slot.layers[sg.lid];
    std::memcpy(lv.S, sg.state_f32.data(), sg.state_f32.size() * sizeof(float));
    std::memcpy(lv.convh, sg.conv_f32.data(), sg.conv_f32.size() * sizeof(float));
    std::memset(lv.convh + sg.conv_f32.size(), 0, sg.conv_f32.size() * sizeof(float));
  });

  std::memcpy(ple_view.plehist, entry.ple_conv_f32.data(), ple_elems * sizeof(float));
  std::memset(ple_view.plehist + ple_elems, 0, ple_elems * sizeof(float));

  if (slot.h_last_row) {
    std::memcpy(slot.h_last_row, entry.h_last_row_f32.data(), nextn_elems * sizeof(float));
  }

  if (out_info) {
    out_info->version = entry.version;
    out_info->n_pos = n_pos;
    out_info->populated_qsa = uint32_t(entry.qsa.size());
    out_info->populated_gdn = uint32_t(entry.gdn.size());
    out_info->mtp_present = entry.mtp_present;
    out_info->tok_hist = entry.tok_hist;
  }
  return true;
}

bool build_hydrated_entry(const Qwen4Geometry& geom,
                          bool kv8,
                          const uint8_t* wire,
                          size_t wire_len,
                          uint32_t pos_offset,
                          size_t suffix_len,
                          std::shared_ptr<HydratedQwen4CacheEntry>* out_entry,
                          std::string* out_err) {
  if (!wire || wire_len == 0) {
    set_err(out_err, "empty MongrelKV payload");
    return false;
  }
  const mk_format_t fmt = mk_detect_format(wire, wire_len);
  if (fmt == MK_FORMAT_MKKV) {
    if (!validate_mkkv_wire_fail_closed(wire, wire_len, out_err)) return false;
    set_err(out_err, "unsupported architecture: MKKV sparse pages are not supported on Qwen4 (expected MHSP)");
    return false;
  }
  if (fmt == MK_FORMAT_CHSP) {
    if (!validate_chsp_wire_fail_closed(wire, wire_len, out_err)) return false;
    set_err(out_err, "unsupported architecture: CHSP pages are not supported on Qwen4 (expected MHSP)");
    return false;
  }
  if (fmt != MK_FORMAT_MHSP) {
    set_err(out_err, "unknown or malformed MongrelKV page magic");
    return false;
  }
  if (pos_offset != 0u) {
    set_err(out_err, "non-zero pos_offset is unsupported for MHSP hybrid recurrent-state pages");
    return false;
  }

  MhspGuard mg;
  const mk_status_t st = mk_mhsp_decode(wire, wire_len, &mg.page);
  if (st != MK_OK) {
    set_err(out_err, std::string("invalid MHSP payload: ") + mk_status_str(st));
    return false;
  }
  mg.valid = true;

  const mk_mhsp_header_t& hdr = mg.page.header;
  const uint32_t n_pos = mg.page.envelope.n_pos;
  if (geom.nL == 0 || geom.is_attn.size() != geom.nL || geom.is_ple.size() != geom.nL) {
    set_err(out_err, "Qwen4 slot geometry or view vector size mismatch");
    return false;
  }
  if (hdr.hidden != geom.H || hdr.hc != geom.HC || hdr.n_layers != geom.nL ||
      hdr.vocab != geom.vocab || hdr.n_kv_heads != geom.nkv || hdr.head_dim != geom.hd ||
      hdr.idx_hd != geom.ihd || hdr.idx_kpool != geom.ratio || hdr.gdn_nk != geom.nk ||
      hdr.gdn_nv != geom.nv || hdr.gdn_dk != geom.dk || hdr.gdn_dv != geom.dv ||
      hdr.gdn_dconv != geom.dconv || hdr.ple_conv_k != geom.ple_conv_k ||
      hdr.ple_ngram != geom.ple_ngram) {
    set_err(out_err, "MHSP header geometry mismatches loaded Qwen4 pack");
    return false;
  }
  if (n_pos == 0 || geom.cap < 9u || size_t(n_pos) > size_t(geom.cap) - 9u ||
      suffix_len > size_t(geom.cap) - 9u - size_t(n_pos)) {
    set_err(out_err, "MHSP n_pos + prompt suffix exceeds serving context capacity");
    return false;
  }

  int model_ple_idx = -1;
  uint32_t model_qsa = 0, model_gdn = 0;
  for (uint32_t i = 0; i < geom.nL; ++i) {
    if (geom.is_attn[i]) model_qsa++;
    else model_gdn++;
    if (geom.is_ple[i]) {
      if (model_ple_idx >= 0) {
        set_err(out_err, "Qwen4 geometry declares multiple PLE layers; MHSP supports a single ple_index");
        return false;
      }
      model_ple_idx = int(i);
    }
  }
  if (model_qsa != hdr.n_qsa || model_gdn != hdr.n_gdn) {
    set_err(out_err, "MHSP QSA/GDN layer counts mismatch loaded Qwen4 pack");
    return false;
  }
  if (model_ple_idx < 0 || uint32_t(model_ple_idx) != hdr.ple_index) {
    set_err(out_err, "MHSP ple_index mismatches loaded Qwen4 pack PLE layer");
    return false;
  }

  if (!mg.page.tok_hist || mg.page.tok_hist_len != n_pos) {
    set_err(out_err, "MHSP missing tok_hist");
    return false;
  }
  auto entry = std::make_shared<HydratedQwen4CacheEntry>();
  entry->version = mg.page.envelope.version;
  entry->n_pos = n_pos;
  entry->ple_index = hdr.ple_index;
  entry->kv8 = kv8;
  entry->tok_hist.resize(n_pos);
  for (uint32_t i = 0; i < n_pos; ++i) {
    const int32_t tid = mg.page.tok_hist[i];
    if (tid < 0 || uint32_t(tid) >= geom.vocab) {
      set_err(out_err, "MHSP tok_hist contains token ID outside model vocabulary");
      return false;
    }
    entry->tok_hist[i] = uint32_t(tid);
  }

  const size_t ple_hist_rows = size_t(geom.ple_conv_k - 1u) * geom.ple_ngram;
  const size_t ple_elems = ple_hist_rows * geom.HC * geom.H;
  if (!mg.page.ple_conv || mg.page.ple_conv_len != ple_elems || !all_finite(mg.page.ple_conv, ple_elems)) {
    set_err(out_err, "MHSP ple_conv missing, wrong size, or non-finite");
    return false;
  }
  entry->ple_conv_f32.assign(mg.page.ple_conv, mg.page.ple_conv + ple_elems);

  const size_t nextn_elems = size_t(geom.HC) * geom.H;
  if (!mg.page.last_h_nextn || mg.page.last_h_nextn_len != nextn_elems ||
      !all_finite(mg.page.last_h_nextn, nextn_elems)) {
    set_err(out_err, "MHSP last_h_nextn missing, wrong size, or non-finite");
    return false;
  }
  entry->h_last_row_f32.assign(mg.page.last_h_nextn, mg.page.last_h_nextn + nextn_elems);

  struct QsaTask {
    size_t row_idx = 0;
    uint32_t lid = 0;
    uint32_t expected_pool = 0;
  };
  struct GdnTask {
    size_t row_idx = 0;
    uint32_t lid = 0;
  };
  std::vector<QsaTask> qsa_tasks;
  std::vector<GdnTask> gdn_tasks;
  std::vector<uint8_t> seen(geom.nL, 0u);
  bool mtp_present = false;

  const size_t gdn_c = size_t(2u) * geom.nk * geom.dk + size_t(geom.nv) * geom.dv;
  const size_t gdn_conv_elems = size_t(geom.dconv - 1u) * gdn_c;
  const size_t gdn_state_elems = size_t(geom.nv) * geom.dv * geom.dk;

  for (size_t i = 0; i < mg.page.n_layer_rows; ++i) {
    const mk_mhsp_layer_t& ml = mg.page.layers[i];
    const uint8_t ltype = ml.row.layer_type;
    if (ltype == MK_MHSP_LAYER_TYPE_MTP) {
      mtp_present = (ml.k_bytes != nullptr);
      continue;
    }
    const uint32_t lid = ml.row.layer_id;
    if (lid >= geom.nL || seen[lid]) {
      set_err(out_err, "MHSP layer_id out of range or duplicated");
      return false;
    }
    seen[lid] = 1u;
    if (ltype == MK_MHSP_LAYER_TYPE_QSA) {
      if (!geom.is_attn[lid]) {
        set_err(out_err, "MHSP QSA row targets a non-attention GDN layer");
        return false;
      }
      if (!ml.k_bytes || !ml.v_bytes || !ml.indexer_ring ||
          ml.indexer_ring_len != MK_MHSP_INDEXER_RING_ENTRIES * geom.ihd) {
        set_err(out_err, "MHSP QSA layer is missing required KV or indexer state");
        return false;
      }
      const uint32_t expected_pool = n_pos / geom.ratio;
      if (ml.row.pool_stride != geom.ratio || ml.row.n_pool != expected_pool ||
          ml.indexer_pooled_len != size_t(expected_pool) * geom.ihd ||
          (expected_pool > 0 && !ml.indexer_pooled_keys)) {
        set_err(out_err, "MHSP QSA indexer pool_stride or n_pool mismatches Qwen4 pack");
        return false;
      }
      qsa_tasks.push_back(QsaTask{i, lid, expected_pool});
    } else if (ltype == MK_MHSP_LAYER_TYPE_GDN) {
      if (geom.is_attn[lid]) {
        set_err(out_err, "MHSP GDN row targets a QSA attention layer");
        return false;
      }
      if (!ml.gdn_conv_state || !ml.gdn_state ||
          ml.gdn_conv_len != gdn_conv_elems || ml.gdn_state_len != gdn_state_elems) {
        set_err(out_err, "MHSP GDN layer is missing required conv_state or recurrent state");
        return false;
      }
      gdn_tasks.push_back(GdnTask{i, lid});
    } else {
      set_err(out_err, "unsupported MHSP layer_type");
      return false;
    }
  }
  for (uint32_t i = 0; i < geom.nL; ++i) {
    if (!seen[i]) {
      set_err(out_err, "MHSP page does not populate every layer of the loaded Qwen4 pack");
      return false;
    }
  }
  entry->mtp_present = mtp_present;
  entry->qsa.resize(qsa_tasks.size());
  entry->gdn.resize(gdn_tasks.size());

  std::vector<std::string> qsa_errs(qsa_tasks.size());
  std::atomic<bool> qsa_failed{false};
  parallel_for_items(qsa_tasks.size(), [&](size_t idx) {
    if (qsa_failed.load(std::memory_order_relaxed)) return;
    const QsaTask& task = qsa_tasks[idx];
    const mk_mhsp_layer_t& ml = mg.page.layers[task.row_idx];
    auto& sq = entry->qsa[idx];
    std::string local_err;
    sq.lid = task.lid;
    sq.n_pool = task.expected_pool;

    bool kv_ok = false;
    if (kv8) {
      kv_ok = pack_wire_kv_to_kv8(ml.k_bytes, ml.kv_bytes_len, hdr.kv_type, n_pos, geom.nkv,
                                  geom.hd, false, sq.k_q8, sq.k_scales, &local_err) &&
              pack_wire_kv_to_kv8(ml.v_bytes, ml.kv_bytes_len, hdr.kv_type, n_pos, geom.nkv,
                                  geom.hd, true, sq.v_q8, sq.v_scales, &local_err);
    } else {
      kv_ok = pack_wire_kv_to_bf16(ml.k_bytes, ml.kv_bytes_len, hdr.kv_type, n_pos, geom.nkv,
                                   geom.hd, false, sq.k_bf16, &local_err) &&
              pack_wire_kv_to_bf16(ml.v_bytes, ml.kv_bytes_len, hdr.kv_type, n_pos, geom.nkv,
                                   geom.hd, true, sq.v_bf16, &local_err);
    }
    if (!kv_ok) {
      qsa_errs[idx] = std::move(local_err);
      qsa_failed.store(true, std::memory_order_relaxed);
      return;
    }

    sq.rawk_bf16.assign(size_t(n_pos) * geom.ihd, 0u);
    const uint32_t ring_start = n_pos > MK_MHSP_INDEXER_RING_ENTRIES
        ? (n_pos - uint32_t(MK_MHSP_INDEXER_RING_ENTRIES))
        : 0u;
    for (uint32_t p = ring_start; p < n_pos; ++p) {
      const float* src_r = ml.indexer_ring + size_t(p & 63u) * geom.ihd;
      uint16_t* dst_r = sq.rawk_bf16.data() + size_t(p) * geom.ihd;
      for (uint32_t d = 0; d < geom.ihd; ++d) {
        if (mk_f32_to_bf16_finite(src_r[d], &dst_r[d]) != MK_OK) {
          qsa_errs[idx] = "non-finite value or BF16 overflow in MHSP indexer ring";
          qsa_failed.store(true, std::memory_order_relaxed);
          return;
        }
      }
    }

    if (task.expected_pool > 0) {
      const size_t bk_elems = size_t(task.expected_pool) * geom.ihd;
      if (!all_finite(ml.indexer_pooled_keys, bk_elems)) {
        qsa_errs[idx] = "non-finite value in MHSP pooled indexer keys";
        qsa_failed.store(true, std::memory_order_relaxed);
        return;
      }
      sq.bk_f32.assign(ml.indexer_pooled_keys, ml.indexer_pooled_keys + bk_elems);
    }
  });
  if (qsa_failed.load(std::memory_order_relaxed)) {
    for (const auto& e : qsa_errs) {
      if (!e.empty()) {
        set_err(out_err, e);
        break;
      }
    }
    return false;
  }

  std::atomic<bool> gdn_failed{false};
  parallel_for_items(gdn_tasks.size(), [&](size_t idx) {
    if (gdn_failed.load(std::memory_order_relaxed)) return;
    const GdnTask& task = gdn_tasks[idx];
    const mk_mhsp_layer_t& ml = mg.page.layers[task.row_idx];
    if (!all_finite(ml.gdn_conv_state, gdn_conv_elems) ||
        !all_finite(ml.gdn_state, gdn_state_elems)) {
      gdn_failed.store(true, std::memory_order_relaxed);
      return;
    }
    auto& sg = entry->gdn[idx];
    sg.lid = task.lid;
    sg.conv_f32.assign(ml.gdn_conv_state, ml.gdn_conv_state + gdn_conv_elems);
    sg.state_f32.assign(ml.gdn_state, ml.gdn_state + gdn_state_elems);
  });
  if (gdn_failed.load(std::memory_order_relaxed)) {
    set_err(out_err, "non-finite value in MHSP GDN conv_state or recurrent state");
    return false;
  }

  size_t bytes = entry->tok_hist.size() * sizeof(uint32_t) +
                 entry->ple_conv_f32.size() * sizeof(float) +
                 entry->h_last_row_f32.size() * sizeof(float);
  for (const auto& sq : entry->qsa) {
    bytes += sq.k_bf16.size() * sizeof(uint16_t) + sq.v_bf16.size() * sizeof(uint16_t) +
             sq.k_q8.size() + sq.k_scales.size() * sizeof(uint16_t) +
             sq.v_q8.size() + sq.v_scales.size() * sizeof(uint16_t) +
             sq.rawk_bf16.size() * sizeof(uint16_t) + sq.bk_f32.size() * sizeof(float);
  }
  for (const auto& sg : entry->gdn) {
    bytes += sg.conv_f32.size() * sizeof(float) + sg.state_f32.size() * sizeof(float);
  }
  entry->total_bytes = std::max<size_t>(1u, bytes);
  *out_entry = std::move(entry);
  return true;
}
#endif  // DANKATTN_HAS_MONGRELKV

}  // namespace

std::string hex_key_32(const std::array<uint8_t, 32>& key) {
  static constexpr char kHex[] = "0123456789abcdef";
  std::string out(64u, '0');
  for (size_t i = 0; i < 32u; ++i) {
    out[i * 2u] = kHex[key[i] >> 4u];
    out[i * 2u + 1u] = kHex[key[i] & 0x0Fu];
  }
  return out;
}

void warmup_mongrelkv() {
  (void)HydratedQwen4Cache::default_cache();
}

HydratedQwen4Cache::HydratedQwen4Cache(size_t max_bytes, size_t max_entries)
    : max_bytes_(max_bytes), max_entries_(max_entries) {}

HydratedQwen4Cache::~HydratedQwen4Cache() = default;

HydratedQwen4Cache& HydratedQwen4Cache::default_cache() {
  static HydratedQwen4Cache instance(
      env_size_or("DANKATTN_MONGREL_KV_CACHE_MB", kDefaultMaxBytes, 1024ull * 1024ull),
      env_size_or("DANKATTN_MONGREL_KV_CACHE_ENTRIES", kDefaultMaxEntries, 1u));
  return instance;
}

void HydratedQwen4Cache::insert_locked(const CacheKey& key,
                                       std::shared_ptr<const HydratedQwen4CacheEntry> entry,
                                       size_t bytes) {
  if (!entry || max_entries_ == 0u || max_bytes_ == 0u || bytes > max_bytes_) return;
  auto it = index_.find(key);
  if (it != index_.end()) {
    total_bytes_ -= it->second->bytes;
    lru_.erase(it->second);
    index_.erase(it);
  }
  while (!lru_.empty() &&
         (lru_.size() >= max_entries_ || total_bytes_ + bytes > max_bytes_)) {
    const auto& back = lru_.back();
    total_bytes_ -= back.bytes;
    index_.erase(back.key);
    lru_.pop_back();
  }
  lru_.push_front(LruNode{key, std::move(entry), bytes});
  index_[key] = lru_.begin();
  total_bytes_ += bytes;
}

bool HydratedQwen4Cache::peek_cached_n_pos(const std::array<uint8_t, 32>& key,
                                           bool kv8,
                                           const Qwen4Geometry& geom,
                                           uint32_t* out_n_pos) {
  if (!out_n_pos) return false;
  const CacheKey ck{key, geom_signature(geom), kv8};
  std::lock_guard<std::mutex> lk(mu_);
  auto it = index_.find(ck);
  if (it == index_.end()) return false;
  *out_n_pos = it->second->entry->n_pos;
  return true;
}

bool HydratedQwen4Cache::restore_cached(const std::array<uint8_t, 32>& key,
                                        const Qwen4Geometry& geom,
                                        const Qwen4SlotView& slot,
                                        uint32_t pos_offset,
                                        size_t suffix_len,
                                        HydratedQwen4Info* out_info,
                                        bool* out_found,
                                        std::string* out_err) {
  if (out_found) *out_found = false;
#if !DANKATTN_HAS_MONGRELKV
  (void)key;
  (void)geom;
  (void)slot;
  (void)pos_offset;
  (void)suffix_len;
  (void)out_info;
  set_err(out_err, "MongrelKV support was not compiled into this engine binary; rebuild with MONGRELKV_INCLUDE_DIR");
  return false;
#else
  std::shared_ptr<const HydratedQwen4CacheEntry> entry;
  {
    const CacheKey ck{key, geom_signature(geom), slot.kv8};
    std::lock_guard<std::mutex> lk(mu_);
    auto it = index_.find(ck);
    if (it == index_.end()) {
      misses_++;
      return false;
    }
    lru_.splice(lru_.begin(), lru_, it->second);
    hits_++;
    entry = it->second->entry;
  }
  if (out_found) *out_found = true;
  return validate_and_commit_entry(geom, slot, *entry, pos_offset, suffix_len, out_info, out_err);
#endif
}

bool HydratedQwen4Cache::hydrate_and_cache(const std::array<uint8_t, 32>& key,
                                           const Qwen4Geometry& geom,
                                           const Qwen4SlotView& slot,
                                           const uint8_t* wire,
                                           size_t wire_len,
                                           uint32_t pos_offset,
                                           size_t suffix_len,
                                           HydratedQwen4Info* out_info,
                                           std::string* out_err) {
#if !DANKATTN_HAS_MONGRELKV
  (void)key;
  (void)geom;
  (void)slot;
  (void)wire;
  (void)wire_len;
  (void)pos_offset;
  (void)suffix_len;
  (void)out_info;
  set_err(out_err, "MongrelKV support was not compiled into this engine binary; rebuild with MONGRELKV_INCLUDE_DIR");
  return false;
#else
  std::shared_ptr<HydratedQwen4CacheEntry> entry;
  if (!build_hydrated_entry(geom, slot.kv8, wire, wire_len, pos_offset, suffix_len, &entry, out_err)) {
    return false;
  }
  if (!validate_and_commit_entry(geom, slot, *entry, pos_offset, suffix_len, out_info, out_err)) {
    return false;
  }
  const CacheKey ck{key, geom_signature(geom), slot.kv8};
  {
    std::lock_guard<std::mutex> lk(mu_);
    insert_locked(ck, entry, entry->total_bytes);
  }
  return true;
#endif
}

void HydratedQwen4Cache::clear() {
  std::lock_guard<std::mutex> lk(mu_);
  lru_.clear();
  index_.clear();
  total_bytes_ = 0u;
}

size_t HydratedQwen4Cache::entry_count() const {
  std::lock_guard<std::mutex> lk(mu_);
  return lru_.size();
}

size_t HydratedQwen4Cache::total_bytes() const {
  std::lock_guard<std::mutex> lk(mu_);
  return total_bytes_;
}

uint64_t HydratedQwen4Cache::hits() const {
  std::lock_guard<std::mutex> lk(mu_);
  return hits_;
}

uint64_t HydratedQwen4Cache::misses() const {
  std::lock_guard<std::mutex> lk(mu_);
  return misses_;
}

bool inspect_mkkv_wire(const uint8_t* wire,
                       size_t wire_len,
                       bool strict_bolt_geometry,
                       MkkvWireSummary* out_summary,
                       std::string* out_err) {
#if !DANKATTN_HAS_MONGRELKV
  (void)wire;
  (void)wire_len;
  (void)strict_bolt_geometry;
  (void)out_summary;
  set_err(out_err, "MongrelKV support was not compiled into this engine binary; rebuild with MONGRELKV_INCLUDE_DIR");
  return false;
#else
  if (!wire || wire_len == 0) {
    set_err(out_err, "empty MongrelKV payload");
    return false;
  }
  if (mk_detect_format(wire, wire_len) != MK_FORMAT_MKKV) {
    set_err(out_err, "expected MKKV wire magic");
    return false;
  }
  return validate_mkkv_wire_fail_closed(wire, wire_len, out_err, strict_bolt_geometry, out_summary);
#endif
}

bool peek_mhsp_n_pos(const uint8_t* wire,
                     size_t wire_len,
                     uint32_t* out_n_pos,
                     std::string* out_err) {
#if !DANKATTN_HAS_MONGRELKV
  (void)wire;
  (void)wire_len;
  (void)out_n_pos;
  set_err(out_err, "MongrelKV support was not compiled into this engine binary; rebuild with MONGRELKV_INCLUDE_DIR");
  return false;
#else
  if (!wire || wire_len == 0 || !out_n_pos) {
    set_err(out_err, "empty MongrelKV payload");
    return false;
  }
  const mk_format_t fmt = mk_detect_format(wire, wire_len);
  if (fmt != MK_FORMAT_MHSP) {
    if (fmt == MK_FORMAT_MKKV) {
      if (!validate_mkkv_wire_fail_closed(wire, wire_len, out_err)) return false;
      set_err(out_err, "unsupported architecture: MKKV sparse pages are not supported on Qwen4 (expected MHSP)");
      return false;
    }
    if (fmt == MK_FORMAT_CHSP) {
      if (!validate_chsp_wire_fail_closed(wire, wire_len, out_err)) return false;
      set_err(out_err, "unsupported architecture: CHSP pages are not supported on Qwen4 (expected MHSP)");
      return false;
    }
    set_err(out_err, "unknown or malformed MongrelKV page magic");
    return false;
  }
  mk_hybrid_envelope_t env{};
  const mk_status_t st = mk_hybrid_envelope_decode(wire, wire_len, &env);
  if (st != MK_OK) {
    set_err(out_err, std::string("invalid MHSP envelope: ") + mk_status_str(st));
    return false;
  }
  *out_n_pos = env.n_pos;
  return true;
#endif
}

bool hydrate_qwen4_slot(const Qwen4Geometry& geom,
                        const Qwen4SlotView& slot,
                        const uint8_t* wire,
                        size_t wire_len,
                        uint32_t pos_offset,
                        size_t suffix_len,
                        HydratedQwen4Info* out_info,
                        std::string* out_err) {
#if !DANKATTN_HAS_MONGRELKV
  (void)geom;
  (void)slot;
  (void)wire;
  (void)wire_len;
  (void)pos_offset;
  (void)suffix_len;
  (void)out_info;
  set_err(out_err, "MongrelKV support was not compiled into this engine binary; rebuild with MONGRELKV_INCLUDE_DIR");
  return false;
#else
  if (!wire || wire_len == 0) {
    set_err(out_err, "empty MongrelKV payload");
    return false;
  }
  const mk_format_t fmt = mk_detect_format(wire, wire_len);
  if (fmt == MK_FORMAT_MKKV) {
    if (!validate_mkkv_wire_fail_closed(wire, wire_len, out_err)) return false;
    set_err(out_err, "unsupported architecture: MKKV sparse pages are not supported on Qwen4 (expected MHSP)");
    return false;
  }
  if (fmt == MK_FORMAT_CHSP) {
    if (!validate_chsp_wire_fail_closed(wire, wire_len, out_err)) return false;
    set_err(out_err, "unsupported architecture: CHSP pages are not supported on Qwen4 (expected MHSP)");
    return false;
  }
  if (fmt != MK_FORMAT_MHSP) {
    set_err(out_err, "unknown or malformed MongrelKV page magic");
    return false;
  }
  if (pos_offset != 0u) {
    set_err(out_err, "non-zero pos_offset is unsupported for MHSP hybrid recurrent-state pages");
    return false;
  }

  // Phase 1: Decode, validate geometry & buffers, and stage ALL tensors before touching any target buffer.
  MhspGuard mg;
  const mk_status_t st = mk_mhsp_decode(wire, wire_len, &mg.page);
  if (st != MK_OK) {
    set_err(out_err, std::string("invalid MHSP payload: ") + mk_status_str(st));
    return false;
  }
  mg.valid = true;

  const mk_mhsp_header_t& hdr = mg.page.header;
  const uint32_t n_pos = mg.page.envelope.n_pos;
  if (geom.nL == 0 || geom.is_attn.size() != geom.nL || geom.is_ple.size() != geom.nL ||
      slot.layers.size() != geom.nL) {
    set_err(out_err, "Qwen4 slot geometry or view vector size mismatch");
    return false;
  }
  if (hdr.hidden != geom.H || hdr.hc != geom.HC || hdr.n_layers != geom.nL ||
      hdr.vocab != geom.vocab || hdr.n_kv_heads != geom.nkv || hdr.head_dim != geom.hd ||
      hdr.idx_hd != geom.ihd || hdr.idx_kpool != geom.ratio || hdr.gdn_nk != geom.nk ||
      hdr.gdn_nv != geom.nv || hdr.gdn_dk != geom.dk || hdr.gdn_dv != geom.dv ||
      hdr.gdn_dconv != geom.dconv || hdr.ple_conv_k != geom.ple_conv_k ||
      hdr.ple_ngram != geom.ple_ngram) {
    set_err(out_err, "MHSP header geometry mismatches loaded Qwen4 pack");
    return false;
  }
  if (n_pos == 0 || geom.cap < 9u || size_t(n_pos) > size_t(geom.cap) - 9u ||
      suffix_len > size_t(geom.cap) - 9u - size_t(n_pos)) {
    set_err(out_err, "MHSP n_pos + prompt suffix exceeds serving context capacity");
    return false;
  }
  if (n_pos > slot.kv_cap) {
    set_err(out_err, "MHSP n_pos exceeds allocated Qwen4 KV buffer capacity");
    return false;
  }

  int model_ple_idx = -1;
  uint32_t model_qsa = 0, model_gdn = 0;
  for (uint32_t i = 0; i < geom.nL; ++i) {
    if (geom.is_attn[i]) model_qsa++;
    else model_gdn++;
    if (geom.is_ple[i]) {
      if (model_ple_idx >= 0) {
        set_err(out_err, "Qwen4 geometry declares multiple PLE layers; MHSP supports a single ple_index");
        return false;
      }
      model_ple_idx = int(i);
    }
  }
  if (model_qsa != hdr.n_qsa || model_gdn != hdr.n_gdn) {
    set_err(out_err, "MHSP QSA/GDN layer counts mismatch loaded Qwen4 pack");
    return false;
  }
  if (model_ple_idx < 0 || uint32_t(model_ple_idx) != hdr.ple_index) {
    set_err(out_err, "MHSP ple_index mismatches loaded Qwen4 pack PLE layer");
    return false;
  }

  // Validate token history and PLE / Next-N global tensors.
  // Note: mk_mhsp_decode already verified SHA-256(le32(tok_hist)) == envelope.prefix_token_sha256.
  if (!mg.page.tok_hist || mg.page.tok_hist_len != n_pos) {
    set_err(out_err, "MHSP missing tok_hist");
    return false;
  }
  std::vector<uint32_t> staged_tok_hist(n_pos);
  for (uint32_t i = 0; i < n_pos; ++i) {
    const int32_t tid = mg.page.tok_hist[i];
    if (tid < 0 || uint32_t(tid) >= geom.vocab) {
      set_err(out_err, "MHSP tok_hist contains token ID outside model vocabulary");
      return false;
    }
    staged_tok_hist[i] = uint32_t(tid);
  }

  const size_t ple_hist_rows = size_t(geom.ple_conv_k - 1u) * geom.ple_ngram;
  const size_t ple_elems = ple_hist_rows * geom.HC * geom.H;
  if (!mg.page.ple_conv || mg.page.ple_conv_len != ple_elems || !all_finite(mg.page.ple_conv, ple_elems)) {
    set_err(out_err, "MHSP ple_conv missing, wrong size, or non-finite");
    return false;
  }
  const auto& ple_view = slot.layers[hdr.ple_index];
  if (!ple_view.plehist || ple_view.plehist_bytes < 2u * ple_elems * sizeof(float)) {
    set_err(out_err, "target Qwen4 PLE history buffer is null or too small");
    return false;
  }

  const size_t nextn_elems = size_t(geom.HC) * geom.H;
  if (!mg.page.last_h_nextn || mg.page.last_h_nextn_len != nextn_elems ||
      !all_finite(mg.page.last_h_nextn, nextn_elems)) {
    set_err(out_err, "MHSP last_h_nextn missing, wrong size, or non-finite");
    return false;
  }
  if (slot.h_last_row && slot.h_last_row_bytes < nextn_elems * sizeof(float)) {
    set_err(out_err, "target Qwen4 h_last_row buffer is too small");
    return false;
  }

  struct QsaTask {
    size_t row_idx = 0;
    uint32_t lid = 0;
    uint32_t expected_pool = 0;
  };
  struct StagedQsa {
    uint32_t lid = 0;
    std::vector<uint16_t> k_bf16;
    std::vector<uint16_t> v_bf16;
    std::vector<int8_t> k_q8;
    std::vector<uint16_t> k_scales;
    std::vector<int8_t> v_q8;
    std::vector<uint16_t> v_scales;
    std::vector<uint16_t> rawk_bf16; // [n_pos * ihd]
    const float* bk_f32 = nullptr;   // borrowed from mg.page ([n_pool * ihd])
    size_t bk_elems = 0;
    uint32_t n_pool = 0;
  };
  struct StagedGdn {
    uint32_t lid = 0;
    const float* conv_f32 = nullptr;  // borrowed from mg.page
    size_t conv_elems = 0;
    const float* state_f32 = nullptr; // borrowed from mg.page
    size_t state_elems = 0;
  };

  std::vector<QsaTask> qsa_tasks;
  std::vector<StagedGdn> staged_gdn;
  std::vector<uint8_t> seen(geom.nL, 0u);
  bool mtp_present = false;

  const size_t gdn_c = size_t(2u) * geom.nk * geom.dk + size_t(geom.nv) * geom.dv;
  const size_t gdn_conv_elems = size_t(geom.dconv - 1u) * gdn_c;
  const size_t gdn_state_elems = size_t(geom.nv) * geom.dv * geom.dk;
  const size_t kv_elems = size_t(n_pos) * geom.nkv * geom.hd;
  const size_t kv_min_bytes = slot.kv8
      ? size_t(slot.kv_cap) * geom.nkv * geom.hd + size_t(n_pos) * geom.nkv * (geom.hd / 32u) * sizeof(uint16_t)
      : kv_elems * sizeof(uint16_t);

  for (size_t i = 0; i < mg.page.n_layer_rows; ++i) {
    const mk_mhsp_layer_t& ml = mg.page.layers[i];
    const uint8_t ltype = ml.row.layer_type;
    if (ltype == MK_MHSP_LAYER_TYPE_MTP) {
      mtp_present = (ml.k_bytes != nullptr);
      continue;
    }
    const uint32_t lid = ml.row.layer_id;
    if (lid >= geom.nL || seen[lid]) {
      set_err(out_err, "MHSP layer_id out of range or duplicated");
      return false;
    }
    seen[lid] = 1u;
    const Qwen4LayerView& lv = slot.layers[lid];

    if (ltype == MK_MHSP_LAYER_TYPE_QSA) {
      if (!geom.is_attn[lid]) {
        set_err(out_err, "MHSP QSA row targets a non-attention GDN layer");
        return false;
      }
      if (!ml.k_bytes || !ml.v_bytes || !ml.indexer_ring ||
          ml.indexer_ring_len != MK_MHSP_INDEXER_RING_ENTRIES * geom.ihd) {
        set_err(out_err, "MHSP QSA layer is missing required KV or indexer state");
        return false;
      }
      const uint32_t expected_pool = n_pos / geom.ratio;
      if (ml.row.pool_stride != geom.ratio || ml.row.n_pool != expected_pool ||
          ml.indexer_pooled_len != size_t(expected_pool) * geom.ihd ||
          (expected_pool > 0 && !ml.indexer_pooled_keys)) {
        set_err(out_err, "MHSP QSA indexer pool_stride or n_pool mismatches Qwen4 pack");
        return false;
      }
      if (!lv.Kc || !lv.Vc || lv.Kc_bytes < kv_min_bytes || lv.Vc_bytes < kv_min_bytes) {
        set_err(out_err, "target Qwen4 Kc/Vc buffer is null or too small");
        return false;
      }
      if (!lv.rawk || lv.rawk_bytes < size_t(n_pos) * geom.ihd * sizeof(uint16_t)) {
        set_err(out_err, "target Qwen4 rawk buffer is null or too small");
        return false;
      }
      if (!lv.bk || lv.bk_bytes < size_t(expected_pool) * geom.ihd * sizeof(float)) {
        set_err(out_err, "target Qwen4 bk buffer is null or too small");
        return false;
      }
      qsa_tasks.push_back(QsaTask{i, lid, expected_pool});
    } else if (ltype == MK_MHSP_LAYER_TYPE_GDN) {
      if (geom.is_attn[lid]) {
        set_err(out_err, "MHSP GDN row targets a QSA attention layer");
        return false;
      }
      if (!ml.gdn_conv_state || !ml.gdn_state ||
          ml.gdn_conv_len != gdn_conv_elems || ml.gdn_state_len != gdn_state_elems) {
        set_err(out_err, "MHSP GDN layer is missing required conv_state or recurrent state");
        return false;
      }
      if (!lv.S || lv.S_bytes < gdn_state_elems * sizeof(float) ||
          !lv.convh || lv.convh_bytes < 2u * gdn_conv_elems * sizeof(float)) {
        set_err(out_err, "target Qwen4 GDN S or convh buffer is null or too small");
        return false;
      }
      staged_gdn.push_back(StagedGdn{lid, ml.gdn_conv_state, gdn_conv_elems,
                                     ml.gdn_state, gdn_state_elems});
    } else {
      set_err(out_err, "unsupported MHSP layer_type");
      return false;
    }
  }

  for (uint32_t i = 0; i < geom.nL; ++i) {
    if (!seen[i]) {
      set_err(out_err, "MHSP page does not populate every layer of the loaded Qwen4 pack");
      return false;
    }
  }

  // Parallel direct wire -> target KV staging across QSA layers (zero full-layer FP32 buffers).
  std::vector<StagedQsa> staged_qsa(qsa_tasks.size());
  std::vector<std::string> qsa_errs(qsa_tasks.size());
  std::atomic<bool> qsa_failed{false};

  parallel_for_items(qsa_tasks.size(), [&](size_t idx) {
    if (qsa_failed.load(std::memory_order_relaxed)) return;
    const QsaTask& task = qsa_tasks[idx];
    const mk_mhsp_layer_t& ml = mg.page.layers[task.row_idx];
    StagedQsa& sq = staged_qsa[idx];
    std::string local_err;
    sq.lid = task.lid;
    sq.n_pool = task.expected_pool;

    bool kv_ok = false;
    if (slot.kv8) {
      kv_ok = pack_wire_kv_to_kv8(ml.k_bytes, ml.kv_bytes_len, hdr.kv_type, n_pos, geom.nkv,
                                  geom.hd, false, sq.k_q8, sq.k_scales, &local_err) &&
              pack_wire_kv_to_kv8(ml.v_bytes, ml.kv_bytes_len, hdr.kv_type, n_pos, geom.nkv,
                                  geom.hd, true, sq.v_q8, sq.v_scales, &local_err);
    } else {
      kv_ok = pack_wire_kv_to_bf16(ml.k_bytes, ml.kv_bytes_len, hdr.kv_type, n_pos, geom.nkv,
                                   geom.hd, false, sq.k_bf16, &local_err) &&
              pack_wire_kv_to_bf16(ml.v_bytes, ml.kv_bytes_len, hdr.kv_type, n_pos, geom.nkv,
                                   geom.hd, true, sq.v_bf16, &local_err);
    }
    if (!kv_ok) {
      qsa_errs[idx] = std::move(local_err);
      qsa_failed.store(true, std::memory_order_relaxed);
      return;
    }

    // Raw indexer keys: hydrate circular ring tail p in [max(0, n_pos - 64), n_pos) -> rawk[p].
    sq.rawk_bf16.assign(size_t(n_pos) * geom.ihd, 0u);
    const uint32_t ring_start = n_pos > MK_MHSP_INDEXER_RING_ENTRIES
        ? (n_pos - uint32_t(MK_MHSP_INDEXER_RING_ENTRIES))
        : 0u;
    for (uint32_t p = ring_start; p < n_pos; ++p) {
      const float* src_r = ml.indexer_ring + size_t(p & 63u) * geom.ihd;
      uint16_t* dst_r = sq.rawk_bf16.data() + size_t(p) * geom.ihd;
      for (uint32_t d = 0; d < geom.ihd; ++d) {
        if (mk_f32_to_bf16_finite(src_r[d], &dst_r[d]) != MK_OK) {
          qsa_errs[idx] = "non-finite value or BF16 overflow in MHSP indexer ring";
          qsa_failed.store(true, std::memory_order_relaxed);
          return;
        }
      }
    }

    if (task.expected_pool > 0) {
      const size_t bk_elems = size_t(task.expected_pool) * geom.ihd;
      if (!all_finite(ml.indexer_pooled_keys, bk_elems)) {
        qsa_errs[idx] = "non-finite value in MHSP pooled indexer keys";
        qsa_failed.store(true, std::memory_order_relaxed);
        return;
      }
      sq.bk_f32 = ml.indexer_pooled_keys;
      sq.bk_elems = bk_elems;
    }
  });

  if (qsa_failed.load(std::memory_order_relaxed)) {
    for (const auto& e : qsa_errs) {
      if (!e.empty()) {
        set_err(out_err, e);
        break;
      }
    }
    return false;
  }

  // Verify GDN finiteness across layers in parallel before touching target buffers.
  std::atomic<bool> gdn_failed{false};
  parallel_for_items(staged_gdn.size(), [&](size_t idx) {
    if (gdn_failed.load(std::memory_order_relaxed)) return;
    const StagedGdn& sg = staged_gdn[idx];
    if (!all_finite(sg.conv_f32, sg.conv_elems) ||
        !all_finite(sg.state_f32, sg.state_elems)) {
      gdn_failed.store(true, std::memory_order_relaxed);
    }
  });
  if (gdn_failed.load(std::memory_order_relaxed)) {
    set_err(out_err, "non-finite value in MHSP GDN conv_state or recurrent state");
    return false;
  }

  // Phase 2: Atomic commit into target slot buffers (disjoint layers, cannot fail).
  parallel_for_items(staged_qsa.size(), [&](size_t idx) {
    const StagedQsa& sq = staged_qsa[idx];
    const Qwen4LayerView& lv = slot.layers[sq.lid];
    if (slot.kv8) {
      const size_t stride_bytes = size_t(slot.kv_cap) * geom.nkv * geom.hd;
      std::memcpy(lv.Kc, sq.k_q8.data(), sq.k_q8.size());
      std::memcpy(static_cast<uint8_t*>(lv.Kc) + stride_bytes,
                  sq.k_scales.data(), sq.k_scales.size() * sizeof(uint16_t));
      std::memcpy(lv.Vc, sq.v_q8.data(), sq.v_q8.size());
      std::memcpy(static_cast<uint8_t*>(lv.Vc) + stride_bytes,
                  sq.v_scales.data(), sq.v_scales.size() * sizeof(uint16_t));
    } else {
      std::memcpy(lv.Kc, sq.k_bf16.data(), sq.k_bf16.size() * sizeof(uint16_t));
      std::memcpy(lv.Vc, sq.v_bf16.data(), sq.v_bf16.size() * sizeof(uint16_t));
    }
    std::memcpy(lv.rawk, sq.rawk_bf16.data(), sq.rawk_bf16.size() * sizeof(uint16_t));
    if (sq.bk_elems > 0u) {
      std::memcpy(lv.bk, sq.bk_f32, sq.bk_elems * sizeof(float));
    }
    const size_t bk_used_bytes = sq.bk_elems * sizeof(float);
    if (lv.bk_bytes > bk_used_bytes) {
      const size_t pad_bytes = std::min<size_t>(
          lv.bk_bytes - bk_used_bytes, size_t(128u) * geom.ihd * sizeof(float));
      std::memset(reinterpret_cast<uint8_t*>(lv.bk) + bk_used_bytes, 0, pad_bytes);
    }
  });

  parallel_for_items(staged_gdn.size(), [&](size_t idx) {
    const StagedGdn& sg = staged_gdn[idx];
    const Qwen4LayerView& lv = slot.layers[sg.lid];
    std::memcpy(lv.S, sg.state_f32, sg.state_elems * sizeof(float));
    // Write into ping-pong slot 0 (conv_par = 0) and zero slot 1.
    std::memcpy(lv.convh, sg.conv_f32, sg.conv_elems * sizeof(float));
    std::memset(lv.convh + sg.conv_elems, 0, sg.conv_elems * sizeof(float));
  });

  // Write PLE conv history into ping-pong slot 0 (ple_par = 0) and zero slot 1.
  std::memcpy(ple_view.plehist, mg.page.ple_conv, ple_elems * sizeof(float));
  std::memset(ple_view.plehist + ple_elems, 0, ple_elems * sizeof(float));

  if (slot.h_last_row) {
    std::memcpy(slot.h_last_row, mg.page.last_h_nextn, nextn_elems * sizeof(float));
  }

  if (out_info) {
    out_info->version = mg.page.envelope.version;
    out_info->n_pos = n_pos;
    out_info->populated_qsa = uint32_t(staged_qsa.size());
    out_info->populated_gdn = uint32_t(staged_gdn.size());
    out_info->mtp_present = mtp_present;
    out_info->tok_hist = std::move(staged_tok_hist);
  }
  return true;
#endif
}

bool extract_qwen4_slot(const Qwen4Geometry& geom,
                        const Qwen4SlotView& slot,
                        uint32_t n_pos,
                        const uint32_t* tok_hist,
                        size_t tok_hist_len,
                        const ExtractQwen4Options& opts,
                        std::vector<uint8_t>& out_wire,
                        std::string* out_err) {
  out_wire.clear();
#if !DANKATTN_HAS_MONGRELKV
  (void)geom;
  (void)slot;
  (void)n_pos;
  (void)tok_hist;
  (void)tok_hist_len;
  (void)opts;
  set_err(out_err, "MongrelKV support was not compiled into this engine binary; rebuild with MONGRELKV_INCLUDE_DIR");
  return false;
#else
  if (geom.nL == 0 || geom.is_attn.size() != geom.nL || geom.is_ple.size() != geom.nL ||
      slot.layers.size() != geom.nL || n_pos == 0 || n_pos > geom.cap || n_pos > slot.kv_cap) {
    set_err(out_err, "invalid Qwen4 geometry, slot view, or n_pos for MHSP extraction");
    return false;
  }
  if (!tok_hist || tok_hist_len != n_pos) {
    set_err(out_err, "extract_qwen4_slot requires tok_hist of exact length n_pos");
    return false;
  }
  if (opts.kv_type != MK_HYBRID_KV_F16 && opts.kv_type != MK_HYBRID_KV_Q8_0) {
    set_err(out_err, "unsupported MHSP wire kv_type (expected F16 or Q8_0)");
    return false;
  }
  if (opts.kv_type == MK_HYBRID_KV_Q8_0 && (geom.hd == 0 || (geom.hd % 32u) != 0u)) {
    set_err(out_err, "MHSP Q8_0 KV extraction requires head_dim divisible by 32");
    return false;
  }
  if (opts.rec_quant > 2u) {
    set_err(out_err, "unsupported MHSP recurrent quantization mode");
    return false;
  }
  const mk_hybrid_recurrent_quant_t rq =
      opts.rec_quant == 0u ? MK_RECURRENT_FP32
                           : (opts.rec_quant == 1u ? MK_RECURRENT_INT8_G32 : MK_RECURRENT_BF16);

  int model_ple_idx = -1;
  uint32_t model_qsa = 0, model_gdn = 0;
  for (uint32_t i = 0; i < geom.nL; ++i) {
    if (geom.is_attn[i]) model_qsa++;
    else model_gdn++;
    if (geom.is_ple[i]) {
      if (model_ple_idx >= 0) {
        set_err(out_err, "Qwen4 geometry declares multiple PLE layers; MHSP supports a single ple_index");
        return false;
      }
      model_ple_idx = int(i);
    }
  }
  if (model_ple_idx < 0 || geom.ratio == 0 || geom.dconv < 1 || geom.ple_conv_k < 1) {
    set_err(out_err, "Qwen4 geometry missing PLE layer or valid conv/pool parameters");
    return false;
  }

  std::vector<int32_t> tok_i32(n_pos);
  std::vector<uint8_t> tok_le(size_t(n_pos) * 4u);
  for (uint32_t i = 0; i < n_pos; ++i) {
    if (tok_hist[i] >= geom.vocab || tok_hist[i] > 0x7FFFFFFFu) {
      set_err(out_err, "tok_hist contains out-of-range token ID");
      return false;
    }
    tok_i32[i] = int32_t(tok_hist[i]);
    tok_le[size_t(i) * 4u + 0u] = uint8_t(tok_hist[i] & 0xFFu);
    tok_le[size_t(i) * 4u + 1u] = uint8_t((tok_hist[i] >> 8) & 0xFFu);
    tok_le[size_t(i) * 4u + 2u] = uint8_t((tok_hist[i] >> 16) & 0xFFu);
    tok_le[size_t(i) * 4u + 3u] = uint8_t((tok_hist[i] >> 24) & 0xFFu);
  }

  const size_t ple_elems = size_t(geom.ple_conv_k - 1u) * geom.ple_ngram * geom.HC * geom.H;
  const auto& ple_view = slot.layers[size_t(model_ple_idx)];
  if (!ple_view.plehist || ple_view.plehist_bytes < ple_elems * sizeof(float) ||
      !all_finite(ple_view.plehist, ple_elems)) {
    set_err(out_err, "source Qwen4 PLE history buffer is null, too small, or non-finite");
    return false;
  }
  const size_t nextn_elems = size_t(geom.HC) * geom.H;
  std::vector<float> nextn_buf(nextn_elems, 0.0f);
  if (slot.h_last_row) {
    if (slot.h_last_row_bytes < nextn_elems * sizeof(float) || !all_finite(slot.h_last_row, nextn_elems)) {
      set_err(out_err, "source Qwen4 h_last_row buffer is too small or non-finite");
      return false;
    }
    std::memcpy(nextn_buf.data(), slot.h_last_row, nextn_elems * sizeof(float));
  }

  const size_t gdn_c = size_t(2u) * geom.nk * geom.dk + size_t(geom.nv) * geom.dv;
  const size_t gdn_conv_elems = size_t(geom.dconv - 1u) * gdn_c;
  const size_t gdn_state_elems = size_t(geom.nv) * geom.dv * geom.dk;
  const size_t kv_elems = size_t(n_pos) * geom.nkv * geom.hd;
  const size_t kv_min_bytes = slot.kv8
      ? size_t(slot.kv_cap) * geom.nkv * geom.hd + size_t(n_pos) * geom.nkv * (geom.hd / 32u) * sizeof(uint16_t)
      : kv_elems * sizeof(uint16_t);
  const size_t wire_kv_bytes = opts.kv_type == MK_HYBRID_KV_F16
      ? kv_elems * sizeof(uint16_t)
      : size_t(n_pos) * geom.nkv * (geom.hd / 32u) * 34u;
  const uint32_t n_pool = n_pos / geom.ratio;

  auto unpack_kv_f32 = [&](const void* src, bool is_v, std::vector<float>& out_f32) -> bool {
    out_f32.resize(kv_elems);
    const size_t rows = size_t(n_pos) * geom.nkv;
    if (!slot.kv8) {
      const auto* b = static_cast<const uint16_t*>(src);
      for (size_t r = 0; r < rows; ++r) {
        const uint16_t* srow = b + r * geom.hd;
        float* drow = out_f32.data() + r * geom.hd;
        for (uint32_t p = 0; p < geom.hd; ++p) {
          const uint16_t bits = srow[p];
          if ((bits & 0x7F80u) == 0x7F80u) return false;
          drow[is_v ? vperm_inv(p) : p] = mk_bf16_to_f32(bits);
        }
      }
      return true;
    }
    const auto* q = static_cast<const int8_t*>(src);
    const auto* sc = reinterpret_cast<const uint16_t*>(
        static_cast<const uint8_t*>(src) + size_t(slot.kv_cap) * geom.nkv * geom.hd);
    const uint32_t ng = geom.hd / 32u;
    for (size_t r = 0; r < rows; ++r) {
      const int8_t* qrow = q + r * geom.hd;
      const uint16_t* srow = sc + r * ng;
      float* drow = out_f32.data() + r * geom.hd;
      for (uint32_t g = 0; g < ng; ++g) {
        const uint16_t sb = srow[g];
        if ((sb & 0x7C00u) == 0x7C00u) return false;
        const float scale = mk_f16_to_f32(sb);
        for (uint32_t j = 0; j < 32u; ++j) {
          const uint32_t p = g * 32u + j;
          const float v = float(qrow[p]) * scale;
          if (!std::isfinite(v)) return false;
          drow[is_v ? vperm_inv(p) : p] = v;
        }
      }
    }
    return true;
  };

  struct LayerStorage {
    std::vector<uint8_t> k_wire, v_wire;
    std::vector<float> ring, pooled;
  };
  std::vector<LayerStorage> storage(geom.nL);
  std::vector<mk_mhsp_layer_t> clayers(geom.nL);

  for (uint32_t lid = 0; lid < geom.nL; ++lid) {
    const Qwen4LayerView& lv = slot.layers[lid];
    mk_mhsp_layer_t& cl = clayers[lid];
    cl = {};
    cl.row.layer_id = uint16_t(lid);
    if (geom.is_attn[lid]) {
      if (!lv.Kc || !lv.Vc || lv.Kc_bytes < kv_min_bytes || lv.Vc_bytes < kv_min_bytes ||
          !lv.rawk || lv.rawk_bytes < size_t(n_pos) * geom.ihd * sizeof(uint16_t) ||
          (n_pool > 0 && (!lv.bk || lv.bk_bytes < size_t(n_pool) * geom.ihd * sizeof(float)))) {
        set_err(out_err, "source Qwen4 QSA layer buffers are null or too small");
        return false;
      }
      std::vector<float> kf, vf;
      if (!unpack_kv_f32(lv.Kc, false, kf) || !unpack_kv_f32(lv.Vc, true, vf)) {
        set_err(out_err, "non-finite value while unpacking Qwen4 QSA KV");
        return false;
      }
      auto encode_kv_wire = [&](const std::vector<float>& src, std::vector<uint8_t>& dst) -> bool {
        if (opts.kv_type == MK_HYBRID_KV_F16) {
          dst.resize(wire_kv_bytes);
          for (size_t i = 0; i < kv_elems; ++i) {
            uint16_t bits = 0;
            if (mk_f32_to_f16_finite(src[i], &bits) != MK_OK) return false;
            dst[i * 2u + 0u] = uint8_t(bits & 0xFFu);
            dst[i * 2u + 1u] = uint8_t((bits >> 8) & 0xFFu);
          }
          return true;
        }
        uint8_t* raw_q = nullptr;
        size_t raw_q_len = 0;
        if (mk_hybrid_kv_quantize_q8_0(src.data(), kv_elems, &raw_q, &raw_q_len) != MK_OK) {
          std::free(raw_q);
          return false;
        }
        const bool ok = (raw_q != nullptr && raw_q_len == wire_kv_bytes);
        if (ok) dst.assign(raw_q, raw_q + raw_q_len);
        std::free(raw_q);
        return ok;
      };
      if (!encode_kv_wire(kf, storage[lid].k_wire) || !encode_kv_wire(vf, storage[lid].v_wire)) {
        set_err(out_err, "failed quantizing extracted Qwen4 QSA KV to wire format");
        return false;
      }
      storage[lid].ring.assign(MK_MHSP_INDEXER_RING_ENTRIES * geom.ihd, 0.0f);
      const uint32_t ring_start = n_pos > MK_MHSP_INDEXER_RING_ENTRIES
          ? (n_pos - uint32_t(MK_MHSP_INDEXER_RING_ENTRIES)) : 0u;
      for (uint32_t p = ring_start; p < n_pos; ++p) {
        const uint16_t* src_r = lv.rawk + size_t(p) * geom.ihd;
        float* dst_r = storage[lid].ring.data() + size_t(p & 63u) * geom.ihd;
        for (uint32_t d = 0; d < geom.ihd; ++d) {
          if ((src_r[d] & 0x7F80u) == 0x7F80u) {
            set_err(out_err, "non-finite BF16 value in Qwen4 rawk");
            return false;
          }
          dst_r[d] = mk_bf16_to_f32(src_r[d]);
        }
      }
      if (n_pool > 0) {
        if (!all_finite(lv.bk, size_t(n_pool) * geom.ihd)) {
          set_err(out_err, "non-finite value in Qwen4 pooled indexer keys");
          return false;
        }
        storage[lid].pooled.assign(lv.bk, lv.bk + size_t(n_pool) * geom.ihd);
      }
      cl.row.layer_type = MK_MHSP_LAYER_TYPE_QSA;
      cl.row.presence = MK_MHSP_PRESENCE_KV | MK_MHSP_PRESENCE_INDEXER;
      cl.row.pool_stride = geom.ratio;
      cl.row.n_pool = n_pool;
      cl.k_bytes = storage[lid].k_wire.data();
      cl.v_bytes = storage[lid].v_wire.data();
      cl.kv_bytes_len = wire_kv_bytes;
      cl.indexer_ring = storage[lid].ring.data();
      cl.indexer_ring_len = storage[lid].ring.size();
      cl.indexer_pooled_keys = storage[lid].pooled.empty() ? nullptr : storage[lid].pooled.data();
      cl.indexer_pooled_len = storage[lid].pooled.size();
    } else {
      if (!lv.S || lv.S_bytes < gdn_state_elems * sizeof(float) ||
          !lv.convh || lv.convh_bytes < gdn_conv_elems * sizeof(float) ||
          !all_finite(lv.S, gdn_state_elems) || !all_finite(lv.convh, gdn_conv_elems)) {
        set_err(out_err, "source Qwen4 GDN S or convh buffer is null, too small, or non-finite");
        return false;
      }
      cl.row.layer_type = MK_MHSP_LAYER_TYPE_GDN;
      cl.row.presence = MK_MHSP_PRESENCE_CONV | MK_MHSP_PRESENCE_GDN;
      cl.row.pool_stride = 1u;
      cl.row.n_pool = n_pos;
      cl.gdn_conv_state = lv.convh;
      cl.gdn_conv_len = gdn_conv_elems;
      cl.gdn_state = lv.S;
      cl.gdn_state_len = gdn_state_elems;
    }
  }

  mk_mhsp_page_t page{};
  page.envelope.n_pos = n_pos;
  page.envelope.tmax = geom.cap;
  std::memcpy(page.envelope.model_fingerprint, opts.model_fp, MK_FINGERPRINT_BYTES);
  std::memcpy(page.envelope.tokenizer_fingerprint, opts.tokenizer_fp, MK_FINGERPRINT_BYTES);
  std::memcpy(page.envelope.adapter_fingerprint, opts.adapter_fp, MK_FINGERPRINT_BYTES);
  mk_sha256(tok_le.data(), tok_le.size(), page.envelope.prefix_token_sha256);

  page.header.hidden = geom.H;
  page.header.n_layers = geom.nL;
  page.header.n_qsa = model_qsa;
  page.header.n_gdn = model_gdn;
  page.header.n_kv_heads = geom.nkv;
  page.header.head_dim = geom.hd;
  page.header.idx_hd = geom.ihd;
  page.header.idx_kpool = geom.ratio;
  page.header.ple_index = uint32_t(model_ple_idx);
  page.header.hc = geom.HC;
  page.header.gdn_nk = geom.nk;
  page.header.gdn_nv = geom.nv;
  page.header.gdn_dk = geom.dk;
  page.header.gdn_dv = geom.dv;
  page.header.gdn_dconv = geom.dconv;
  page.header.ple_conv_k = geom.ple_conv_k;
  page.header.ple_ngram = geom.ple_ngram;
  page.header.vocab = geom.vocab;
  page.header.kv_type = opts.kv_type;
  page.header.has_mtp = 0u;
  page.header.enable_thinking = 0u;
  page.layers = clayers.data();
  page.n_layer_rows = clayers.size();
  page.ple_conv = ple_view.plehist;
  page.ple_conv_len = ple_elems;
  page.tok_hist = tok_i32.data();
  page.tok_hist_len = tok_i32.size();
  page.last_h_nextn = nextn_buf.data();
  page.last_h_nextn_len = nextn_buf.size();

  uint8_t* raw = nullptr;
  size_t raw_len = 0;
  const mk_status_t st = mk_mhsp_encode(&page, rq, &raw, &raw_len);
  if (st != MK_OK) {
    mk_free(raw);
    set_err(out_err, std::string("mk_mhsp_encode failed: ") + mk_status_str(st));
    return false;
  }
  out_wire.assign(raw, raw + raw_len);
  mk_free(raw);
  return true;
#endif
}

}  // namespace dankattn::mongrelkv
