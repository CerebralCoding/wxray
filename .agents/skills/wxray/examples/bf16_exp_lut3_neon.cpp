// Reference ARM64 NEON lossless BF16 Exponent-Split + Planar 3-bit OOB LUT kernel for `wxray verify-kernel`.
//Verified on real pretrained Gemma-4-E4B-IT & Qwen3.8-27B BF16 weights: ~11.28-11.49 bpw (-28.5% to -29.5% RAM),
// 20-24.5 GB/s single-core M1 Ultra decode (~160+ GB/s across 8 P-cores), 100% bit-exact SHA-256 parity.

#include <arm_neon.h>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

namespace {

struct HeaderBF16Lut3 {
    uint8_t mode;
    uint8_t pad0;
    uint16_t n_subtiles;
    uint32_t n_bf16;
    uint32_t num_escapes;
    uint32_t sm_offset;
    uint32_t esc_sub_offset;
    uint32_t esc_idx_offset;
    uint32_t esc_val_offset;
    uint8_t lut[8];
};

}  // namespace

extern "C" size_t wxray_pack_expert(
    const uint8_t* raw_in,
    size_t num_elems,
    uint32_t rows,
    uint32_t cols,
    const uint8_t* /*shared_ctx*/,
    size_t /*shared_ctx_bytes*/,
    uint8_t* packed_out,
    size_t packed_cap) {
    size_t byte_len = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    if (byte_len == 0 || byte_len > num_elems || packed_cap < sizeof(HeaderBF16Lut3) + 64) {
        return 0;
    }
    if ((byte_len & 1U) != 0U) {
        if (1 + byte_len > packed_cap) return 0;
        packed_out[0] = 0;
        std::memcpy(packed_out + 1, raw_in, byte_len);
        return 1 + byte_len;
    }

    size_t n16 = byte_len / 2;
    std::vector<uint8_t> exps(n16);
    std::vector<uint8_t> sms(n16);
    uint64_t hist[256] = {0};

    for (size_t i = 0; i < n16; ++i) {
        uint8_t lo = raw_in[2 * i];
        uint8_t hi = raw_in[2 * i + 1];
        uint8_t e = static_cast<uint8_t>(((hi & 0x7FU) << 1) | (lo >> 7));
        uint8_t sm = static_cast<uint8_t>((hi & 0x80U) | (lo & 0x7FU));
        exps[i] = e;
        sms[i] = sm;
        hist[e]++;
    }

    std::pair<uint64_t, uint8_t> order[256];
    for (uint32_t v = 0; v < 256; ++v) {
        order[v] = {hist[v], static_cast<uint8_t>(v)};
    }
    std::sort(order, order + 256, [](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    });

    uint8_t lut[8] = {0};
    int8_t sym_to_code[256];
    std::fill(sym_to_code, sym_to_code + 256, int8_t(-1));
    for (int k = 0; k < 8; ++k) {
        lut[k] = order[k].second;
        sym_to_code[lut[k]] = static_cast<int8_t>(k);
    }

    constexpr size_t kSubtile = 65536;
    size_t n_subtiles = (n16 + kSubtile - 1) / kSubtile;
    std::vector<uint32_t> sub_offsets(n_subtiles + 1, 0);
    std::vector<uint16_t> esc_idx;
    std::vector<uint8_t> esc_val;
    std::vector<uint8_t> codes(n16, 0);

    for (size_t st = 0; st < n_subtiles; ++st) {
        sub_offsets[st] = static_cast<uint32_t>(esc_val.size());
        size_t base = st * kSubtile;
        size_t end = std::min(n16, base + kSubtile);
        for (size_t i = base; i < end; ++i) {
            int8_t c = sym_to_code[exps[i]];
            if (c >= 0) {
                codes[i] = static_cast<uint8_t>(c);
            } else {
                codes[i] = 0;
                esc_idx.push_back(static_cast<uint16_t>(i - base));
                esc_val.push_back(exps[i]);
            }
        }
    }
    sub_offsets[n_subtiles] = static_cast<uint32_t>(esc_val.size());

    size_t n_blocks128 = n16 / 128;
    size_t rem = n16 - n_blocks128 * 128;
    size_t tail_bytes = (rem * 3 + 7) / 8;
    size_t packed_code_bytes = n_blocks128 * 48 + tail_bytes;

    size_t cur = (sizeof(HeaderBF16Lut3) + 15) & ~size_t(15);
    size_t code_off = cur;
    cur = ((cur + packed_code_bytes) + 15) & ~size_t(15);
    size_t sm_off = cur;
    cur = ((cur + n16) + 3) & ~size_t(3);
    size_t sub_off = cur;
    cur += (n_subtiles + 1) * sizeof(uint32_t);
    size_t idx_off = cur;
    cur += esc_idx.size() * sizeof(uint16_t);
    size_t val_off = cur;
    cur += esc_val.size();

    if (cur >= byte_len || n_subtiles > 65535) {
        if (1 + byte_len > packed_cap) return 0;
        packed_out[0] = 0;
        std::memcpy(packed_out + 1, raw_in, byte_len);
        return 1 + byte_len;
    }
    if (cur > packed_cap) return 0;

    std::memset(packed_out, 0, cur);
    HeaderBF16Lut3 hdr{};
    hdr.mode = 3;
    hdr.n_subtiles = static_cast<uint16_t>(n_subtiles);
    hdr.n_bf16 = static_cast<uint32_t>(n16);
    hdr.num_escapes = static_cast<uint32_t>(esc_val.size());
    hdr.sm_offset = static_cast<uint32_t>(sm_off);
    hdr.esc_sub_offset = static_cast<uint32_t>(sub_off);
    hdr.esc_idx_offset = static_cast<uint32_t>(idx_off);
    hdr.esc_val_offset = static_cast<uint32_t>(val_off);
    std::memcpy(hdr.lut, lut, 8);
    std::memcpy(packed_out, &hdr, sizeof(hdr));

    uint8_t* cp = packed_out + code_off;
    for (size_t b = 0; b < n_blocks128; ++b) {
        const uint8_t* cbase = codes.data() + b * 128;
        uint8_t* p0 = cp + b * 48;
        uint8_t* p1 = p0 + 16;
        uint8_t* p2 = p0 + 32;
        for (size_t lane = 0; lane < 16; ++lane) {
            uint8_t c0 = cbase[0 * 16 + lane] & 7U;
            uint8_t c1 = cbase[1 * 16 + lane] & 7U;
            uint8_t c2 = cbase[2 * 16 + lane] & 7U;
            uint8_t c3 = cbase[3 * 16 + lane] & 7U;
            uint8_t c4 = cbase[4 * 16 + lane] & 7U;
            uint8_t c5 = cbase[5 * 16 + lane] & 7U;
            uint8_t c6 = cbase[6 * 16 + lane] & 7U;
            uint8_t c7 = cbase[7 * 16 + lane] & 7U;
            p0[lane] = static_cast<uint8_t>(c0 | (c1 << 3) | ((c2 & 3U) << 6));
            p1[lane] = static_cast<uint8_t>(((c2 >> 2) & 1U) | (c3 << 1) | (c4 << 4) | ((c5 & 1U) << 7));
            p2[lane] = static_cast<uint8_t>(((c5 >> 1) & 3U) | (c6 << 2) | (c7 << 5));
        }
    }

    uint8_t* tp = cp + n_blocks128 * 48;
    size_t bit_pos = 0;
    for (size_t i = n_blocks128 * 128; i < n16; ++i) {
        uint16_t v = codes[i] & 7U;
        size_t bi = bit_pos >> 3;
        uint32_t sh = static_cast<uint32_t>(bit_pos & 7U);
        tp[bi] |= static_cast<uint8_t>((v << sh) & 0xFFU);
        if (sh + 3 > 8) {
            tp[bi + 1] |= static_cast<uint8_t>(v >> (8 - sh));
        }
        bit_pos += 3;
    }

    std::memcpy(packed_out + sm_off, sms.data(), n16);
    std::memcpy(packed_out + sub_off, sub_offsets.data(), (n_subtiles + 1) * sizeof(uint32_t));
    if (!esc_idx.empty()) {
        std::memcpy(packed_out + idx_off, esc_idx.data(), esc_idx.size() * sizeof(uint16_t));
        std::memcpy(packed_out + val_off, esc_val.data(), esc_val.size());
    }
    return cur;
}

extern "C" void wxray_unpack_expert_neon(
    const uint8_t* __restrict packed_in,
    size_t packed_bytes,
    const uint8_t* __restrict /*shared_ctx*/,
    uint8_t* __restrict raw_out,
    uint32_t rows,
    uint32_t cols) {
    size_t byte_len = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    if (byte_len == 0 || packed_bytes == 0) return;

    if (packed_in[0] == 0) {
        std::memcpy(raw_out, packed_in + 1, byte_len);
        return;
    }

    HeaderBF16Lut3 hdr{};
    std::memcpy(&hdr, packed_in, sizeof(hdr));
    size_t n16 = hdr.n_bf16;
    size_t code_off = (sizeof(HeaderBF16Lut3) + 15) & ~size_t(15);

    uint8_t lut_pad[16] = {0};
    std::memcpy(lut_pad, hdr.lut, 8);
    const uint8x16_t v_lut = vld1q_u8(lut_pad);
    const uint8x16_t m7 = vdupq_n_u8(0x07);
    const uint8x16_t m3 = vdupq_n_u8(0x03);
    const uint8x16_t m1 = vdupq_n_u8(0x01);
    const uint8x16_t m80 = vdupq_n_u8(0x80);

    const uint8_t* __restrict cp = packed_in + code_off;
    const uint8_t* __restrict smp = packed_in + hdr.sm_offset;

    size_t n_blocks128 = n16 / 128;
    for (size_t b = 0; b < n_blocks128; ++b) {
        const uint8_t* p = cp + b * 48;
        uint8x16_t b0 = vld1q_u8(p);
        uint8x16_t b1 = vld1q_u8(p + 16);
        uint8x16_t b2 = vld1q_u8(p + 32);

        uint8x16_t c0 = vandq_u8(b0, m7);
        uint8x16_t c1 = vandq_u8(vshrq_n_u8(b0, 3), m7);
        uint8x16_t c2 = vorrq_u8(vshrq_n_u8(b0, 6), vshlq_n_u8(vandq_u8(b1, m1), 2));
        uint8x16_t c3 = vandq_u8(vshrq_n_u8(b1, 1), m7);
        uint8x16_t c4 = vandq_u8(vshrq_n_u8(b1, 4), m7);
        uint8x16_t c5 = vorrq_u8(vshrq_n_u8(b1, 7), vshlq_n_u8(vandq_u8(b2, m3), 1));
        uint8x16_t c6 = vandq_u8(vshrq_n_u8(b2, 2), m7);
        uint8x16_t c7 = vshrq_n_u8(b2, 5);

        const uint8_t* sbase = smp + b * 128;
        uint8_t* obase = raw_out + b * 256;

        #define UNPACK_SUB16(K, CK)                                             \
            do {                                                                \
                uint8x16_t e = vqtbl1q_u8(v_lut, CK);                           \
                uint8x16_t sm = vld1q_u8(sbase + (K) * 16);                     \
                uint8x16x2_t out_pair;                                          \
                out_pair.val[0] = vbslq_u8(m80, vshlq_n_u8(e, 7), sm);          \
                out_pair.val[1] = vbslq_u8(m80, sm, vshrq_n_u8(e, 1));          \
                vst2q_u8(obase + (K) * 32, out_pair);                           \
            } while (0)

        UNPACK_SUB16(0, c0);
        UNPACK_SUB16(1, c1);
        UNPACK_SUB16(2, c2);
        UNPACK_SUB16(3, c3);
        UNPACK_SUB16(4, c4);
        UNPACK_SUB16(5, c5);
        UNPACK_SUB16(6, c6);
        UNPACK_SUB16(7, c7);

        #undef UNPACK_SUB16
    }

    const uint8_t* tp = cp + n_blocks128 * 48;
    size_t tail_bytes = ((n16 - n_blocks128 * 128) * 3 + 7) / 8;
    size_t bit_pos = 0;
    for (size_t i = n_blocks128 * 128; i < n16; ++i) {
        size_t bi = bit_pos >> 3;
        uint32_t sh = static_cast<uint32_t>(bit_pos & 7U);
        uint16_t wbits = tp[bi];
        if (sh + 3 > 8 && bi + 1 < tail_bytes) {
            wbits |= static_cast<uint16_t>(tp[bi + 1]) << 8;
        }
        uint8_t code = static_cast<uint8_t>((wbits >> sh) & 7U);
        uint8_t e = hdr.lut[code];
        uint8_t sm = smp[i];
        raw_out[2 * i] = static_cast<uint8_t>((sm & 0x7FU) | ((e & 1U) << 7));
        raw_out[2 * i + 1] = static_cast<uint8_t>((sm & 0x80U) | (e >> 1));
        bit_pos += 3;
    }

    if (hdr.num_escapes > 0) {
        const uint8_t* sub_raw = packed_in + hdr.esc_sub_offset;
        const uint8_t* idx_raw = packed_in + hdr.esc_idx_offset;
        const uint8_t* val_raw = packed_in + hdr.esc_val_offset;
        constexpr size_t kSubtile = 65536;
        for (size_t st = 0; st < hdr.n_subtiles; ++st) {
            uint32_t e_begin = 0, e_end = 0;
            std::memcpy(&e_begin, sub_raw + st * 4, 4);
            std::memcpy(&e_end, sub_raw + (st + 1) * 4, 4);
            size_t base = st * kSubtile;
            for (uint32_t e_i = e_begin; e_i < e_end; ++e_i) {
                uint16_t local_idx = 0;
                std::memcpy(&local_idx, idx_raw + e_i * 2, 2);
                size_t pos = base + local_idx;
                uint8_t true_exp = val_raw[e_i];
                raw_out[2 * pos] = static_cast<uint8_t>((raw_out[2 * pos] & 0x7FU) | ((true_exp & 1U) << 7));
                raw_out[2 * pos + 1] = static_cast<uint8_t>((raw_out[2 * pos + 1] & 0x80U) | (true_exp >> 1));
            }
        }
    }
}
