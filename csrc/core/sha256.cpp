#include "core/sha256.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>

#ifdef __APPLE__
#include <CommonCrypto/CommonDigest.h>
#endif

namespace wxray {

namespace {
std::string to_hex32(const std::array<uint8_t, 32>& digest) {
    char buf[65];
    for (size_t i = 0; i < 32; ++i) {
        std::snprintf(buf + i * 2, 3, "%02x", digest[i]);
    }
    buf[64] = '\0';
    return std::string(buf, 64);
}
}  // namespace

Sha256Streamer::Sha256Streamer() {
#ifdef __APPLE__
    static_assert(sizeof(CC_SHA256_CTX) <= sizeof(ctx_storage_), "CC_SHA256_CTX exceeds storage");
    CC_SHA256_Init(reinterpret_cast<CC_SHA256_CTX*>(ctx_storage_));
#endif
}

void Sha256Streamer::update(const uint8_t* data, size_t len) {
#ifdef __APPLE__
    auto* ctx = reinterpret_cast<CC_SHA256_CTX*>(ctx_storage_);
    constexpr size_t kChunk = 1ULL << 30;
    size_t offset = 0;
    while (offset < len) {
        size_t step = std::min(kChunk, len - offset);
        CC_SHA256_Update(ctx, data + offset, static_cast<CC_LONG>(step));
        offset += step;
    }
#endif
}

std::array<uint8_t, 32> Sha256Streamer::finish_bytes() {
    std::array<uint8_t, 32> out{};
#ifdef __APPLE__
    CC_SHA256_Final(out.data(), reinterpret_cast<CC_SHA256_CTX*>(ctx_storage_));
#endif
    return out;
}

std::string Sha256Streamer::finish_hex() {
    return to_hex32(finish_bytes());
}

std::array<uint8_t, 32> sha256_bytes(const uint8_t* data, size_t len) {
    Sha256Streamer s;
    s.update(data, len);
    return s.finish_bytes();
}

std::string sha256_hex(const uint8_t* data, size_t len) {
    return to_hex32(sha256_bytes(data, len));
}

}  // namespace wxray
