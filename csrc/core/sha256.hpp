#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

namespace wxray {

std::array<uint8_t, 32> sha256_bytes(const uint8_t* data, size_t len);
std::string sha256_hex(const uint8_t* data, size_t len);

class Sha256Streamer {
public:
    Sha256Streamer();
    void update(const uint8_t* data, size_t len);
    std::array<uint8_t, 32> finish_bytes();
    std::string finish_hex();

private:
    alignas(8) uint8_t ctx_storage_[128];
};

}  // namespace wxray
