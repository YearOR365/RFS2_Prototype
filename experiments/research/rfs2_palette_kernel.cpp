#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace {

constexpr uint8_t kMagic[8] = {'R', '2', 'P', 'A', 'L', '0', '0', '1'};

int fail(char* error, size_t error_cap, const char* message, int code) {
    if (error != nullptr && error_cap > 0) {
        const size_t n = std::min(error_cap - 1, std::strlen(message));
        std::memcpy(error, message, n);
        error[n] = '\0';
    }
    return code;
}

uint32_t read_u32le(const uint8_t* p) {
    return static_cast<uint32_t>(p[0])
        | (static_cast<uint32_t>(p[1]) << 8)
        | (static_cast<uint32_t>(p[2]) << 16)
        | (static_cast<uint32_t>(p[3]) << 24);
}

unsigned bits_for_limit(unsigned limit) {
    unsigned width = 0;
    do {
        ++width;
        limit >>= 1;
    } while (limit != 0);
    return width;
}

bool decode_byte_lane(
    const uint8_t* src,
    size_t src_len,
    size_t count,
    uint8_t* dst
) {
    if (src_len < 1) return false;

    if (src[0] == 0) {
        if (src_len != count + 1) return false;
        if (count != 0) std::memcpy(dst, src + 1, count);
        return true;
    }

    if (src[0] != 1 || src_len < 7) return false;

    const unsigned palette_size = src[1];
    const unsigned transform = src[2];
    const uint32_t escape_count = read_u32le(src + 3);
    if (palette_size == 0 || palette_size > 127 || transform > 1) return false;
    if (escape_count > count) return false;

    const unsigned width = bits_for_limit(palette_size);
    const size_t bit_count = count * static_cast<size_t>(width);
    const size_t packed_len = (bit_count + 7) / 8;
    const size_t expected_len =
        static_cast<size_t>(7) + palette_size + packed_len + escape_count;
    if (expected_len != src_len) return false;

    const uint8_t* palette = src + 7;
    const uint8_t* packed = palette + palette_size;
    const uint8_t* escapes = packed + packed_len;
    const unsigned mask = (1u << width) - 1u;
    size_t escape_pos = 0;

    for (size_t i = 0; i < count; ++i) {
        const size_t bit_pos = i * static_cast<size_t>(width);
        const size_t byte_pos = bit_pos >> 3;
        const unsigned shift = static_cast<unsigned>(bit_pos & 7u);
        uint16_t window = packed[byte_pos];
        if (byte_pos + 1 < packed_len) {
            window |= static_cast<uint16_t>(packed[byte_pos + 1]) << 8;
        }
        const unsigned code = (window >> shift) & mask;

        if (code < palette_size) {
            dst[i] = palette[code];
        } else if (code == palette_size && escape_pos < escape_count) {
            dst[i] = escapes[escape_pos++];
        } else {
            return false;
        }
    }

    if (escape_pos != escape_count) return false;

    if (transform != 0) {
        uint8_t accumulator = 0;
        for (size_t i = 0; i < count; ++i) {
            accumulator ^= dst[i];
            dst[i] = accumulator;
        }
    }
    return true;
}

bool decode_lane_block(
    const uint8_t* src,
    size_t src_len,
    size_t count,
    uint8_t* dst
) {
    if (src_len < 8) return false;
    const uint32_t low_len = read_u32le(src);
    const uint32_t high_len = read_u32le(src + 4);
    if (static_cast<size_t>(8) + low_len + high_len != src_len) return false;

    std::vector<uint8_t> low(count);
    std::vector<uint8_t> high(count);

    if (!decode_byte_lane(src + 8, low_len, count, low.data())) return false;
    if (!decode_byte_lane(src + 8 + low_len, high_len, count, high.data())) return false;

    for (size_t i = 0; i < count; ++i) {
        dst[2 * i] = low[i];
        dst[2 * i + 1] = high[i];
    }
    return true;
}

} // namespace

extern "C" int rfs2_palette_decode(
    const uint8_t* src,
    size_t src_len,
    uint8_t* dst,
    size_t raw_len,
    char* error,
    size_t error_cap
) {
    if ((src == nullptr && src_len != 0) || (dst == nullptr && raw_len != 0)) {
        return fail(error, error_cap, "null input or output pointer", 1);
    }

    if (src_len < 8 || std::memcmp(src, kMagic, 8) != 0) {
        if (src_len != raw_len) {
            return fail(error, error_cap, "unmarked RAW size mismatch", 2);
        }
        if (raw_len != 0) std::memcpy(dst, src, raw_len);
        return 0;
    }

    if (src_len < 9) {
        return fail(error, error_cap, "truncated research stream header", 3);
    }

    const uint8_t stream_mode = src[8];
    if (stream_mode == 0) {
        if (src_len - 9 != raw_len) {
            return fail(error, error_cap, "wrapped RAW size mismatch", 4);
        }
        if (raw_len != 0) std::memcpy(dst, src + 9, raw_len);
        return 0;
    }

    if (stream_mode != 1 || src_len < 17 || (raw_len & 1u) != 0) {
        return fail(error, error_cap, "invalid palette stream marker", 5);
    }

    const uint32_t block_words = read_u32le(src + 9);
    const uint32_t block_count = read_u32le(src + 13);
    if (block_words == 0) {
        return fail(error, error_cap, "zero block geometry", 6);
    }

    const size_t total_words = raw_len / 2;
    const size_t expected_blocks =
        (total_words + static_cast<size_t>(block_words) - 1) / block_words;
    if (block_count != expected_blocks) {
        return fail(error, error_cap, "block count mismatch", 7);
    }

    size_t pos = 17;
    size_t word_offset = 0;
    for (uint32_t block = 0; block < block_count; ++block) {
        if (pos + 9 > src_len) {
            return fail(error, error_cap, "truncated block descriptor", 8);
        }

        const uint32_t count = read_u32le(src + pos);
        const uint8_t block_mode = src[pos + 4];
        const uint32_t payload_len = read_u32le(src + pos + 5);
        pos += 9;

        if (count == 0 || count > block_words ||
            static_cast<size_t>(payload_len) > src_len - pos ||
            static_cast<size_t>(count) > total_words - word_offset) {
            return fail(error, error_cap, "invalid block descriptor", 9);
        }

        uint8_t* out = dst + 2 * word_offset;
        const uint8_t* payload = src + pos;

        if (block_mode == 0) {
            if (payload_len != count * 2u) {
                return fail(error, error_cap, "RAW block size mismatch", 10);
            }
            std::memcpy(out, payload, payload_len);
        } else if (block_mode == 1) {
            if (!decode_lane_block(payload, payload_len, count, out)) {
                return fail(error, error_cap, "invalid byte-lane payload", 11);
            }
        } else {
            return fail(error, error_cap, "unsupported block mode in lane decoder", 12);
        }

        pos += payload_len;
        word_offset += count;
    }

    if (pos != src_len || word_offset != total_words) {
        return fail(error, error_cap, "trailing or missing stream data", 13);
    }
    if (error != nullptr && error_cap > 0) error[0] = '\0';
    return 0;
}
