#include <algorithm>
#include <numeric>
#include <array>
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


void append_u32le(std::vector<uint8_t>& out, uint32_t value) {
    out.push_back(static_cast<uint8_t>(value & 0xFFu));
    out.push_back(static_cast<uint8_t>((value >> 8) & 0xFFu));
    out.push_back(static_cast<uint8_t>((value >> 16) & 0xFFu));
    out.push_back(static_cast<uint8_t>((value >> 24) & 0xFFu));
}

std::vector<uint8_t> encode_byte_lane(const uint8_t* source, size_t count) {
    std::vector<uint8_t> best;
    best.reserve(count + 1);
    best.push_back(0);
    best.insert(best.end(), source, source + count);
    size_t best_size = best.size();

    constexpr unsigned palette_sizes[] = {1, 3, 7, 15, 31, 63, 127};
    std::array<uint32_t, 256> frequencies{};
    std::vector<uint8_t> lane(count);
    std::vector<uint8_t> codes(count);
    std::vector<uint16_t> order(256);
    std::array<int16_t, 256> lookup{};

    for (unsigned transform = 0; transform <= 1; ++transform) {
        frequencies.fill(0);
        if (transform == 0) {
            if (count != 0) std::memcpy(lane.data(), source, count);
        } else {
            uint8_t previous = 0;
            for (size_t i = 0; i < count; ++i) {
                const uint8_t current = source[i];
                lane[i] = static_cast<uint8_t>(current ^ previous);
                previous = current;
            }
        }

        for (size_t i = 0; i < count; ++i) ++frequencies[lane[i]];
        for (unsigned i = 0; i < 256; ++i) order[i] = static_cast<uint16_t>(i);
        std::stable_sort(order.begin(), order.end(), [&](uint16_t a, uint16_t b) {
            return frequencies[a] > frequencies[b];
        });

        for (unsigned palette_size : palette_sizes) {
            uint64_t covered = 0;
            for (unsigned i = 0; i < palette_size; ++i) {
                covered += frequencies[order[i]];
            }
            const size_t escape_count = count - static_cast<size_t>(covered);
            const unsigned width = bits_for_limit(palette_size);
            const size_t packed_size =
                (count * static_cast<size_t>(width) + 7) / 8;
            const size_t candidate_size =
                static_cast<size_t>(7) + palette_size + packed_size + escape_count;
            if (candidate_size >= best_size) continue;

            lookup.fill(-1);
            std::vector<uint8_t> candidate;
            candidate.reserve(candidate_size);
            candidate.push_back(1);
            candidate.push_back(static_cast<uint8_t>(palette_size));
            candidate.push_back(static_cast<uint8_t>(transform));
            append_u32le(candidate, static_cast<uint32_t>(escape_count));
            for (unsigned i = 0; i < palette_size; ++i) {
                const uint8_t value = static_cast<uint8_t>(order[i]);
                candidate.push_back(value);
                lookup[value] = static_cast<int16_t>(i);
            }

            std::fill(codes.begin(), codes.end(), static_cast<uint8_t>(0));
            for (size_t i = 0; i < count; ++i) {
                const int16_t code = lookup[lane[i]];
                codes[i] = code >= 0
                    ? static_cast<uint8_t>(code)
                    : static_cast<uint8_t>(palette_size);
            }

            const size_t packed_offset = candidate.size();
            candidate.resize(packed_offset + packed_size, 0);
            for (size_t i = 0; i < count; ++i) {
                const uint8_t code = codes[i];
                const size_t bit_pos = i * static_cast<size_t>(width);
                for (unsigned bit = 0; bit < width; ++bit) {
                    if ((code & (1u << bit)) != 0) {
                        const size_t out_bit = bit_pos + bit;
                        candidate[packed_offset + (out_bit >> 3)] |=
                            static_cast<uint8_t>(1u << (out_bit & 7u));
                    }
                }
            }

            for (size_t i = 0; i < count; ++i) {
                if (codes[i] == palette_size) candidate.push_back(lane[i]);
            }
            if (candidate.size() != candidate_size) continue;
            best = std::move(candidate);
            best_size = candidate_size;
        }
    }
    return best;
}

std::vector<uint8_t> encode_lane_block(const uint8_t* raw_words, size_t count) {
    std::vector<uint8_t> low(count);
    std::vector<uint8_t> high(count);
    for (size_t i = 0; i < count; ++i) {
        low[i] = raw_words[2 * i];
        high[i] = raw_words[2 * i + 1];
    }
    std::vector<uint8_t> low_payload = encode_byte_lane(low.data(), count);
    std::vector<uint8_t> high_payload = encode_byte_lane(high.data(), count);

    std::vector<uint8_t> result;
    result.reserve(8 + low_payload.size() + high_payload.size());
    append_u32le(result, static_cast<uint32_t>(low_payload.size()));
    append_u32le(result, static_cast<uint32_t>(high_payload.size()));
    result.insert(result.end(), low_payload.begin(), low_payload.end());
    result.insert(result.end(), high_payload.begin(), high_payload.end());
    return result;
}

std::vector<uint8_t> encode_palette_stream(
    const uint8_t* source,
    size_t source_len,
    uint32_t block_words
) {
    if ((source_len & 1u) != 0) {
        if (source_len >= 8 && std::memcmp(source, kMagic, 8) == 0) {
            std::vector<uint8_t> wrapped(kMagic, kMagic + 8);
            wrapped.push_back(0);
            wrapped.insert(wrapped.end(), source, source + source_len);
            return wrapped;
        }
        return std::vector<uint8_t>(source, source + source_len);
    }

    if (block_words == 0) return {};
    const size_t total_words = source_len / 2;
    const size_t block_count =
        (total_words + static_cast<size_t>(block_words) - 1) / block_words;

    std::vector<uint8_t> encoded;
    encoded.reserve(17 + source_len / 2);
    encoded.insert(encoded.end(), kMagic, kMagic + 8);
    encoded.push_back(1);
    append_u32le(encoded, block_words);
    append_u32le(encoded, static_cast<uint32_t>(block_count));

    size_t word_offset = 0;
    for (size_t block = 0; block < block_count; ++block) {
        const size_t count = std::min(
            static_cast<size_t>(block_words), total_words - word_offset
        );
        const uint8_t* raw_block = source + 2 * word_offset;
        const size_t raw_block_size = count * 2;
        std::vector<uint8_t> lane_payload =
            encode_lane_block(raw_block, count);

        if (lane_payload.size() < raw_block_size) {
            append_u32le(encoded, static_cast<uint32_t>(count));
            encoded.push_back(1);
            append_u32le(encoded, static_cast<uint32_t>(lane_payload.size()));
            encoded.insert(encoded.end(), lane_payload.begin(), lane_payload.end());
        } else {
            append_u32le(encoded, static_cast<uint32_t>(count));
            encoded.push_back(0);
            append_u32le(encoded, static_cast<uint32_t>(raw_block_size));
            encoded.insert(encoded.end(), raw_block, raw_block + raw_block_size);
        }
        word_offset += count;
    }

    if (encoded.size() < source_len) return encoded;
    if (source_len >= 8 && std::memcmp(source, kMagic, 8) == 0) {
        std::vector<uint8_t> wrapped(kMagic, kMagic + 8);
        wrapped.push_back(0);
        wrapped.insert(wrapped.end(), source, source + source_len);
        return wrapped;
    }
    return std::vector<uint8_t>(source, source + source_len);
}

} // namespace

extern "C" int rfs2_palette_encode(
    const uint8_t* src,
    size_t src_len,
    uint32_t block_words,
    uint8_t* dst,
    size_t dst_cap,
    size_t* written,
    char* error,
    size_t error_cap
) {
    if (written == nullptr) return fail(error, error_cap, "null written pointer", 20);
    *written = 0;
    if ((src == nullptr && src_len != 0) || (dst == nullptr && dst_cap != 0)) {
        return fail(error, error_cap, "null input or output pointer", 21);
    }
    if (block_words == 0) return fail(error, error_cap, "zero block geometry", 22);
    try {
        const std::vector<uint8_t> encoded = encode_palette_stream(src, src_len, block_words);
        if (encoded.size() > dst_cap) return fail(error, error_cap, "encode output buffer too small", 23);
        if (!encoded.empty()) std::memcpy(dst, encoded.data(), encoded.size());
        *written = encoded.size();
        if (error != nullptr && error_cap > 0) error[0] = '\0';
        return 0;
    } catch (...) {
        return fail(error, error_cap, "native palette encoder allocation or runtime failure", 24);
    }
}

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
