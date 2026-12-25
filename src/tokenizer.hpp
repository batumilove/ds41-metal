#pragma once
#include "tokenizer_split.hpp"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>
#include <queue>
#include <memory>
#include <mutex>

namespace ds41 {

struct ToolCallItem {
    std::string id;
    std::string name;
    std::string arguments_json; // raw JSON object string
};

struct ChatMessage {
    std::string role;              // "system", "user", "assistant", "tool"
    std::string content;
    std::string reasoning_content;
    std::string tool_call_id;
    std::vector<ToolCallItem> tool_calls;
};

struct BPETokenizer {
    uint32_t vocab_size = 0;
    int32_t byte_to_id[256];
    std::vector<std::string> id_to_str;
    struct MergeVal { uint32_t rank; int32_t id; };
    std::unordered_map<uint64_t, MergeVal> merges;
    std::vector<std::pair<std::string, int32_t>> specials;
    std::unordered_map<std::string, int32_t> special_map;

    int32_t bos_id = 0;
    int32_t eos_id = 1;
    int32_t system_id = 128799;
    int32_t user_id = 128803;
    int32_t assistant_id = 128804;
    int32_t think_start_id = 128821;
    int32_t think_end_id = 128822;
    int32_t dsml_id = 128825;
    size_t max_special_len = 0;

    // Optional incremental prompt tokenization (--incremental-tokenize).
    // Disabled by default; when off no cache state is allocated or read.
    struct IncrementalEntry {
        std::string text;
        std::vector<int32_t> ids;
        std::vector<size_t> offsets;
        bool ends_with_special = false;
        bool chunk_boundary_known = false;
        size_t last_chunk_start_offset = 0;
        uint64_t stamp = 0;
        bool valid = false;
    };
    struct IncrementalState {
        std::mutex mu;
        std::vector<IncrementalEntry> entries;
        uint64_t clock = 0;
        uint64_t full_encodes = 0;
        uint64_t exact_hits = 0;
        uint64_t splices = 0;
        uint64_t fallbacks = 0;
    };
    struct IncrementalStats {
        uint64_t full_encodes = 0;
        uint64_t exact_hits = 0;
        uint64_t splices = 0;
        uint64_t fallbacks = 0;
    };
    static constexpr size_t incremental_capacity = 8;
    static constexpr size_t incremental_overlap_tokens = 8;
    bool incremental_enabled = false;
    mutable std::shared_ptr<IncrementalState> incremental_state;

    void set_incremental_tokenize(bool on) {
        incremental_enabled = on;
        if (on && !incremental_state) incremental_state = std::make_shared<IncrementalState>();
    }
    IncrementalStats incremental_stats() const {
        IncrementalStats out;
        if (!incremental_state) return out;
        std::lock_guard<std::mutex> lock(incremental_state->mu);
        out.full_encodes = incremental_state->full_encodes;
        out.exact_hits = incremental_state->exact_hits;
        out.splices = incremental_state->splices;
        out.fallbacks = incremental_state->fallbacks;
        return out;
    }

    struct SpecialNode {
        std::unordered_map<unsigned char, size_t> next;
        int32_t id = -1;
    };
    std::vector<SpecialNode> special_trie;

    bool init(const std::string& bin_path) {
        FILE* f = std::fopen(bin_path.c_str(), "rb");
        if (!f) return false;
        char magic[4];
        if (std::fread(magic, 1, 4, f) != 4 || std::memcmp(magic, "TOK1", 4) != 0) { std::fclose(f); return false; }
        uint32_t n_merges = 0, n_specials = 0;
        std::fread(&vocab_size, 4, 1, f);
        std::fread(&n_merges, 4, 1, f);
        std::fread(&n_specials, 4, 1, f);
        std::fread(byte_to_id, 4, 256, f);

        id_to_str.resize(vocab_size);
        for (uint32_t i = 0; i < vocab_size; ++i) {
            uint16_t len = 0;
            std::fread(&len, 2, 1, f);
            id_to_str[i].resize(len);
            if (len > 0) std::fread(id_to_str[i].data(), 1, len, f);
        }

        merges.reserve(n_merges * 2);
        for (uint32_t r = 0; r < n_merges; ++r) {
            int32_t trip[3];
            std::fread(trip, 4, 3, f);
            uint64_t key = (uint64_t(uint32_t(trip[0])) << 32) | uint32_t(trip[1]);
            merges[key] = MergeVal{r, trip[2]};
        }

        specials.reserve(n_specials);
        for (uint32_t i = 0; i < n_specials; ++i) {
            uint16_t len = 0; int32_t tid = 0;
            std::fread(&len, 2, 1, f);
            std::fread(&tid, 4, 1, f);
            std::string s(len, '\0');
            if (len > 0) std::fread(s.data(), 1, len, f);
            specials.push_back({s, tid});
            special_map[s] = tid;
        }
        std::fclose(f);

        auto find_sp = [&](const char* k, int32_t def) {
            auto it = special_map.find(k);
            return it != special_map.end() ? it->second : def;
        };
        bos_id         = find_sp("<｜begin▁of▁sentence｜>", 0);
        eos_id         = find_sp("<｜end▁of▁sentence｜>", 1);
        system_id      = find_sp("<｜System｜>", 128799);
        user_id        = find_sp("<｜User｜>", 128803);
        assistant_id   = find_sp("<｜Assistant｜>", 128804);
        think_start_id = find_sp("<think>", 128821);
        think_end_id   = find_sp("</think>", 128822);
        dsml_id        = find_sp("｜DSML｜", 128825);

        max_special_len = 0;
        for (const auto& special : specials)
            if (special.first.size() > max_special_len) max_special_len = special.first.size();
        special_trie.clear();
        special_trie.emplace_back();
        for (const auto& special : specials) {
            size_t node = 0;
            for (unsigned char c : special.first) {
                auto entry = special_trie[node].next.emplace(c, special_trie.size());
                size_t next = entry.first->second;
                if (entry.second) special_trie.emplace_back();
                node = next;
            }
            special_trie[node].id = special.second;
        }
        return true;
    }

    void bpe_chunk(std::string_view chunk, std::vector<int32_t>& out) const {
        if (chunk.empty()) return;
        if (chunk.size() <= 64) {
            std::vector<int32_t> syms;
            syms.reserve(chunk.size());
            for (unsigned char c : chunk) syms.push_back(byte_to_id[c]);
    
            while (syms.size() >= 2) {
                uint32_t best_rank = UINT32_MAX;
                int32_t best_id = -1;
                size_t best_pos = 0;
                for (size_t i = 0; i + 1 < syms.size(); ++i) {
                    uint64_t key = (uint64_t(uint32_t(syms[i])) << 32) | uint32_t(syms[i + 1]);
                    auto it = merges.find(key);
                    if (it != merges.end() && it->second.rank < best_rank) {
                        best_rank = it->second.rank;
                        best_id = it->second.id;
                        best_pos = i;
                    }
                }
                if (best_rank == UINT32_MAX) break;
                syms[best_pos] = best_id;
                syms.erase(syms.begin() + best_pos + 1);
            }
            out.insert(out.end(), syms.begin(), syms.end());
            return;
        }
        // Long pieces use an indexed linked list and a heap of adjacent pairs.
        // Original byte positions remain ordered after removal, so (rank,left)
        // preserves the scan algorithm's exact lowest-rank/leftmost tie rule.
        const size_t none = chunk.size();
        struct Node {
            int32_t id;
            size_t previous, next, version = 0;
            bool alive = true;
        };
        struct Pair {
            uint32_t rank;
            size_t left, version;
            int32_t merged_id;
        };
        struct Later {
            bool operator()(const Pair& a, const Pair& b) const {
                return a.rank != b.rank ? a.rank > b.rank : a.left > b.left;
            }
        };
        std::vector<Node> nodes;
        nodes.reserve(chunk.size());
        for (size_t i = 0; i < chunk.size(); ++i)
            nodes.push_back(Node{byte_to_id[(unsigned char)chunk[i]], i ? i-1 : none,
                                 i+1 < chunk.size() ? i+1 : none});
        std::priority_queue<Pair, std::vector<Pair>, Later> pairs;
        auto offer = [&](size_t left) {
            if (left == none || !nodes[left].alive || nodes[left].next == none) return;
            const auto& node = nodes[left];
            uint64_t key = (uint64_t(uint32_t(node.id)) << 32) | uint32_t(nodes[node.next].id);
            auto found = merges.find(key);
            if (found != merges.end() && found->second.rank != UINT32_MAX)
                pairs.push(Pair{found->second.rank, left, node.version, found->second.id});
        };
        for (size_t i = 0; i < nodes.size(); ++i) offer(i);
        while (!pairs.empty()) {
            Pair pair = pairs.top();
            pairs.pop();
            auto& left = nodes[pair.left];
            if (!left.alive || left.version != pair.version || left.next == none) continue;
            size_t right = left.next, before = left.previous, after = nodes[right].next;
            left.id = pair.merged_id;
            left.next = after;
            ++left.version;
            nodes[right].alive = false;
            if (after != none) nodes[after].previous = pair.left;
            // Only these two adjacent pairs changed. Invalidate old heap entries
            // even when a synthetic merge table produces the same token ID.
            if (before != none) ++nodes[before].version;
            offer(before);
            offer(pair.left);
        }
        for (size_t i = 0; i != none; i = nodes[i].next) out.push_back(nodes[i].id);
    }

    void encode_plain(std::string_view text, std::vector<int32_t>& out) const {
        for (const auto& part : pretokenize_v41(text)) bpe_chunk(part, out);
    }

    // Match every configured added token, longest first at each byte position.
    std::vector<int32_t> encode(std::string_view text) const {
        std::vector<int32_t> out;
        out.reserve(text.size() / 3 + 16);
        size_t pos = 0, plain_start = 0;
        while (pos < text.size()) {
            size_t node = 0, best_len = 0;
            int32_t best_id = -1;
            if (!special_trie.empty()) {
                for (size_t end = pos; end < text.size(); ++end) {
                    auto found = special_trie[node].next.find((unsigned char)text[end]);
                    if (found == special_trie[node].next.end()) break;
                    node = found->second;
                    if (special_trie[node].id >= 0) {
                        best_len = end - pos + 1;
                        best_id = special_trie[node].id;
                    }
                }
            }
            if (best_id < 0) { ++pos; continue; }
            if (pos > plain_start) encode_plain(text.substr(plain_start, pos-plain_start), out);
            out.push_back(best_id);
            pos += best_len;
            plain_start = pos;
        }
        if (plain_start < text.size()) encode_plain(text.substr(plain_start), out);
        return out;
    }

    struct EncodeMeta {
        std::vector<size_t> offsets;
        bool ends_with_special = false;
        bool chunk_boundary_known = false;
        size_t last_chunk_start_offset = 0;
        bool valid = true;
    };

    static bool is_valid_utf8(std::string_view s) {
        size_t i = 0;
        while (i < s.size()) {
            unsigned char c = static_cast<unsigned char>(s[i]);
            if (c < 0x80) { ++i; continue; }
            size_t extra = 0;
            uint32_t cp = 0;
            if (c >= 0xC2 && c <= 0xDF) { extra = 1; cp = c & 0x1Fu; }
            else if (c >= 0xE0 && c <= 0xEF) { extra = 2; cp = c & 0x0Fu; }
            else if (c >= 0xF0 && c <= 0xF4) { extra = 3; cp = c & 0x07u; }
            else return false;
            if (s.size() - i <= extra) return false;
            for (size_t k = 1; k <= extra; ++k) {
                unsigned char cc = static_cast<unsigned char>(s[i + k]);
                if ((cc & 0xC0) != 0x80) return false;
                cp = (cp << 6) | (cc & 0x3Fu);
            }
            if (extra == 2 && (cp < 0x800 || (cp >= 0xD800 && cp <= 0xDFFF))) return false;
            if (extra == 3 && (cp < 0x10000 || cp > 0x10FFFF)) return false;
            i += extra + 1;
        }
        return true;
    }

    static bool is_utf8_boundary(std::string_view s, size_t offset) {
        return offset >= s.size() ||
               (static_cast<unsigned char>(s[offset]) & 0xC0) != 0x80;
    }

    bool decoded_matches(const std::vector<int32_t>& ids, std::string_view text) const {
        size_t pos = 0;
        for (int32_t id : ids) {
            if (id < 0 || uint32_t(id) >= id_to_str.size()) return false;
            const std::string& s = id_to_str[uint32_t(id)];
            if (pos > text.size() || s.size() > text.size() - pos) return false;
            if (!s.empty() && std::memcmp(text.data() + pos, s.data(), s.size()) != 0) return false;
            pos += s.size();
        }
        return pos == text.size();
    }

    // Mirrors encode() token for token while recording each token's byte start,
    // the final plain pretoken chunk boundary, and whether the text ends in a
    // complete special token. The offline test asserts parity with encode().
    void encode_plain_meta(std::string_view text, size_t base,
                           std::vector<int32_t>& out, EncodeMeta& meta) const {
        size_t cursor = base;
        for (const auto& part : pretokenize_v41(text)) {
            if (part.empty()) continue;
            meta.last_chunk_start_offset = cursor;
            size_t before = out.size();
            bpe_chunk(part, out);
            size_t token_pos = cursor;
            size_t chunk_end = cursor + part.size();
            for (size_t i = before; i < out.size(); ++i) {
                int32_t id = out[i];
                meta.offsets.push_back(token_pos);
                if (id < 0 || uint32_t(id) >= id_to_str.size()) { meta.valid = false; continue; }
                size_t len = id_to_str[uint32_t(id)].size();
                if (token_pos > chunk_end || len > chunk_end - token_pos) meta.valid = false;
                else token_pos += len;
            }
            if (token_pos != chunk_end) meta.valid = false;
            cursor = chunk_end;
        }
    }

    std::vector<int32_t> encode_with_meta(std::string_view text, EncodeMeta& meta) const {
        meta = EncodeMeta{};
        std::vector<int32_t> out;
        out.reserve(text.size() / 3 + 16);
        size_t pos = 0, plain_start = 0;
        bool ends_special = false;
        while (pos < text.size()) {
            size_t node = 0, best_len = 0;
            int32_t best_id = -1;
            if (!special_trie.empty()) {
                for (size_t end = pos; end < text.size(); ++end) {
                    auto found = special_trie[node].next.find((unsigned char)text[end]);
                    if (found == special_trie[node].next.end()) break;
                    node = found->second;
                    if (special_trie[node].id >= 0) {
                        best_len = end - pos + 1;
                        best_id = special_trie[node].id;
                    }
                }
            }
            if (best_id < 0) { ++pos; continue; }
            if (pos > plain_start)
                encode_plain_meta(text.substr(plain_start, pos - plain_start), plain_start, out, meta);
            meta.offsets.push_back(pos);
            out.push_back(best_id);
            pos += best_len;
            plain_start = pos;
            ends_special = (pos == text.size());
        }
        if (plain_start < text.size()) {
            encode_plain_meta(text.substr(plain_start), plain_start, out, meta);
            ends_special = false;
        }
        meta.ends_with_special = ends_special;
        if (meta.offsets.size() != out.size()) meta.valid = false;
        if (meta.valid && !is_valid_utf8(text)) meta.valid = false;
        if (meta.valid && !decoded_matches(out, text)) meta.valid = false;
        meta.chunk_boundary_known = meta.valid;
        return out;
    }

    // Earliest byte position in the tail of text that begins a proper prefix
    // of a configured special token. A new special match could start there
    // once more bytes are appended.
    size_t earliest_special_prefix_suffix(std::string_view text) const {
        if (special_trie.empty() || text.empty()) return text.size();
        size_t max_len = max_special_len;
        if (max_len == 0)
            for (const auto& sp : specials)
                if (sp.first.size() > max_len) max_len = sp.first.size();
        if (max_len <= 1) return text.size();
        size_t start = text.size() >= max_len ? text.size() - (max_len - 1) : 0;
        for (size_t q = start; q < text.size(); ++q) {
            size_t node = 0;
            bool matched = true;
            for (size_t i = q; i < text.size(); ++i) {
                auto found = special_trie[node].next.find((unsigned char)text[i]);
                if (found == special_trie[node].next.end()) { matched = false; break; }
                node = found->second;
            }
            if (matched && !special_trie[node].next.empty()) return q;
        }
        return text.size();
    }

    void cache_insert_locked(IncrementalState& state, IncrementalEntry&& entry) const {
        for (auto& existing : state.entries) {
            if (existing.text == entry.text) { existing = std::move(entry); return; }
        }
        if (state.entries.size() >= incremental_capacity) {
            size_t oldest = 0;
            for (size_t i = 1; i < state.entries.size(); ++i)
                if (state.entries[i].stamp < state.entries[oldest].stamp) oldest = i;
            state.entries.erase(state.entries.begin() + static_cast<std::ptrdiff_t>(oldest));
        }
        state.entries.push_back(std::move(entry));
    }

    // Cache lookup and safe tail splice. On any unsafe boundary or overlap
    // mismatch the full prompt is tokenized instead.
    std::vector<int32_t> encode_incremental(std::string_view text) const {
        if (!incremental_state) return encode(text);
        IncrementalState& state = *incremental_state;
        std::lock_guard<std::mutex> lock(state.mu);
        size_t best = state.entries.size();
        for (size_t i = 0; i < state.entries.size(); ++i) {
            const auto& e = state.entries[i];
            if (!e.valid || e.text.empty() || e.text.size() > text.size()) continue;
            if (std::memcmp(text.data(), e.text.data(), e.text.size()) != 0) continue;
            if (best == state.entries.size() || e.text.size() > state.entries[best].text.size()) best = i;
        }
        if (best < state.entries.size() && state.entries[best].text.size() == text.size()) {
            state.entries[best].stamp = ++state.clock;
            ++state.exact_hits;
            return state.entries[best].ids;
        }
        bool fallback = false;
        if (best < state.entries.size()) {
            const IncrementalEntry& e = state.entries[best];
            const size_t n = e.ids.size();
            bool safe = e.valid && e.offsets.size() == n && n > 0 &&
                        (e.ends_with_special || e.chunk_boundary_known) &&
                        is_valid_utf8(text);
            size_t s = 0, o = 0;
            if (safe) {
                s = n > incremental_overlap_tokens ? n - incremental_overlap_tokens : 0;
                while (s > 0 && !is_utf8_boundary(e.text, e.offsets[s])) --s;
                o = e.offsets[s];
                if (o > e.text.size()) safe = false;
                else if (o > earliest_special_prefix_suffix(e.text)) safe = false;
                else if (!e.ends_with_special &&
                         (!e.chunk_boundary_known || o > e.last_chunk_start_offset)) safe = false;
            }
            if (safe) {
                EncodeMeta meta;
                std::vector<int32_t> suffix_ids = encode_with_meta(text.substr(o), meta);
                size_t overlap = n - s;
                if (meta.valid && suffix_ids.size() >= overlap &&
                    std::equal(e.ids.begin() + static_cast<std::ptrdiff_t>(s), e.ids.end(), suffix_ids.begin())) {
                    std::vector<int32_t> result;
                    result.reserve(s + suffix_ids.size());
                    result.insert(result.end(), e.ids.begin(), e.ids.begin() + static_cast<std::ptrdiff_t>(s));
                    result.insert(result.end(), suffix_ids.begin(), suffix_ids.end());
                    IncrementalEntry ne;
                    ne.text.assign(text.data(), text.size());
                    ne.ids = result;
                    ne.offsets.reserve(result.size());
                    for (size_t i = 0; i < s; ++i) ne.offsets.push_back(e.offsets[i]);
                    for (size_t i = 0; i < suffix_ids.size(); ++i)
                        ne.offsets.push_back(o + meta.offsets[i]);
                    ne.ends_with_special = meta.ends_with_special;
                    ne.chunk_boundary_known = false;
                    ne.last_chunk_start_offset = 0;
                    ne.stamp = ++state.clock;
                    ne.valid = meta.valid && ne.offsets.size() == result.size();
                    if (ne.valid) cache_insert_locked(state, std::move(ne));
                    ++state.splices;
                    return result;
                }
                fallback = true;
            } else {
                fallback = true;
            }
        }
        if (fallback) ++state.fallbacks;
        EncodeMeta meta;
        std::vector<int32_t> ids = encode_with_meta(text, meta);
        ++state.full_encodes;
        if (meta.valid && !text.empty()) {
            IncrementalEntry ne;
            ne.text.assign(text.data(), text.size());
            ne.ids = ids;
            ne.offsets = meta.offsets;
            ne.ends_with_special = meta.ends_with_special;
            ne.chunk_boundary_known = meta.chunk_boundary_known;
            ne.last_chunk_start_offset = meta.last_chunk_start_offset;
            ne.stamp = ++state.clock;
            ne.valid = true;
            cache_insert_locked(state, std::move(ne));
        }
        return ids;
    }

    std::string decode_token(int32_t id) const {
        if (id >= 0 && uint32_t(id) < vocab_size) return id_to_str[id];
        return "";
    }

    std::string decode(const std::vector<int32_t>& ids) const {
        std::string s;
        for (int32_t id : ids) s += decode_token(id);
        return s;
    }

    static std::string render_v41_tools_block(const std::vector<std::string>& tool_schemas_json) {
        std::string schemas;
        for (size_t i = 0; i < tool_schemas_json.size(); ++i) {
            if (i > 0) schemas += "\n";
            schemas += tool_schemas_json[i];
        }
        return "## Tools\n\n"
               "You have access to a set of tools to help answer the user's question. You can invoke tools by writing a \"<｜DSML｜ calls>\" block like the following:\n\n"
               "<｜DSML｜ calls>\n"
               "<｜DSML｜ invoke name=\"$TOOL_NAME\">\n"
               "<｜DSML｜ parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</｜DSML｜ parameter>\n"
               "...\n"
               "</｜DSML｜ invoke>\n"
               "<｜DSML｜ invoke name=\"$TOOL_NAME2\">\n"
               "...\n"
               "</｜DSML｜ invoke>\n"
               "</｜DSML｜ calls>\n\n"
               "String parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\n"
               "If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.\n\n"
               "Otherwise, output directly after </think> with tool calls or final response.\n\n"
               "### Available Tool Schemas\n\n" + schemas + "\n\n"
               "You MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n";
    }

    struct ChatMsg { std::string role; std::string content; };
    std::vector<int32_t> encode_chat(const std::vector<ChatMsg>& msgs, bool thinking = true) const {
        std::vector<ChatMessage> full;
        full.reserve(msgs.size());
        for (const auto& m : msgs) full.push_back(ChatMessage{m.role, m.content, "", "", {}});
        return encode_chat_v41(full, {}, thinking, 75, nullptr);
    }

    std::string render_chat_v41(
        const std::vector<ChatMessage>& raw_msgs,
        const std::vector<std::string>& tool_schemas_json,
        bool thinking,
        int reasoning_effort,
        std::string (*encode_tc_params_fn)(const std::string&)
    ) const {
        struct MergedMsg {
            std::string role;
            std::vector<std::string> parts;
            std::string content;
            std::string reasoning_content;
            std::vector<ToolCallItem> tool_calls;
            bool is_tool_only_user = false;
        };
        std::vector<MergedMsg> msgs;
        bool has_leading_sys = (!raw_msgs.empty() && raw_msgs[0].role == "system");
        if (!has_leading_sys && !tool_schemas_json.empty()) {
            MergedMsg sm; sm.role = "system"; sm.content = "";
            msgs.push_back(std::move(sm));
        }
        std::vector<ChatMessage> ordered_msgs = raw_msgs;
        for (size_t start = 0; start < ordered_msgs.size(); ++start) {
            if (ordered_msgs[start].role != "tool") continue;
            size_t end = start;
            while (end < ordered_msgs.size() && ordered_msgs[end].role == "tool") ++end;
            if (start > 0 && ordered_msgs[start-1].role == "assistant") {
                const auto& calls = ordered_msgs[start-1].tool_calls;
                auto rank = [&](const ChatMessage& result) {
                    for (size_t i = 0; i < calls.size(); ++i)
                        if (!result.tool_call_id.empty() && calls[i].id == result.tool_call_id) return i;
                    return calls.size();
                };
                std::stable_sort(ordered_msgs.begin() + start, ordered_msgs.begin() + end,
                    [&](const ChatMessage& a, const ChatMessage& b) { return rank(a) < rank(b); });
            }
            start = end - 1;
        }
        for (const auto& m : ordered_msgs) {
            if (m.role == "tool") {
                std::string blk = "<tool_result>" + m.content + "</tool_result>";
                if (!msgs.empty() && msgs.back().role == "user") {
                    msgs.back().parts.push_back(std::move(blk));
                } else {
                    MergedMsg um; um.role = "user"; um.parts.push_back(std::move(blk)); um.is_tool_only_user = true;
                    msgs.push_back(std::move(um));
                }
            } else if (m.role == "user") {
                if (!msgs.empty() && msgs.back().role == "user") {
                    msgs.back().parts.push_back(m.content);
                    msgs.back().is_tool_only_user = false;
                } else {
                    MergedMsg um; um.role = "user"; um.parts.push_back(m.content); um.is_tool_only_user = false;
                    msgs.push_back(std::move(um));
                }
            } else {
                MergedMsg mm;
                mm.role = m.role;
                mm.content = m.content;
                mm.reasoning_content = m.reasoning_content;
                mm.tool_calls = m.tool_calls;
                msgs.push_back(std::move(mm));
            }
        }

        int last_user_idx = -1;
        for (int i = (int)msgs.size() - 1; i >= 0; --i) {
            if ((msgs[i].role == "user" && !msgs[i].is_tool_only_user) || (msgs[i].role == "system" && i > 0)) {
                last_user_idx = i;
                break;
            }
        }

        std::string prompt;
        prompt.reserve(4096);
        prompt += "<｜begin▁of▁sentence｜>";

        if (reasoning_effort < 1) reasoning_effort = 75;
        if (reasoning_effort > 100) reasoning_effort = 100;
        std::string re_prefix = thinking
            ? ("Reasoning Effort: " + std::to_string(reasoning_effort) +
               " (range 1-100, the higher the value, the more thorough the reasoning)\n\n")
            : "";

        for (int i = 0; i < (int)msgs.size(); ++i) {
            const auto& m = msgs[i];
            if (i == 0 && (!re_prefix.empty() || m.role == "system")) {
                prompt += "<｜System｜>";
                prompt += re_prefix;
            }
            if (m.role == "system") {
                if (i > 0) prompt += "<｜System｜>";
                prompt += m.content;
                if (i == 0 && !tool_schemas_json.empty()) {
                    if (!m.content.empty()) prompt += "\n\n";
                    prompt += render_v41_tools_block(tool_schemas_json);
                }
            } else if (m.role == "user") {
                prompt += "<｜User｜>";
                for (size_t p = 0; p < m.parts.size(); ++p) {
                    if (p > 0) prompt += "\n\n";
                    prompt += m.parts[p];
                }
            } else if (m.role == "assistant") {
                if (thinking && i > last_user_idx) {
                    prompt += m.reasoning_content;
                    prompt += "</think>";
                }
                prompt += m.content;
                if (!m.tool_calls.empty()) {
                    prompt += "\n\n<｜DSML｜ calls>\n";
                    for (size_t t = 0; t < m.tool_calls.size(); ++t) {
                        if (t > 0) prompt += "\n";
                        prompt += "<｜DSML｜ invoke name=\"" + m.tool_calls[t].name + "\">\n";
                        if (encode_tc_params_fn) {
                            prompt += encode_tc_params_fn(m.tool_calls[t].arguments_json);
                        }
                        prompt += "\n</｜DSML｜ invoke>";
                    }
                    prompt += "\n</｜DSML｜ calls>";
                }
                prompt += "<｜end▁of▁sentence｜>";
            }

            bool next_is_assistant = (i + 1 < (int)msgs.size() && msgs[i + 1].role == "assistant");
            bool is_last = (i + 1 == (int)msgs.size());
            if ((m.role == "user" || (m.role == "system" && i > 0)) && (next_is_assistant || is_last)) {
                prompt += "<｜Assistant｜>";
                if (thinking && i >= last_user_idx) prompt += "<think>";
                else prompt += "</think>";
            }
        }
        return prompt;
    }

    std::vector<int32_t> encode_chat_v41(
        const std::vector<ChatMessage>& raw_msgs,
        const std::vector<std::string>& tool_schemas_json,
        bool thinking,
        int reasoning_effort,
        std::string (*encode_tc_params_fn)(const std::string&)
    ) const {
        std::string prompt = render_chat_v41(raw_msgs, tool_schemas_json, thinking,
                                             reasoning_effort, encode_tc_params_fn);
        if (incremental_enabled) return encode_incremental(prompt);
        return encode(prompt);
    }
};

} // namespace ds41
