#include "tokenizer.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using ds41::BPETokenizer;
using ds41::ChatMessage;
using ds41::ToolCallItem;
using IncrementalStats = BPETokenizer::IncrementalStats;

static std::string test_encode_args(const std::string& args) { return args; }

static ChatMessage make_msg(const char* role, const std::string& content) {
    ChatMessage m;
    m.role = role;
    m.content = content;
    return m;
}

static ChatMessage make_assistant(const std::string& reasoning, const std::string& content,
                                  std::vector<ToolCallItem> calls = {}) {
    ChatMessage m;
    m.role = "assistant";
    m.content = content;
    m.reasoning_content = reasoning;
    m.tool_calls = std::move(calls);
    return m;
}

static ChatMessage make_tool(const std::string& call_id, const std::string& content) {
    ChatMessage m;
    m.role = "tool";
    m.content = content;
    m.tool_call_id = call_id;
    return m;
}

static ToolCallItem make_call(const char* id, const char* name, const std::string& args) {
    ToolCallItem c;
    c.id = id;
    c.name = name;
    c.arguments_json = args;
    return c;
}

[[noreturn]] static void fail_tokens(const char* name, const std::vector<int32_t>& got,
                                     const std::vector<int32_t>& want) {
    std::fprintf(stderr, "FAIL %s: size %zu vs %zu\n", name, got.size(), want.size());
    size_t n = got.size() < want.size() ? got.size() : want.size();
    for (size_t i = 0; i < n; ++i) {
        if (got[i] != want[i]) {
            std::fprintf(stderr, "      first diff at %zu: got %d want %d\n", i, got[i], want[i]);
            std::exit(1);
        }
    }
    std::exit(1);
}

static void check_tokens(const char* name, const std::vector<int32_t>& got,
                         const std::vector<int32_t>& want) {
    if (got != want) fail_tokens(name, got, want);
}

static std::vector<int32_t> full_chat(const BPETokenizer& tok,
                                      const std::vector<ChatMessage>& msgs,
                                      const std::vector<std::string>& schemas,
                                      bool thinking, int effort) {
    return tok.encode_chat_v41(msgs, schemas, thinking, effort, test_encode_args);
}

static std::vector<int32_t> inc_chat(const BPETokenizer& tok,
                                     const std::vector<ChatMessage>& msgs,
                                     const std::vector<std::string>& schemas,
                                     bool thinking, int effort) {
    return tok.encode_chat_v41(msgs, schemas, thinking, effort, test_encode_args);
}

static void check_chat(const char* name, const BPETokenizer& inc, const BPETokenizer& full,
                       const std::vector<ChatMessage>& msgs,
                       const std::vector<std::string>& schemas =
                           {"{\"type\":\"function\",\"function\":{\"name\":\"lookup\",\"parameters\":{\"type\":\"object\"}}}"},
                       bool thinking = true, int effort = 75) {
    auto got = inc_chat(inc, msgs, schemas, thinking, effort);
    auto want = full_chat(full, msgs, schemas, thinking, effort);
    check_tokens(name, got, want);
}

static bool starts_with(const std::string& text, const std::string& prefix) {
    return prefix.size() <= text.size() &&
           std::memcmp(text.data(), prefix.data(), prefix.size()) == 0;
}

static void expect_prefix(const char* name, const std::string& prev, const std::string& next, bool want) {
    bool got = starts_with(next, prev);
    if (got != want) {
        std::fprintf(stderr, "FAIL %s: prefix=%d want=%d (prev=%zu next=%zu)\n",
                     name, int(got), int(want), prev.size(), next.size());
        std::exit(1);
    }
}

int main(int argc, char** argv) {
    @autoreleasepool {
        const char* path = argc > 1 ? argv[1] : std::getenv("DS41_TEST_TOKENIZER");
        if (!path) path = "tokenizer.bin";
        BPETokenizer inc;
        if (!inc.init(path)) {
            std::fprintf(stderr, "SKIP incremental tokenize test: cannot open %s\n", path);
            return 0;
        }
        BPETokenizer full;
        if (!full.init(path)) {
            std::fprintf(stderr, "FAIL cannot init second tokenizer from %s\n", path);
            return 1;
        }
        IncrementalStats zero = full.incremental_stats();
        if (full.incremental_enabled || zero.full_encodes || zero.exact_hits ||
            zero.splices || zero.fallbacks) {
            std::fprintf(stderr, "FAIL flag-off tokenizer has incremental state\n");
            return 1;
        }
        inc.set_incremental_tokenize(true);

        const std::vector<std::string> schemas = {
            "{\"type\":\"function\",\"function\":{\"name\":\"lookup\",\"parameters\":{\"type\":\"object\",\"properties\":{\"query\":{\"type\":\"string\"}}}}}"
        };

        // Agent loop: each request appends an assistant turn and tool result.
        std::vector<ChatMessage> base = {
            make_msg("system", "You are a careful infrastructure agent."),
            make_msg("user", "Check the service logs for port 8005 and summarize failures.")
        };
        check_chat("agent-base", inc, full, base, schemas, true, 75);
        IncrementalStats s = inc.incremental_stats();
        if (s.full_encodes != 1 || s.splices != 0 || s.fallbacks != 0) {
            std::fprintf(stderr, "FAIL agent-base stats full=%llu splices=%llu fallbacks=%llu\n",
                         (unsigned long long)s.full_encodes, (unsigned long long)s.splices,
                         (unsigned long long)s.fallbacks);
            return 1;
        }
        std::string p1 = full.render_chat_v41(base, schemas, true, 75, test_encode_args);

        std::vector<ChatMessage> turn2 = base;
        turn2.push_back(make_assistant("I should inspect the recent log tail first.",
                                       "", {make_call("call_1", "lookup", "{\"query\":\"port 8005\"}")}));
        turn2.push_back(make_tool("call_1", "log tail: 12 retries, last error timeout"));
        std::string p2 = full.render_chat_v41(turn2, schemas, true, 75, test_encode_args);
        expect_prefix("agent-turn2-prefix", p1, p2, true);
        check_chat("agent-turn2", inc, full, turn2, schemas, true, 75);
        s = inc.incremental_stats();
        if (s.splices != 1 || s.fallbacks != 0) {
            std::fprintf(stderr, "FAIL agent-turn2 stats splices=%llu fallbacks=%llu\n",
                         (unsigned long long)s.splices, (unsigned long long)s.fallbacks);
            return 1;
        }

        // Unicode and numbers appended across tool results and a second tool round.
        std::vector<ChatMessage> turn3 = turn2;
        turn3.push_back(make_assistant("The Georgian log wording and counts need a second lookup.",
                                       "Checking counts.", {make_call("call_2", "lookup", "{\"query\":\"ქართული 1234\"}")}));
        turn3.push_back(make_tool("call_2", "შედეგი: 12345 errors; emoji 🙂; numbers 9876543210 end"));
        std::string p3 = full.render_chat_v41(turn3, schemas, true, 75, test_encode_args);
        expect_prefix("agent-turn3-prefix", p2, p3, true);
        check_chat("agent-turn3", inc, full, turn3, schemas, true, 75);
        s = inc.incremental_stats();
        if (s.splices != 2 || s.fallbacks != 0) {
            std::fprintf(stderr, "FAIL agent-turn3 stats splices=%llu fallbacks=%llu\n",
                         (unsigned long long)s.splices, (unsigned long long)s.fallbacks);
            return 1;
        }

        // A second tool result grouped with the first also extends the base render.
        std::vector<ChatMessage> parallel = base;
        parallel.push_back(make_assistant("Two lookups in parallel.", "",
                                          {make_call("call_a", "lookup", "{\"query\":\"a\"}"),
                                           make_call("call_b", "lookup", "{\"query\":\"b\"}")}));
        parallel.push_back(make_tool("call_a", "result alpha"));
        parallel.push_back(make_tool("call_b", "result beta"));
        std::string pp = full.render_chat_v41(parallel, schemas, true, 75, test_encode_args);
        expect_prefix("parallel-prefix", p1, pp, true);
        check_chat("parallel-tools", inc, full, parallel, schemas, true, 75);

        // Exact replay should use the cached ids directly.
        uint64_t hits_before = inc.incremental_stats().exact_hits;
        check_chat("agent-turn3-replay", inc, full, turn3, schemas, true, 75);
        if (inc.incremental_stats().exact_hits != hits_before + 1) {
            std::fprintf(stderr, "FAIL replay did not hit exact cache\n");
            return 1;
        }

        // A fresh user turn changes the template's last-user reasoning placement,
        // so the previous rendered text is not a byte prefix and must fall back.
        std::vector<ChatMessage> next_user = base;
        next_user.push_back(make_assistant("Done with the first check.", "All clear."));
        next_user.push_back(make_msg("user", "Now check memory pressure."));
        std::string pn = full.render_chat_v41(next_user, schemas, true, 75, test_encode_args);
        expect_prefix("next-user-not-prefix", p1, pn, false);
        check_chat("next-user-turn", inc, full, next_user, schemas, true, 75);

        // Direct boundary tests on arbitrary text.
        BPETokenizer direct;
        if (!direct.init(path)) return 1;
        direct.set_incremental_tokenize(true);
        auto full_text = [&](const std::string& t) { return full.encode(t); };

        auto first = direct.encode_incremental("abc 1234");
        check_tokens("direct-initial", first, full_text("abc 1234"));
        auto extended = direct.encode_incremental("abc 12345");
        check_tokens("direct-number-extension", extended, full_text("abc 12345"));
        s = direct.incremental_stats();
        if (s.fallbacks == 0) {
            std::fprintf(stderr, "FAIL digit boundary did not exercise fallback\n");
            return 1;
        }

        // Special-token prefix split across an appended byte: completing it must
        // still equal full tokenization (mismatch or unsafe boundary fallback).
        const std::string* longest = nullptr;
        for (const auto& sp : full.specials)
            if (!longest || sp.first.size() > longest->size()) longest = &sp.first;
        if (!longest || longest->size() < 10) {
            std::fprintf(stderr, "FAIL tokenizer has no usable specials\n");
            return 1;
        }
        BPETokenizer special_tok;
        if (!special_tok.init(path)) return 1;
        special_tok.set_incremental_tokenize(true);
        std::string before_special = "prefix words and punctuation: ";
        std::string partial = longest->substr(0, longest->size() / 2);
        std::string rest = longest->substr(longest->size() / 2);
        auto s_first = special_tok.encode_incremental(before_special + partial);
        check_tokens("special-prefix-initial", s_first, full_text(before_special + partial));
        uint64_t fb_before = special_tok.incremental_stats().fallbacks;
        auto s_done = special_tok.encode_incremental(before_special + *longest);
        check_tokens("special-prefix-complete", s_done, full_text(before_special + *longest));
        if (special_tok.incremental_stats().fallbacks <= fb_before) {
            std::fprintf(stderr, "FAIL special prefix completion did not exercise fallback\n");
            return 1;
        }

        // Unicode-heavy extension, including token boundaries that may split
        // a multi-byte code point before the UTF-8 boundary adjustment.
        BPETokenizer uni;
        if (!uni.init(path)) return 1;
        uni.set_incremental_tokenize(true);
        std::string utext;
        for (int i = 0; i < 48; ++i) utext += "ქართული🙂测试";
        auto u1 = uni.encode_incremental(utext);
        check_tokens("unicode-initial", u1, full_text(utext));
        std::string utext2 = utext + " appended მონაცემები 123456789 🙂";
        auto u2 = uni.encode_incremental(utext2);
        check_tokens("unicode-extension", u2, full_text(utext2));
        if (uni.incremental_stats().splices == 0) {
            std::fprintf(stderr, "FAIL unicode extension did not splice\n");
            return 1;
        }

        // Invalid UTF-8 is never cached or spliced; full tokenization result is returned.
        BPETokenizer raw;
        if (!raw.init(path)) return 1;
        raw.set_incremental_tokenize(true);
        std::string bad = "valid prefix ";
        bad.push_back(char(0xFF));
        bad += "bad bytes";
        auto bad_ids = raw.encode_incremental(bad);
        check_tokens("invalid-utf8", bad_ids, full_text(bad));
        if (raw.incremental_stats().full_encodes != 1) {
            std::fprintf(stderr, "FAIL invalid UTF-8 did not take full path\n");
            return 1;
        }

        // LRU capacity: nine distinct prompts evict the oldest.
        BPETokenizer lru;
        if (!lru.init(path)) return 1;
        lru.set_incremental_tokenize(true);
        std::vector<std::string> prompt_texts;
        for (int i = 0; i < 9; ++i) {
            std::string t = "entry " + std::to_string(i) + " unique payload " + std::string(20 + i, char('a' + i));
            prompt_texts.push_back(t);
            auto ids = lru.encode_incremental(t);
            check_tokens("lru-insert", ids, full_text(t));
        }
        IncrementalStats ls = lru.incremental_stats();
        uint64_t full_before = ls.full_encodes;
        uint64_t hits0 = ls.exact_hits;
        lru.encode_incremental(prompt_texts[0]);
        ls = lru.incremental_stats();
        if (ls.full_encodes != full_before + 1 || ls.exact_hits != hits0) {
            std::fprintf(stderr, "FAIL LRU did not evict oldest entry\n");
            return 1;
        }
        lru.encode_incremental(prompt_texts.back());
        ls = lru.incremental_stats();
        if (ls.exact_hits != hits0 + 1) {
            std::fprintf(stderr, "FAIL LRU did not retain newest entry\n");
            return 1;
        }

        s = inc.incremental_stats();
        std::printf("incremental tokenize passed: full=%llu exact=%llu splices=%llu fallbacks=%llu\n",
                    (unsigned long long)s.full_encodes, (unsigned long long)s.exact_hits,
                    (unsigned long long)s.splices, (unsigned long long)s.fallbacks);
        return 0;
    }
}
