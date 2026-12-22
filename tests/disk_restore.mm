#include "engine.hpp"
#include <cassert>
#include <cstdio>
#include <fcntl.h>
#include <filesystem>
#include <unistd.h>

namespace fs = std::filesystem;
using Engine = ds41::DS41Engine;
using Entry = Engine::KvDiskEntry;
using Failure = Engine::KvReadFailure;
using Snapshot = ds41::KVSnapshot;

static void flip(const std::string& path, off_t pos) {
    int fd = ::open(path.c_str(), O_RDWR);
    unsigned char c;
    assert(fd >= 0 && ::pread(fd, &c, 1, pos) == 1);
    c ^= 1;
    assert(::pwrite(fd, &c, 1, pos) == 1);
    ::close(fd);
}

int main(int argc, char** argv) {
    if (argc>2) return 2;
    @autoreleasepool {
        char path[] = "/tmp/ds41-test.XXXXXX";
        assert(::mkdtemp(path) != nullptr);
        auto root = fs::path(path);
        Engine e;
        e.mtl.device = MTLCreateSystemDefaultDevice();
        e.mtl.queue = [e.mtl.device newCommandQueue];
        e.kv_disk_queue = [e.mtl.device newCommandQueue];
        assert(e.mtl.device && e.mtl.queue && e.kv_disk_queue);
        e.kv_disk_on = e.has_mtp = true;
        e.cfg.kv_warm_dir = root.string();
        e.kv_fingerprint.assign(64, 'a');
        e.kv_window_tokens = 256;
        e.layers.resize(40);
        e.kv_caches.resize(40);
        e.mtp_kv_caches.resize(3);
        e.engram.vocab_size = 0;
        auto buf = [&](size_t n) {
            auto b = [e.mtl.device newBufferWithLength:n options:MTLResourceStorageModeShared];
            assert(b);
            memset(b.contents, 0x23, n);
            return b;
        };
        for (auto* list : {&e.kv_caches, &e.mtp_kv_caches})
            for (auto& c : *list) c.win_kv = buf(256*1024);
        for (int l : {2,8,14,20}) {
            auto& c = e.kv_caches[l];
            auto& layer = e.layers[l];
            layer.is_kv_source = true;
            layer.compress_ratio = l == 20 ? 1 : 2;
            c.comp_kv = buf(512*1024);
            c.idx_k = buf(512*256);
            if (l != 20) {
                c.comp_kv_st = buf(2048);
                c.comp_sc_st = buf(2048);
            }
        }
        // Only single-link staging files belong to startup cleanup.
        for (auto name : {"other.tmp", "old.kv.tmp", "stage.kv.aB09cD.tmp"}) {
            int fd = ::open((root/name).c_str(), O_CREAT|O_EXCL|O_WRONLY, 0600);
            assert(fd >= 0 && ::close(fd) == 0);
        }
        fs::create_symlink(root/"other.tmp", root/"link.kv.tmp");
        fs::create_hard_link(root/"other.tmp", root/"hard.kv.tmp");
        e.cfg.model_dir = root.string();
        e.kv_disk_init();
        assert(!fs::exists(root/"old.kv.tmp") && !fs::exists(root/"stage.kv.aB09cD.tmp"));
        assert(fs::is_symlink(root/"link.kv.tmp") && fs::hard_link_count(root/"other.tmp")==2);
        assert(fs::remove(root/"hard.kv.tmp") && fs::remove(root/"link.kv.tmp"));
        e.kv_fingerprint.assign(64, 'a');
        auto save = [&](int n, int token, bool mtp = true) {
            e.save_kv_snapshot(std::vector<int32_t>(n, token), n, mtp);
            Snapshot s = std::move(e.kv_snapshots.back());
            e.kv_snapshots.clear();
            return s;
        };
        auto first = save(64, 11), target = save(129, 22), other = save(129, 33);
        first.used = 1;
        assert(e.kv_disk_store(first, true));
        assert(e.kv_disk_store(target, true));
        assert(e.kv_disk_store(other, true));
        assert(e.kv_disk_index.size() == 3);
        Entry selected;
        Failure err;
        auto prompt = std::vector<int32_t>(240, 22);
        auto find = [&](int lo, int hi, bool mtp) {
            return e.kv_disk_find(prompt, lo, hi, mtp, selected);
        };
        assert(!find(130, 240, false) && !find(1,128, false));
        assert(find(1, 240, true) && selected.path == target.disk_path);
        // Force an actual LRU eviction. Re-reading slot 1 now selects "other".
        e.cfg.kv_warm_bytes = e.kv_disk_index[1].bytes + e.kv_disk_index[2].bytes;
        e.kv_disk_enforce();
        assert(e.kv_disk_index.size() == 2 && e.kv_disk_index[1].tokens == other.tokens);
        assert(!fs::exists(first.disk_path));
        Snapshot loaded{};
        assert(e.kv_disk_load(selected, loaded, err) && err.code == Failure::None);
        assert(loaded.tokens == target.tokens && loaded.mtp_win_kv == target.mtp_win_kv);
        assert(loaded.win_kv == target.win_kv && e.kv_disk_last == target.tokens.size());
        for (int i=0; i<4; ++i) {
            assert(loaded.comp_kv_bytes[i] == target.comp_kv_bytes[i]);
            assert(loaded.idx_k_bytes[i] == target.idx_k_bytes[i]);
            auto* a = static_cast<unsigned char*>(loaded.comp_kv[i].contents);
            auto* b = static_cast<unsigned char*>(loaded.idx_k[i].contents);
            for (size_t j=0; j<loaded.comp_kv_bytes[i]; ++j) assert(a[j]==0x23);
            for (size_t j=0; j<loaded.idx_k_bytes[i]; ++j) assert(b[j]==0x23);
        }
        e.cfg.kv_warm_bytes = 128u << 20;
        auto longer = save(198, 22, false);
        assert(e.kv_disk_store(longer, true));
        assert(find(1, 240, true) && selected.tokens == target.tokens);
        assert(find(1, 240, false) && selected.tokens == longer.tokens);
        prompt.resize(326, 22);
        assert(find(1, 326, true) && selected.tokens == target.tokens);
        prompt.push_back(22);
        assert(find(1, 327, true) && selected.tokens == longer.tokens);
        bool seeded = false;
        std::vector<ds41::ImageSpanSig> imgs{{129,10,77}};
        assert(e.restore_best_prefix(prompt, seeded, true, &imgs) == 129 && seeded);
        assert(e.live_tokens == target.tokens && e.kv_disk_last == 129);
        e.kv_snapshots.clear();
        assert(e.restore_best_prefix(prompt, seeded, true) == 198 && !seeded);
        e.kv_snapshots.clear();
        assert(find(1, 327, true));
        // Fingerprint changed after the scan. Keep it, even on a name collision.
        flip(longer.disk_path, 136);
        assert(!e.kv_disk_load(selected, loaded, err) && err.code == Failure::Foreign);
        e.kv_disk_drop(selected, err);
        auto again = save(198, 22, false);
        assert(!e.kv_disk_store(again, true));
        assert(fs::exists(longer.disk_path) && e.kv_disk_pending.empty());
        assert(!e.kv_disk_load(selected, loaded, err) && err.code == Failure::Foreign);
        assert(find(1, 327, true) && selected.tokens == target.tokens);
        // A different, valid file appears at the selected path, with equal size.
        auto valid = root / "saved";
        fs::rename(target.disk_path, valid);
        fs::copy_file(other.disk_path, target.disk_path);
        assert(!e.kv_disk_load(selected, loaded, err) && err.code == Failure::Replaced);
        // A truncated replacement is still foreign to the selected inode.
        fs::resize_file(target.disk_path, selected.bytes-1);
        assert(!e.kv_disk_load(selected, loaded, err) && err.code == Failure::Replaced);
        // The replacement was swapped back before cleanup. Keep the original.
        fs::rename(valid, target.disk_path);
        e.kv_disk_drop(selected, err);
        assert(find(1, 327, true) && e.kv_disk_load(selected, loaded, err));
        const auto prior=loaded.comp_kv[0];
        fs::create_hard_link(target.disk_path, root/"double.kv");
        assert(!e.kv_disk_load(selected, loaded, err) && err.code == Failure::Replaced);
        assert(fs::remove(root/"double.kv"));
        flip(target.disk_path, 248+4);
        assert(!e.kv_disk_load(selected, loaded, err) && err.code == Failure::Invalid);
        assert(loaded.tokens==target.tokens && loaded.comp_kv[0]==prior && !e.kv_disk_last);
        e.kv_disk_drop(selected, err);
        assert(!fs::exists(target.disk_path) && !find(1, 327, true));
        assert(e.kv_disk_index.size()==1 && fs::exists(other.disk_path));
        selected = e.kv_disk_index.front();
        fs::remove(other.disk_path);
        assert(!e.kv_disk_load(selected, loaded, err) && err.code == Failure::Missing);
        e.kv_disk_drop(selected, err);
        assert(e.kv_disk_index.empty() && e.kv_disk_last == 0);

        // Hold the writer while identical snapshots are submitted. Exactly one
        // write may be staged, with no change in the stored representation.
        auto dup = save(134,44), duplicate = dup;
        {
            std::lock_guard<std::mutex> blocked(e.kv_disk_write_mu);
            assert(e.kv_disk_store(dup, false));
            assert(e.kv_disk_store(duplicate, false));
            assert(e.kv_disk_inflight.load()==1 && e.kv_disk_pending.size()==1);
            assert(dup.disk_path==duplicate.disk_path);
        }
        e.kv_disk_wait_idle(5);
        e.kv_disk_drain(5);
        assert(!e.kv_disk_inflight && e.kv_disk_pending.empty() && e.kv_disk_index.size()==1);
        // An existing destination must survive a tier move, too.
        auto cold = argc==2 ? fs::path(argv[1]) / root.filename() : root / "cold";
        assert(fs::create_directory(cold));
        if (argc==2) {
            struct stat a {}, b {};
            assert(::stat(root.c_str(),&a)==0 && ::stat(cold.c_str(),&b)==0 && a.st_dev!=b.st_dev);
        }
        auto collision = cold / fs::path(dup.disk_path).filename();
        fs::copy_file(longer.disk_path, collision);
        e.cfg.kv_cold_dir = cold.string();
        e.cfg.kv_warm_bytes = 1;
        e.kv_disk_enforce();
        assert(fs::exists(dup.disk_path) && fs::file_size(collision)==fs::file_size(longer.disk_path));
        assert(!e.kv_disk_index.front().moving && !e.kv_disk_index.front().cold);
        fs::remove(collision);
        auto modified=fs::last_write_time(dup.disk_path);
        e.kv_disk_enforce();
        assert(e.kv_disk_index.front().cold && !fs::exists(dup.disk_path) && fs::exists(collision));
        assert(fs::last_write_time(collision)==modified);
        e.kv_disk_index.clear();
        e.kv_disk_scan_dir(root.string(), false);
        assert(fs::exists(longer.disk_path) && e.kv_disk_index.empty());
        e.kv_disk_scan_dir(cold.string(), true);
        assert(e.kv_disk_index.size()==1 && e.kv_disk_index.front().tokens==dup.tokens);
        e.cfg.kv_warm_bytes = 128u << 20;
        e.kv_disk_enforce();
        assert(!e.kv_disk_index.front().cold && fs::exists(dup.disk_path));
        assert(fs::last_write_time(dup.disk_path)==modified);
        assert(e.kv_disk_load(e.kv_disk_index.front(), loaded, err) && loaded.tokens==dup.tokens);
        // A replacement at the source must never be migrated under the old key.
        const auto source=fs::path(dup.disk_path);
        fs::rename(source, valid);
        fs::copy_file(valid, source);
        assert(fs::file_size(source)==fs::file_size(valid));
        e.cfg.kv_warm_bytes=1;
        e.kv_disk_enforce();
        assert(e.kv_disk_index.empty() && fs::exists(source) && fs::is_empty(cold));
        // Cap eviction likewise rejects same-inode changes of logical key.
        e.cfg.kv_cold_dir.clear();
        for(off_t at:{off_t(136),off_t(248+4)}) {
            e.kv_disk_scan_dir(root.string(), false);
            assert(e.kv_disk_index.size()==1 && e.kv_disk_index.front().path==source);
            flip(source.string(),at);
            e.kv_disk_enforce();
            assert(e.kv_disk_index.empty() && fs::exists(source));
            flip(source.string(),at);
        }
        e.kv_disk_scan_dir(root.string(),false);
        assert(e.kv_disk_index.size()==1);
        fs::rename(source,root/"untouched");
        fs::create_symlink(valid,source);
        e.kv_disk_enforce();
        assert(e.kv_disk_index.empty() && fs::is_symlink(source) && fs::exists(valid));
        fs::remove(source);
        fs::rename(valid,source);
        e.kv_disk_scan_dir(root.string(),false);
        assert(e.kv_disk_index.size()==1);
        e.kv_disk_enforce();
        assert(e.kv_disk_index.empty() && !fs::exists(source));
        assert(fs::is_empty(cold) && fs::remove(cold));
        fs::remove_all(root);
        puts("Verified disk identity across eviction, MTP and image bounds, file changes, spill coalescing and moves");
    }
}
