#include "engram_blocks.hpp"
#include <cassert>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <random>
#include <thread>
#ifdef NDEBUG
#error "The block verifier requires assertions."
#endif

int main(int argc,char** argv) {
    if (argc!=3) return 2;
    ds41::EngramBlocks file;
    if (!file.open(argv[1])) return 3;
    std::ifstream src(argv[2],std::ios::binary);
    assert(src.good());
    std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(src)), {});
    assert(bytes.size()==file.size() && bytes.size()>65536);
    std::vector<uint8_t> observed(bytes.size());
    if (!file.read(0,observed.data(),observed.size())) return 4;
    assert(bytes==observed);
    assert(!file.read(file.size(),observed.data(),1));
    assert(!file.read(UINT64_MAX,observed.data(),1));
    assert(!file.read(1,observed.data(),UINT64_MAX));
    assert(!file.read(0,nullptr,1));
    std::vector<std::thread> workers;
    for (int lane=0;lane<8;++lane) workers.emplace_back([&,lane] {
        std::mt19937_64 rng(1214+lane);
        for (size_t i=0;i<512;++i) {
            uint8_t row[256];
            size_t n=(i%2) ? 8 : 256;
            size_t p=(i<4 ? 16384-i : rng()%(bytes.size()-n+1));
            assert(file.read(p,row,n) && !std::memcmp(row,&bytes[p],n));
        }
    });
    for (auto& thread:workers) thread.join();
    std::printf("VERIFIED %zu bytes and 4096 random and cross-block reads\n",bytes.size());
}
