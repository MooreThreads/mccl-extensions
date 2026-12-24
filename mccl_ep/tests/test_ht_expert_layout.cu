// Copyright (c) 2026-2026, Moore Threads Technology Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "../device/hybridep_adapter.cuh"
#include <musa_runtime.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

static void check(musaError_t rc) {
    if (rc != musaSuccess) throw std::runtime_error(musaGetErrorString(rc));
}
struct Memory {
    std::vector<void*> owned;
    ~Memory() { for (auto p : owned) musaFree(p); }
    template<class T> T* alloc(size_t n) {
        void* p = nullptr; check(musaMalloc(&p, std::max(n, size_t(1)) * sizeof(T)));
        owned.push_back(p); return static_cast<T*>(p);
    }
    template<class T> T* upload(const std::vector<T>& v) {
        T* p = alloc<T>(v.size());
        if (!v.empty()) check(musaMemcpy(p, v.data(), v.size()*sizeof(T), musaMemcpyHostToDevice));
        return p;
    }
};
template<class T> static std::vector<T> download(const T* p, size_t n) {
    std::vector<T> v(n);
    if (n) check(musaMemcpy(v.data(), p, n*sizeof(T), musaMemcpyDeviceToHost));
    return v;
}
static uint16_t bf16(float value) {
    uint32_t bits; std::memcpy(&bits, &value, sizeof(bits));
    return static_cast<uint16_t>(bits >> 16); // Inputs and sums are exactly representable.
}
static float value(int row, int hidden) { return float((row % 13) + (hidden % 5) + 1) * 0.25f; }
static void run(int hidden, int alignment, bool misaligned, bool masked, bool weights, int experts=32) {
    constexpr int ranks=8, tokens=17, topk=4;
    const int localExperts=experts/ranks;
    constexpr int rows=ranks*tokens;
    Memory mem;
    std::vector<int64_t> routes(rows*topk, -1);
    std::vector<uint8_t> bitmap(rows*(experts/8), 0);
    for (int row=0; row<rows; ++row) {
        const int offsets[topk]={0, 5, 14, 27};
        for (int k=0; k<topk; ++k) {
            if (masked || (k==3 && row%3==0)) continue;
            int expert=(row+offsets[k])%experts;
            routes[row*topk+k]=expert;
            bitmap[row*(experts/8)+expert/8] |= uint8_t(1u << (expert%8));
        }
    }
    std::vector<uint16_t> flat(rows*hidden + (misaligned ? 1 : 0), 0x7e55);
    for (int row=0; row<rows; ++row)
        for (int h=0; h<hidden; ++h) flat[(misaligned?1:0)+row*hidden+h]=bf16(value(row,h));
    auto* flatDevice=mem.upload(flat)+(misaligned?1:0);
    std::vector<float> probabilities(rows*experts);
    for (int row=0; row<rows; ++row)
        for (int e=0; e<experts; ++e) probabilities[row*experts+e]=float((row+e)%7)*0.25f;
    auto* probs=mem.upload(probabilities);
    auto* routeDevice=mem.upload(routes);
    auto* bits=mem.upload(bitmap);
    std::array<uint16_t*,ranks> inputs{};
    std::array<float*,ranks> inputWeights{};
    for (int rank=0; rank<ranks; ++rank) {
        std::vector<uint8_t> localMap(rows*localExperts,0);
        std::vector<int64_t> offsets(localExperts);
        std::vector<int32_t> counts(localExperts,0);
        int total=0;
        for (int e=0;e<localExperts;++e) {
            int expert=rank*localExperts+e; offsets[e]=total;
            for (int row=0;row<rows;++row) {
                bool active=(bitmap[row*(experts/8)+expert/8] >> (expert%8)) & 1;
                localMap[row*localExperts+e]=active; counts[e]+=active;
            }
            total+=(counts[e]+alignment-1)/alignment*alignment;
        }
        auto* map=mem.upload(localMap); auto* off=mem.upload(offsets);
        auto* counters=mem.alloc<int32_t>(localExperts);
        inputs[rank]=mem.alloc<uint16_t>(size_t(total)*hidden);
        auto* weightsDevice=mem.alloc<float>(total);
        if (weights) inputWeights[rank]=weightsDevice;
        mccl_ep::hybridep::pack_expert_major_dispatch_output(
            flatDevice,inputs[rank],weights?probs:nullptr,weights?weightsDevice:nullptr,
            reinterpret_cast<const bool*>(map),off,counters,rows,total,hidden*2,
            localExperts,experts,rank,nullptr);
        check(musaStreamSynchronize(nullptr));
        if (download(counters,localExperts)!=counts) throw std::runtime_error("expert counters");
        std::vector<uint16_t> expected(size_t(total)*hidden,0);
        std::vector<float> expectedWeights(total,0);
        for (int e=0;e<localExperts;++e) {
            int slot=int(offsets[e]);
            for (int row=0;row<rows;++row) if (localMap[row*localExperts+e]) {
                for (int h=0;h<hidden;++h) expected[size_t(slot)*hidden+h]=bf16(value(row,h));
                expectedWeights[slot]=probabilities[row*experts+rank*localExperts+e]; ++slot;
            }
        }
        if (download(inputs[rank],expected.size())!=expected) throw std::runtime_error("pack payload/order/padding");
        if (weights && download(weightsDevice,total)!=expectedWeights) throw std::runtime_error("pack weights/padding");
    }
    for (int rank=0;rank<ranks;++rank) {
        auto* output=mem.alloc<uint16_t>(tokens*hidden);
        auto* outputWeights=mem.alloc<float>(tokens*topk);
        mccl_ep::hybridep::combine_expert_major_single_node(
            inputs.data(),inputWeights.data(),routeDevice+rank*tokens*topk,bits,
            output,outputWeights,tokens,topk,hidden,ranks,rank,localExperts,experts/8,alignment,nullptr);
        check(musaStreamSynchronize(nullptr));
        std::vector<uint16_t> expected(tokens*hidden);
        std::vector<float> expectedWeights(tokens*topk,0);
        for (int t=0;t<tokens;++t) {
            const int row=rank*tokens+t; int active=0;
            for (int k=0;k<topk;++k) {
                auto e=routes[row*topk+k];
                if (e>=0) {++active;if(weights)expectedWeights[t*topk+k]=probabilities[row*experts+e];}
            }
            for (int h=0;h<hidden;++h) expected[t*hidden+h]=bf16(active*value(row,h));
        }
        if (download(output,expected.size())!=expected) throw std::runtime_error("combine payload");
        if (download(outputWeights,expectedWeights.size())!=expectedWeights) throw std::runtime_error("combine weights/masked route");
    }
    std::printf("PASS hidden=%d alignment=%d misaligned=%d all_masked=%d weights=%d experts=%d\n",hidden,alignment,misaligned,masked,weights,experts);
}
int main() {
    try {
        check(musaSetDevice(0));
        for (int alignment : {1,4}) {
            run(128,alignment,false,false,true);
            run(130,alignment,false,false,false);
            run(128,alignment,true,false,true);
            run(128,alignment,false,true,true);
        }
        run(128,4,false,false,true,40);   // Non-warp-sized local expert set.
        run(128,4,false,false,true,1024); // Bounded-shared-memory fallback.
    } catch (const std::exception& e) {std::fprintf(stderr,"FAIL: %s\n",e.what());return 1;}
}
