// MEM1 streaming residuals. The caller owns the image and the Q9 logit buffer.
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace nf {
class Memory {
    static constexpr int RING = 352, GROUPS = 32, STATES = 16;
    const std::vector<uint8_t> &rom_;
    std::array<uint16_t,RING> history_{};
    std::array<uint8_t,1024> evidence_{};
    std::array<uint8_t,512> counts_{};
    int vocab_, context_, count_=0, next_=0, previous_=0;
    bool keyed_;

    int u16(int i) const { return rom_[i] | (int(rom_[i+1]) << 8); }
    int i8(int i) const { return (rom_[i]^128)-128; }
    int action(int id) const { return rom_[16+2*vocab_+id]; }
    int at(int age) const {
        if (age > count_) return 0;
        int p = next_-age;
        return history_[p<0 ? p+RING : p];
    }
    static int popcount4(int x) {
        const int pairs = (x & 5) + ((x >> 1) & 5);
        return (pairs & 3) + (pairs >> 2);
    }
    int evidence(int id) const { return (evidence_[id/2] >> (4*(id&1))) & 15; }
    int counter(int id) const { return (counts_[id/4] >> (2*(id&3))) & 3; }

    void transition(int id, int level, int increment) {
        int e = std::max(evidence(id),level);
        int c = std::min(3,counter(id)+increment);
        int es = 4*(id&1), cs = 2*(id&3);
        auto &a = evidence_[id/2];
        auto &b = counts_[id/4];
        a = uint8_t((a & ~(15 << es)) | (e << es));
        b = uint8_t((b & ~(3 << cs)) | (c << cs));
    }

public:
    explicit Memory(const std::vector<uint8_t> &rom) : rom_(rom) {
        if (rom.size()<16 || rom[0]!='M' || rom[1]!='E' || rom[2]!='M' || rom[3]!='1')
            throw std::invalid_argument("Expected MEM1 image");
        keyed_ = u16(4)==1;
        vocab_ = u16(6);
        context_ = u16(10);
        if (u16(4)>1 || !vocab_ || vocab_>2048 || vocab_%GROUPS ||
            u16(8)!=RING || !context_ || context_>=RING-2 ||
            u16(12)!=GROUPS || u16(14)!=9 ||
            rom.size()!=std::size_t(16+3*vocab_+2*GROUPS*STATES))
            throw std::invalid_argument("Invalid MEM1 format or size");
        reset();
    }
    Memory(std::vector<uint8_t>&&) = delete;
    int vocab() const { return vocab_; }
    int context() const { return context_; }
    void reset() {
        count_=next_=0;
        previous_=action(0);
    }

    void apply(int token, int16_t *logits) {
        if (!logits || token<0 || token>=vocab_)
            throw std::invalid_argument("Invalid MEM1 input");
        if (!token) reset();
        else {
            // The event stores one learned increment or four learned key bits.
            int payload = keyed_ ? (previous_ & 15)
                                 : ((previous_ >> (2*(token/(vocab_/4)))) & 3);
            history_[next_] = uint16_t(token | (payload << 11));
            if (++next_ == RING) next_ = 0;
            count_ = std::min(count_+1,RING);
            previous_ = action(token);
        }
        const int query = previous_ >> 4;
        evidence_.fill(0);
        counts_.fill(0);
        const int second = at(2) & 2047;
        for (int age=1;age<=std::min(count_,RING-2);++age) {
            const int item = at(age);
            const int payload = item >> 11;
            const int increment = keyed_ ? popcount4(payload & query) : payload;
            const bool same = (at(age+1) & 2047) == token;
            const bool both = same && second && (at(age+2) & 2047) == second;
            const int recency = 1+(age<=context_)+(age<=48)+(age<=12)+(age<=2);
            transition(item & 2047,recency+5*(same+both),increment);
        }
        for (int group=0; group<GROUPS; ++group) {
            int lut = 16+3*vocab_+group*STATES*2;
            std::array<int8_t,STATES*2> row{};
            for (int j=0;j<STATES*2;++j) row[j]=int8_t(i8(lut+j));
            for (int i=group*(vocab_/GROUPS); i<(group+1)*(vocab_/GROUPS); ++i) {
                const int state = evidence(i);
                const int centered = counter(i) - int(state!=0);
                const int delta = 8*i8(16+2*i) + (state ? 16*i8(17+2*i) : 0)
                                + 16*row[2*state] + 8*centered*row[2*state+1];
                logits[i] = int16_t(std::clamp(int(logits[i])+delta,-32768,32767));
            }
        }
    }
};
} // namespace nf
