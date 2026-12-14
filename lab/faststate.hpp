// FST1 stream. The caller owns the image and the pre-sampling Q9 logit buffer.
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace nf {
class FastState {
    static constexpr int RING=384, GROUPS=32;
    const std::vector<uint8_t>& rom_;
    std::array<uint16_t,RING> history_{};
    std::array<uint8_t,1024> codes_{};
    int variant_, vocab_, context_;
    int count_=0, next_=0;

    int u16(int i) const { return rom_[i] | (int(rom_[i+1])<<8); }
    int i16(int i) const { return (u16(i)^32768)-32768; }
    int i8(int i) const { return (rom_[i]^128)-128; }
    int token_at(int age) const {
        if (age>count_) return 0;
        int p=next_-age;
        return history_[p<0 ? p+RING : p];
    }
    int code(int id) const { return (codes_[id/2] >> (4*(id&1))) & 15; }
    void store(int id, int value) {
        int shift=4*(id&1);
        codes_[id/2]=uint8_t((codes_[id/2] & ~(15<<shift)) | (value<<shift));
    }
public:
    explicit FastState(const std::vector<uint8_t>& rom):rom_(rom) {
        if (rom.size()<16 || rom[0]!='F' || rom[1]!='S' || rom[2]!='T' || rom[3]!='1')
            throw std::invalid_argument("Expected FST1 image");
        variant_=u16(4); vocab_=u16(6); context_=u16(10);
        if (variant_>1 || !vocab_ || vocab_>2048 || vocab_%GROUPS || u16(8)!=RING ||
            !context_ || context_>=RING-2 || u16(12)!=GROUPS || u16(14)!=9 ||
            rom.size()!=size_t(16+2*vocab_+32*GROUPS))
            throw std::invalid_argument("Unsupported FST1 format or size");
    }
    FastState(std::vector<uint8_t>&&) = delete;
    int vocab() const { return vocab_; }
    int context() const { return context_; }
    void reset() { count_=next_=0; }

    void apply(int token, int16_t* logits) {
        if (!logits || token<0 || token>=vocab_) throw std::invalid_argument("Invalid state input");
        if (!token) reset();
        else {
            history_[next_] = uint16_t(token);
            if (++next_==RING) next_=0;
            count_=std::min(count_+1,RING);
        }
        codes_.fill(0);
        // Newest to oldest. Two extra slots supply the oldest candidate's context.
        int second=token_at(2);
        for (int age=1;age<=std::min(count_,RING-2);++age) {
            int id=token_at(age);
            int recency=1+(age<=context_)+(age<=48)+(age<=12)+(age<=2);
            int old=code(id);
            if (!variant_) {
                bool same=token_at(age+1)==token;
                bool both=same && second && token_at(age+2)==second;
                store(id,std::max(old,recency+5*(same+both)));
            } else {
                store(id,old==0 ? recency : (old<=10 ? old+5 : old));
            }
        }
        for (int group=0;group<GROUPS;++group) {
            int lut=16+2*vocab_+32*group;
            int16_t adjustment[16];
            for (int j=0;j<16;++j) adjustment[j]=int16_t(i16(lut+2*j));
            for (int i=group*(vocab_/GROUPS); i<(group+1)*(vocab_/GROUPS); ++i) {
                int state=code(i);
                int delta=8*i8(16+2*i) + (state?16*i8(17+2*i):0) + adjustment[state];
                logits[i]=int16_t(std::clamp(int(logits[i])+delta,-32768,32767));
            }
        }
    }
};
} // namespace nf
