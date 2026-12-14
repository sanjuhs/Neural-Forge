// GAT1 streaming gate. The caller owns the ROM and signed Q9 logit buffer.
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace nf {
class Gate {
    static constexpr int RING=384, GROUPS=32, STATES=16, BINS=8;
    static constexpr int ROW_BYTES=STATES*BINS;
    const std::vector<uint8_t>& rom_;
    std::array<uint16_t,RING> history_{};
    std::array<uint8_t,1024> codes_{};
    int vocab_, context_, count_=0, next_=0;
    bool clearance_;

    int u16(int i) const { return rom_[i] | (int(rom_[i+1])<<8); }
    int i16(int i) const { return (u16(i)^32768)-32768; }
    int i8(int i) const { return (rom_[i]^128)-128; }
    int token_at(int age) const {
        if (age>count_) return 0;
        int p=next_-age;
        return history_[p<0 ? p+RING : p];
    }
    int code(int id) const { return (codes_[id/2] >> (4*(id&1))) & 15; }
    void store(int id,int value) {
        int shift=4*(id&1);
        auto &row=codes_[id/2];
        row=uint8_t((row & ~(15<<shift)) | (value<<shift));
    }
    static int bin(int deficit) {
        return (deficit>0)+(deficit>256)+(deficit>512)+(deficit>1024)
             + (deficit>1792)+(deficit>2816)+(deficit>4096);
    }
    int band(int group) const {
        int common=(group>=1)+(group>=4)+(group>=8)+(group>=16)+(group>=24);
        return clearance_ ? common : common+(group>=2)+(group>=12);
    }
    void observe(int token) {
        if (!token) reset();
        else {
            history_[next_]=uint16_t(token);
            if (++next_==RING) next_=0;
            count_=std::min(count_+1,RING);
        }
        codes_.fill(0);
        const int second=token_at(2);
        for (int age=1;age<=std::min(count_,RING-2);++age) {
            const int id=token_at(age);
            const bool same=token_at(age+1)==token;
            const bool both=same && second && token_at(age+2)==second;
            const int state=1+(age<=context_)+(age<=48)+(age<=12)+(age<=2)
                              +5*(same+both);
            store(id,std::max(state,code(id)));
        }
    }
public:
    explicit Gate(const std::vector<uint8_t>& rom):rom_(rom) {
        if (rom.size()<16 || rom[0]!='G' || rom[1]!='A' || rom[2]!='T' || rom[3]!='1')
            throw std::invalid_argument("Expected GAT1 image");
        clearance_=u16(4)==1;
        vocab_=u16(6);
        context_=u16(10);
        int bytes=16+2*vocab_+2*STATES*GROUPS+ROW_BYTES*(clearance_ ? 12 : 8);
        if (u16(4)>1 || !vocab_ || vocab_>2048 || vocab_%GROUPS || u16(8)!=RING ||
            !context_ || context_>=RING-2 || u16(12)!=GROUPS || u16(14)!=9 ||
            rom.size()!=std::size_t(bytes))
            throw std::invalid_argument("Unsupported GAT1 format or size");
    }
    Gate(std::vector<uint8_t>&&) = delete;
    int vocab() const { return vocab_; }
    int context() const { return context_; }
    void reset() { count_=next_=0; }

    void apply(int token,int16_t* logits) {
        if (!logits || token<0 || token>=vocab_)
            throw std::invalid_argument("Invalid GAT1 input");
        observe(token);
        // Finish this pass over unmodified raw scores before any logit writes.
        // Treat ties as zero clearance. Differences can be as large as 65535.
        int peak=-32768, second=-32768;
        for (int i=0;i<vocab_;++i) {
            const int raw=logits[i];
            second=std::max(second,std::min(peak,raw));
            peak=std::max(peak,raw);
        }
        const int bank_start=clearance_ && peak-second>=512 ? 6 : 0;
        const int base=16+2*vocab_;
        const int rows=base+2*STATES*GROUPS+bank_start*ROW_BYTES;
        int loaded=-1;
        std::array<int8_t,ROW_BYTES> gate{};
        for (int group=0;group<GROUPS;++group) {
            if (loaded!=band(group)) {
                loaded=band(group);
                for (int j=0;j<ROW_BYTES;++j)
                    gate[j]=int8_t(i8(rows+loaded*ROW_BYTES+j));
            }
            std::array<int16_t,STATES> offset{};
            for (int j=0;j<STATES;++j)
                offset[j]=int16_t(i16(base+2*(group*STATES+j)));
            for (int i=group*(vocab_/GROUPS);i<(group+1)*(vocab_/GROUPS);++i) {
                const int state=code(i);
                const int correction=gate[state*BINS+bin(peak-logits[i])];
                const int delta=8*i8(16+2*i)+(state ? 16*i8(17+2*i) : 0)
                               +offset[state]+16*correction;
                logits[i]=int16_t(std::clamp(int(logits[i])+delta,-32768,32767));
            }
        }
    }
};
} // namespace nf
