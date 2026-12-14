// Causal learned role correction. The caller owns the ROL1 image and logits.
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace nf {
class RoleNet {
    enum Kind {
        Other, Content, Name, Person, Pronoun, Speech, Article, Link, Transfer,
        Descriptor, Stop, Quote, Action, First, Possessive, Suffix
    };
    static constexpr int RING=320, CLASSES=16, STATES=8;
    const std::vector<uint8_t>& rom_;
    std::array<uint32_t,RING> entries_{};
    std::array<uint8_t,1024> codes_{};
    int vocab_, context_;
    bool dialog_;
    int actor_=0, prev_=0, count_=0, next_=0;
    bool speech_=false;

    int u16(int i) const { return int(rom_[i]) | (int(rom_[i+1])<<8); }
    int i8(int i) const { return (int(rom_[i])^128)-128; }
    int code(int id) const { return (codes_[id/2]>>(4*(id&1))) & 15; }
    void update(int id, int state) {
        int shift=4*(id&1);
        auto &row=codes_[id/2];
        row=uint8_t((row & ~(15<<shift)) | (std::max(state,code(id))<<shift));
    }

    void observe(int token, int kind) {
        int owner=actor_;
        const bool person=kind==Name || kind==Person;
        int relation=0;
        if (dialog_) {
            if (kind==Quote) speech_=!speech_;
            if (person && !speech_) actor_=token;
            owner=actor_;
            if (speech_) relation=person ? 7 : 5;
        } else {
            const bool object=kind==Content || kind==Person || kind==Descriptor;
            const bool cue=prev_==Article || prev_==Descriptor || prev_==Transfer || prev_==Possessive;
            if (person && prev_==Link) relation=7;
            else if (object && cue) relation=6;
            else if (person || object || kind==Action) relation=4;
            if (person) actor_=token;
        }
        prev_=kind;
        entries_[next_]=uint32_t(token | (owner<<11) | (relation<<22));
        if (++next_==RING) next_=0;
        count_=std::min(count_+1,RING);
    }

public:
    explicit RoleNet(const std::vector<uint8_t> &rom) : rom_(rom) {
        if (rom.size()<16 || rom[0]!='R' || rom[1]!='O' || rom[2]!='L' || rom[3]!='1')
            throw std::invalid_argument("Expected ROL1 image");
        vocab_=u16(6); context_=u16(10); dialog_=u16(4)==1;
        if (u16(4)>1 || vocab_<=0 || vocab_>2048 || vocab_%2 || u16(8)!=RING
                || !context_ || context_>=RING || u16(12)!=CLASSES || u16(14)!=9 ||
                rom.size()!=std::size_t(16+2*vocab_+CLASSES*STATES*CLASSES))
            throw std::invalid_argument("Unsupported ROL1 format or size");
        for (int i=0;i<vocab_;++i)
            if (rom[16+2*i]>=128 || (!i && rom[16]!=0))
                throw std::invalid_argument("Invalid role tags");
    }
    RoleNet(std::vector<uint8_t>&&) = delete;
    int vocab() const { return vocab_; }
    int context() const { return context_; }
    void reset() {
        actor_=prev_=count_=next_=0;
        speech_=false;
    }

    void apply(int token, int16_t *logits) {
        if (!logits || token<0 || token>=vocab_) throw std::invalid_argument("Invalid ROL1 input");
        int flags=rom_[16+2*token], kind=flags&15;
        if (!token) reset();
        else observe(token,kind);
        codes_.fill(0);
        for (int age=1;age<=count_;++age) {
            int pos=next_-age;
            uint32_t packed=entries_[pos<0 ? pos+RING : pos];
            int id=packed&2047, owner=(packed>>11)&2047, rel=packed>>22;
            int state=1 + (age<=context_) + (age<=24);
            if (dialog_ && rel) state=4;
            if (actor_ && actor_==owner) state=std::max(state,rel);
            if (actor_==id) state=std::max(state,dialog_ ? 6 : 5);
            update(id,state);
        }
        int cue=dialog_ ? (flags>>4)+8*int(speech_) : kind;
        int offset=16+2*vocab_+cue*STATES*CLASSES;
        std::array<int8_t,STATES*CLASSES> lut{};
        for (int j=0;j<STATES*CLASSES;++j) lut[j]=int8_t(i8(offset+j));
        for (int i=0;i<vocab_;++i) {
            int label=rom_[16+2*i]&15;
            int delta=8*i8(17+2*i) + 16*lut[code(i)*CLASSES+label];
            logits[i]=int16_t(std::clamp(int(logits[i])+delta,-32768,32767));
        }
    }
};
} // namespace nf
