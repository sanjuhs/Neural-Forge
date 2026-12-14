// Streaming NFS1 decoder. The caller owns the ROM and Q9 logits buffer.
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace nf {
class Fsm {
    const std::vector<uint8_t>& rom_;
    int kind_, vocab_, lanes_;
    std::array<int8_t,128> state_{};

    int u16(int p) const { return rom_[p] | int(rom_[p+1]) << 8; }
    int i16(int p) const { return (u16(p)^32768)-32768; }
    static int clip(int x) { return std::clamp(x, -32768, 32767); }
    static int nearest(int64_t x, int shift) {
        // Symmetric nearest-even rounding, including negative ties.
        int64_t absx = x<0 ? -x : x, half = int64_t(1) << (shift-1);
        int whole = int(absx >> shift);
        int64_t rem = absx - (int64_t(whole) << shift);
        whole += rem>half || (rem==half && (whole&1));
        return x<0 ? -whole : whole;
    }

    template<typename T>
    int row(int& offset, const T* x, int count, int shift) const {
        int scale = u16(offset), bias = i16(offset+2);
        offset += 4;
        int dot = 0;
        for (int i=0; i<count; i+=2) {
            int packed = rom_[offset++];
            dot += x[i]*((packed&15)-8) + x[i+1]*((packed>>4)-8);
        }
        int64_t fixed = int64_t(dot)*scale + int64_t(bias)*(shift==8 ? 128 : 32768);
        return clip(nearest(fixed, shift));
    }

    void small(int token, int16_t* logits) {
        int values[8];
        for(int i=0; i<8; ++i) {
            int op = (rom_[32+2*token+i/4] >> (2*(i%4))) & 3;
            int value = (op&1) ? 1 : -1;
            int product = state_[i] * value;
            if (op&2) state_[i] = int8_t(value);
            values[i] = (kind_==1 ? product : state_[i]) * i16(16+2*i);
        }
        for(int j=0; j<vocab_; ++j) {
            int packed = u16(32+2*vocab_+2*j), acc = logits[j];
            for(int i=0; i<8; ++i)
                acc += values[i] * (2*((packed>>(2*i))&3) - 3);
            logits[j] = int16_t(clip(acc));
        }
    }

    void bank(int token, int16_t* logits) {
        int8_t features[384];
        for (int i=0; i<128; ++i) {
            int op = (rom_[16+32*token+i/4] >> (2*(i%4))) & 3;
            int8_t value = (op&1) ? 1 : -1;
            features[128+i] = value;
            features[256+i] = int8_t(state_[i]*value);
            if (op&2) state_[i] = value;
            features[i] = state_[i];
        }
        int offset = 16+32*vocab_;
        int16_t hidden[128];
        for(auto& f : hidden) f = int16_t(std::max(0,row(offset, features, 384, 8)));
        for(int j=0; j<vocab_; ++j)
            logits[j] = int16_t(clip(logits[j] + row(offset, hidden, 128, 15)));
    }
public:
    explicit Fsm(const std::vector<uint8_t>& rom) : rom_(rom) {
        if (rom.size()<16 || rom[0]!='N' || rom[1]!='F' || rom[2]!='S' || rom[3]!='1')
            throw std::invalid_argument("Expected NFS1 ROM");
        kind_=u16(4); vocab_=u16(6); lanes_=u16(8);
        int expected = kind_==2 ? 16+32*vocab_+196*128+68*vocab_ : 32+4*vocab_;
        if (kind_>2 || !vocab_ || vocab_%4 || lanes_!=(kind_==2 ? 128 : 8) ||
            u16(10)!=9 || u16(12) || u16(14) || rom.size()!=size_t(expected))
            throw std::invalid_argument("Invalid FSM metadata or payload size");
    }
    Fsm(std::vector<uint8_t>&&) = delete;
    int vocab() const { return vocab_; }
    int lanes() const { return lanes_; }
    void reset() { state_.fill(0); }
    void apply(int token, int16_t* logits) {
        if (token<0 || token>=vocab_ || !logits) throw std::invalid_argument("Invalid FSM input");
        if (!token) reset();
        if (kind_==2) bank(token, logits);
        else small(token, logits);
    }
};
} // namespace nf
