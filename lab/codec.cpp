// Host-side lossless arithmetic coder for the fixed integer decoder.
// The probability path and arithmetic intervals use integers only.
// The untouched source relies on main's implicit return of zero. The renamed
// entry point below is never called.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wreturn-type"
#define main original_decoder_entry
#include "../fixed/decoder.cpp"
#undef main
#pragma GCC diagnostic pop

#include <cmath>
#include <cstring>
#include <iomanip>
#include <limits>
#include <memory>
#include <sstream>
#include <span>
#ifdef NF_CODEC_FSM
#include "fsm.hpp"
#endif
#ifdef NF_CODEC_FASTSTATE
#include "faststate.hpp"
#include "role_net.hpp"
#include "gate.hpp"
#include "memory.hpp"
#endif

namespace {
using Bytes = std::vector<u8>;
using Wide = __uint128_t;
constexpr u64 TOTAL = UNIT * 1024;
constexpr u64 HALF = u64{1} << 63;
constexpr u64 QUARTER = HALF / 2;
#ifdef NF_KV4
constexpr uint32_t MAGIC = 0x344b464e; // NFK4
#elif defined(NF_KV6)
constexpr uint32_t MAGIC = 0x314b464e; // NFK1, same model weights with six-bit cache
#else
constexpr uint32_t MAGIC = 0x3143464e; // NFC1
#endif

// A cheap corruption guard for the experiment. SHA-256 digests are in the report.
u64 fingerprint(std::span<const u8> bytes) {
    u64 h = 14695981039346656037ULL;
    for (u8 b : bytes) h = (h ^ b) * 1099511628211ULL;
    return h;
}
Bytes load(const std::string& path) {
    std::ifstream f(path, std::ios::binary|std::ios::ate);
    auto n = f.tellg();
    check(n>0, "missing or empty input");
    Bytes data(static_cast<size_t>(n));
    f.seekg(0);
    read(f,data.data(),data.size());
    return data;
}
template<typename T> void append(Bytes& bytes, T value) {
    size_t n = bytes.size();
    bytes.resize(n+sizeof(T));
    std::memcpy(bytes.data()+n,&value,sizeof(T));
}
template<typename T> T take(std::span<const u8>& stream) {
    check(stream.size()>=sizeof(T), "truncated input");
    T value;
    std::memcpy(&value,stream.data(),sizeof(T));
    stream=stream.subspan(sizeof(T));
    return value;
}

// Classic binary arithmetic coding, with inclusive bounds and E3 underflow.
// After normalization the interval has more than 2^62 points. Every positive
// integer probability therefore has a nonempty subinterval. Multiplications
// can use up to 127 bits when the full initial span is 2^64.
struct Arithmetic {
    u64 lo=0, hi=~u64{0}, pending=0, bits=0, code=0;
    bool decoding;
    Bytes packed;
    std::span<const u8> source;

    explicit Arithmetic(bool decode, std::span<const u8> payload)
        : decoding(decode), source(payload) {
        if (decoding) for (int i=0; i<64; ++i) shift_in();
    }
    void shift_in() {
        code <<= 1;
        if (bits/8 < source.size())
            code |= (source[bits/8] >> (7-bits%8)) & 1;
        ++bits;
    }
    void write_bit(bool bit) {
        if (!(bits%8)) packed.push_back(0);
        packed.back() |= u8(bit << (7-bits%8));
        ++bits;
    }
    void output(bool bit) {
        if (decoding) return;
        write_bit(bit);
        while (pending) { write_bit(!bit); --pending; }
    }
    void finish() {
        if (decoding) return;
        ++pending;
        output(lo>=QUARTER);
    }
    u64 locate() const {
        check(lo<=code && code<=hi,"arithmetic code outside interval");
        return u64((((Wide(code)-lo+1)*TOTAL)-1)/(Wide(hi)-lo+1));
    }
    void advance(u64 a, u64 b) {
        Wide range = Wide(hi)-lo+1;
        check(a<b && b<=TOTAL && range>TOTAL,"invalid interval");
        hi = u64(lo + ((range*b)>>62) - 1);
        lo = u64(lo + ((range*a)>>62));
        for (;;) {
            if (hi < HALF) output(false);
            else if (lo >= HALF) output(true); // high bit drops in the shift
            else if (lo >= QUARTER && hi < 3*QUARTER) {
                ++pending;
                lo -= QUARTER;
                hi -= QUARTER;
                if (decoding) code -= QUARTER;
            } else break;
            lo <<= 1;
            hi = (hi<<1)|1;
            if (decoding) shift_in();
        }
    }
};

#ifdef NF_CODEC_FSM
// The P4 image stores Q7 signed biases then Q7 signed count coefficients.
struct Counts {
    const Bytes& params;
    std::array<u8,2048> state{};
    explicit Counts(const Bytes& image) : params(image) {
        check(params.size()==4096,"expected two signed byte rows");
    }
    void reset() { state.fill(0); }
    void apply(int token, i16* logits) {
        check(unsigned(token)<state.size(),"invalid counter input");
        if (state[token]<255) ++state[token]; // Includes the latest visible ID and BOS.
        for (size_t i=0;i<state.size();++i) {
            int level=std::bit_width(1u+state[i])-1;
            int delta=4*(int(i8(params[i]))+int(i8(params[state.size()+i]))*level);
            logits[i]=i16(std::clamp(int(logits[i])+delta,-32768,32767));
        }
    }
};
#endif

// Extract Q9 logits with the decoder's public trace API. Reconstruct the
// same calibrated integer distribution, optionally changing the raw logits
// before temperature scaling. No changes to the frozen decoder are needed.
struct Predictor {
    std::istringstream input;
    Decoder net;
    std::ostringstream trace;
    std::vector<i16> logits;
    std::array<u16,128> lut;
    std::vector<u64> cdf;
    int layers, inv_temp;
#ifdef NF_CODEC_FSM
    std::unique_ptr<nf::Fsm> fsm;
    std::unique_ptr<Counts> counts;
#endif
#ifdef NF_CODEC_FASTSTATE
    std::unique_ptr<nf::FastState> fast;
    std::unique_ptr<nf::RoleNet> role;
    std::unique_ptr<nf::Gate> gate;
    std::unique_ptr<nf::Memory> memory;
#endif
    Predictor(const Bytes& rom, const Bytes& correction)
        : input(std::string(reinterpret_cast<const char*>(rom.data()),rom.size())), net(input) {
        u16 header[16];
        std::memcpy(header,rom.data(),sizeof(header));
        layers=header[4];
        inv_temp=header[10];
        logits.resize(header[14]);
        cdf.resize(logits.size()+1);
        const size_t tail = header[13]+32+sizeof(lut);
        check(tail<=rom.size(),"bad table offset");
        std::memcpy(lut.data(),rom.data()+rom.size()-tail,sizeof(lut));
        if (correction.empty()) return;
#ifdef NF_CODEC_FASTSTATE
        if (correction.size()>=4 && correction.size()!=4096 && !std::memcmp(correction.data(),"MEM1",4)) {
            memory=std::make_unique<nf::Memory>(correction);
            check(size_t(memory->vocab())==logits.size() && memory->context()==header[5],
                  "Memory vocabulary or window mismatch");
            return;
        }
        if (correction.size()>=4 && correction.size()!=4096 && !std::memcmp(correction.data(),"GAT1",4)) {
            gate=std::make_unique<nf::Gate>(correction);
            check(size_t(gate->vocab())==logits.size() && gate->context()==header[5],
                  "Gate vocabulary or window mismatch");
            return;
        }
        if (correction.size()>=4 && correction.size()!=4096 && !std::memcmp(correction.data(),"ROL1",4)) {
            role=std::make_unique<nf::RoleNet>(correction);
            check(size_t(role->vocab())==logits.size() && role->context()==header[5],
                  "RoleNet vocabulary or window mismatch");
            return;
        }
        if (correction.size()>=4 && correction.size()!=4096 && !std::memcmp(correction.data(),"FST1",4)) {
            fast=std::make_unique<nf::FastState>(correction);
            check(size_t(fast->vocab())==logits.size() && fast->context()==header[5],
                  "FastState vocabulary or window mismatch");
            return;
        }
#endif
#ifdef NF_CODEC_FSM
        if (correction.size()==4096) {
            check(logits.size()==2048,"counter vocabulary mismatch");
            counts=std::make_unique<Counts>(correction);
        } else {
            fsm=std::make_unique<nf::Fsm>(correction);
            check(size_t(fsm->vocab())==logits.size(),"FSM vocabulary mismatch");
        }
#else
        throw std::runtime_error("unsupported correction or missing codec build flag");
#endif
    }
    void reset() {
        net.reset();
#ifdef NF_CODEC_FSM
        if (fsm) fsm->reset();
        if (counts) counts->reset();
#endif
#ifdef NF_CODEC_FASTSTATE
        if (fast) fast->reset();
        if (role) role->reset();
        if (gate) gate->reset();
        if (memory) memory->reset();
#endif
    }
    void predict(int token) {
        trace.seekp(0);
        Copy tickets=net.forward(token,&trace);
        auto raw=trace.view();
        auto offset=sizeof(KV)*layers;
        check(raw.size()==offset+logits.size()*sizeof(i16),"unexpected trace");
        std::memcpy(logits.data(),raw.data()+offset,logits.size()*sizeof(i16));
#ifdef NF_CODEC_FSM
        if (fsm) fsm->apply(token,logits.data());
        if (counts) counts->apply(token,logits.data());
#endif
#ifdef NF_CODEC_FASTSTATE
        if (fast) fast->apply(token,logits.data());
        if (role) role->apply(token,logits.data());
        if (gate) gate->apply(token,logits.data());
        if (memory) memory->apply(token,logits.data());
#endif
        for (auto& v : logits)
            v=i16(std::clamp<i64>(rs(int(v)*inv_temp,8),-32768,32767));
        auto top=std::max_element(logits.begin(),logits.end());
        u64 sum=0;
        for (size_t t=0;t<logits.size();++t) {
            int u=int(rs(i64{*top-logits[t]}*47274,17));
            int shift=u>>7;
            i64 value=i64{lut[u&127]}<<15;
            if (shift) value=shift>=32 ? 0 : rs(value,shift);
            cdf[t+1]=std::max<i64>(value,1);
            sum+=cdf[t+1];
        }
        auto scale=UNIT/sum;
        for (size_t t=1;t<cdf.size();++t) cdf[t]*=scale;
        cdf[1+(top-logits.begin())]+=UNIT%sum;
        for (size_t t=1;t<cdf.size();++t) cdf[t]*=4*(256-tickets.mix);
        for (int id : tickets.tickets) cdf[1+id]+=u64(tickets.mix)*UNIT;
        for (size_t t=1;t<cdf.size();++t) {
            check(cdf[t]>0,"zero coding mass");
            cdf[t]+=cdf[t-1];
        }
        check(cdf.back()==TOTAL,"incorrect distribution total");
    }
};

[[maybe_unused]] void run(bool decode, const Bytes& rom, const Bytes& correction, const Bytes& src,
         const char* output, std::ostream* masses) {
    Predictor model(rom,correction);
    std::span<const u8> in(src);
    std::vector<uint32_t> counts;
    Bytes out;
    u64 model_id=fingerprint(rom);
    u64 branch_id=correction.empty()? 0 : fingerprint(correction);
    if (decode) {
        check(in.size()>8,"missing footer");
        auto footer=in.last(8);
        in=in.first(in.size()-8);
        check(take<u64>(footer)==fingerprint(in),"invalid frame checksum");
        check(take<uint32_t>(in)==MAGIC,"invalid codec version");
        check(take<u64>(in)==model_id && take<u64>(in)==branch_id,"model mismatch");
        uint32_t n=take<uint32_t>(in);
        check(n && n<=in.size()/2,"invalid story count");
        for (uint32_t i=0;i<n;++i) {
            uint32_t count=take<u16>(in);
            if (!count) count=take<uint32_t>(in);
            check(count>1 && count<=1000000,"invalid story length");
            counts.push_back(count);
        }
        check(!in.empty(),"missing arithmetic payload");
    } else {
        auto records=in;
        while (!records.empty()) {
            auto count=take<uint32_t>(records);
            check(count>1 && count<=1000000 && records.size()>=count*2,"invalid story length");
            counts.push_back(count);
            records=records.subspan(count*2);
        }
        check(!counts.empty() && counts.size()<=UINT32_MAX,"invalid story count");
        append(out,MAGIC);
        append(out,model_id);
        append(out,branch_id);
        append(out,uint32_t(counts.size()));
        for (auto n : counts) {
            append(out,u16(n<=UINT16_MAX?n:0));
            if (n>UINT16_MAX) append(out,n);
        }
    }
    Arithmetic coder(decode,in);
    u64 targets=0;
    long double ideal=0;
    for (uint32_t n : counts) {
        if (decode) {
            append(out,n);
            append(out,u16(0));
        } else {
            check(take<uint32_t>(in)==n && take<u16>(in)==0,"expected BOS");
        }
        model.reset();
        int token=0;
        for (uint32_t j=1; j<n; ++j) {
            model.predict(token);
            auto& cdf=model.cdf;
            if (decode) {
                auto it=std::upper_bound(cdf.begin(),cdf.end(),coder.locate());
                token=int(it-cdf.begin())-1;
                append(out,u16(token));
            } else token=take<u16>(in);
            check(token>0 && size_t(token)<model.logits.size(),"invalid target");
            const u64 mass=cdf[token+1]-cdf[token];
            if (masses) emit(*masses,&mass,1);
            ideal+=62-std::log2(static_cast<long double>(mass));
            coder.advance(cdf[token],cdf[token+1]);
            ++targets;
        }
    }
    coder.finish();
    if (!decode) {
        out.insert(out.end(),coder.packed.begin(),coder.packed.end());
        append(out,fingerprint(out));
    }
    std::ofstream dest(output,std::ios::binary);
    emit(dest,out.data(),out.size());
    dest.close();
    check(bool(dest),"failed to close output");
    size_t payload=decode?in.size():coder.packed.size();
    std::cout << std::setprecision(17) << "{\"stories\":" << counts.size()
              << ",\"targets\":" << targets << ",\"ideal_bits\":" << ideal
              << ",\"payload_bytes\":" << payload
              << ",\"frame_bytes\":" << (decode?src.size():out.size())-payload;
    if (!decode) std::cout << ",\"payload_bits\":" << coder.bits;
    std::cout << "}\n";
}
} // namespace

#ifndef NF_PROBE
int main(int argc, char** argv) try {
    check(argc>=5 && (std::string(argv[1])=="encode" || std::string(argv[1])=="decode"),
          "usage: codec (encode|decode) ROM INPUT OUTPUT [--fsm FILE] [--masses FILE]");
    Bytes correction;
    std::ofstream masses;
    for (int i=5; i<argc; i+=2) {
        check(i+1<argc,"missing option value");
        std::string key=argv[i];
        if (key=="--fsm") correction=load(argv[i+1]);
        else if (key=="--masses") {
            masses.open(argv[i+1],std::ios::binary);
            check(bool(masses),"cannot open mass file");
        } else throw std::runtime_error("unknown option");
    }
    run(std::string(argv[1])=="decode",load(argv[2]),correction,load(argv[3]),
        argv[4],masses.is_open()?&masses:nullptr);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
#endif
