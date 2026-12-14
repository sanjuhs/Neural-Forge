// Integer paged MQA, streaming one token at a time. Input files are little-endian.
// The host records rational probabilities and optional traces. No logarithms or
// floating-point operations occur in this program, including the probability path.
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>
#include <string>
#if defined(NF_KV4) && defined(NF_KV6)
#error "Select only one KV cache precision"
#endif
#if defined(NF_KV4) || defined(NF_KV6)
#include "../lab/kv.hpp"
#endif

namespace {
using i8 = int8_t;
using i16 = int16_t;
using u8 = uint8_t;
using u16 = uint16_t;
using i64 = int64_t;
using u64 = uint64_t;
constexpr int D=16, RING=128, TILE=4;
constexpr u64 UNIT=u64{1}<<52;
static_assert(std::endian::native == std::endian::little);

void check(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}
template<class T> void read(std::istream& f, T* dst, size_t n) {
    check(bool(f.read(reinterpret_cast<char*>(dst), n*sizeof(T))), "short read");
}
template<class T> void emit(std::ostream& f, const T* src, size_t n) {
    check(bool(f.write(reinterpret_cast<const char*>(src), n*sizeof(T))), "write failed");
}

// Round to nearest, ties towards positive infinity. C++20 defines signed >>.
i64 rs(i64 x, int s) { return (x + (i64{1} << (s-1))) >> s; }
i64 div_near(i64 x, i64 n) { return (x + (x >= 0 ? n/2 : -((n-1)/2))) / n; }
i64 root(i64 n) {
    // Bit-pair integer square root. Inputs are bounded by 2^51.
    i64 result = 0;
    for (i64 bit = i64{1}<<50; bit; bit >>= 2) {
        i64 trial = result + bit;
        result >>= 1;
        if (n >= trial) { n -= trial; result += bit; }
    }
    return result;
}

struct Matrix {
    int rows, cols, bits, adj=0;
    std::vector<u8> packed;
    std::vector<u16> scales;
    Matrix(std::istream& rom, int r, int c, int b)
        : rows(r), cols(c), bits(b), packed(r*c*b/8), scales(r) {
        read(rom, packed.data(), packed.size());
        read(rom, scales.data(), scales.size());
    }
    // Keep weights packed. The row dot fits int32 for <=2048 columns,
    // signed int16 activations and a maximum coefficient magnitude of 8.
    int dot(int row, const i16* a) const {
        const u8* p = packed.data() + row*cols*bits/8;
        int sum = 0;
        if (bits == 4) {
            for (int j=0; j<cols/2; j++)
                sum += ((p[j]&15)-8)*a[2*j] + ((p[j]>>4)-8)*a[2*j+1];
        } else {
            for (int j=0; j<cols/4; j++) {
                int t = p[j];
                sum += (2*(t&3)-3)*a[4*j] + (2*((t>>2)&3)-3)*a[4*j+1]
                    + (2*((t>>4)&3)-3)*a[4*j+2] + (2*(t>>6)-3)*a[4*j+3];
            }
        }
        return sum;
    }
    i64 project(int row, const i16* x, int out_frac) const {
        return rs(i64{dot(row,x)}*scales[row], 28-adj-out_frac); // Q10 x Q(18-adj)
    }
};

#ifdef NF_KV4
using KV = nf_kv4::Slot;
// 585/4096 approximates 1/7. The 42-bit numerator bound keeps the
// worst-case reciprocal within the original 25-bit multiplier input.
constexpr int KV_SCALE=7, KEY_FACTOR=585, KEY_SHIFT=26, RECIP_BITS=42;
#elif defined(NF_KV6)
using KV = nf_kv6::Slot;
// 1057/32768 approximates 1/31. Two fewer reciprocal bits keep the
// reciprocal in 25 bits even for a single key, where den == 32768.
constexpr int KV_SCALE=31, KEY_FACTOR=1057, KEY_SHIFT=29, RECIP_BITS=44;
#else
struct KV {
    i8 k[D], v[D];
    u16 key_peak, value_peak;
};
static_assert(sizeof(KV) == 36);
constexpr int KV_SCALE=127, KEY_FACTOR=129, KEY_SHIFT=28, RECIP_BITS=46;
#endif
struct Copy {
    int mix = 0;
    int tickets[4]{};
};
struct Probability {
    u64 plain, base, selected; // denominators UNIT, UNIT, UNIT*1024
};
static_assert(sizeof(Probability)==24);

// Fixed number of random bits per step. Deterministic demo generator, using
// xoshiro128++ with a nonzero initial state. Accuracy assumes uniform draws.
class Rng {
    uint32_t a,b=0x6a09e667,c=0xbb67ae85,d=0x3c6ef372;
public:
    explicit Rng(uint32_t seed): a(seed) { for (int i=0;i<16;i++) next(); }
    uint32_t next() {
        auto result=std::rotl(a+d,7)+a, t=b<<9;
        c^=a; d^=b; b^=c; a^=d;
        c^=t; d=std::rotl(d,11);
        return result;
    }
};

class Decoder {
    int w, h, ff, layers, span, inv_temp, sqrt_w, q_offset, vocab;
    std::vector<u16> offsets;
    std::vector<u8> text;
    bool copy;
    std::vector<Matrix> matrices;
    std::vector<u16> norm;
    std::vector<i16> phases;
    std::array<u8,32> policy{}; // ROM
    std::array<u16,128> lut{};  // SRAM copy of exp ROM
    std::array<u16,RING> history{};
    std::vector<KV> cache;
    std::vector<i16> scratch;
    int pos = 0;

    enum Stage { RESIDUAL, NORM, QKV, ROTATE, SCORES, ATTENDED, RELU, LOGIT };
    u64 clips[8]{};
    u64 target_floors = 0;

    i16 clamp(i64 x, Stage where) {
        if (x < -32768 || x > 32767) clips[where]++;
        return i16(std::clamp<i64>(x,-32768,32767));
    }
    // Signed 18-bit residuals occupy one x32 word apiece. The two guard
    // bits prevent clipping in later layers of long-trained models.
    static i64 get(const i16* x, int i) {
        return int(x[2*i+1])*65536 + u16(x[2*i]);
    }
    void put(i16* x, int i, i64 value) {
        if (value<-131072 || value>131071) ++clips[RESIDUAL];
        auto y=std::clamp<i64>(value,-131072,131071);
        x[2*i]=i16(y);
        x[2*i+1]=i16(y>>16);
    }
    void rms(const i16* x, int layer, i16* out) {
        i64 sq = 0;
        for (int i=0; i<w; ++i) sq += get(x,i)*get(x,i);
        i64 r = root((sq<<16)/w + 42950); // RMS in Q16, epsilon round(1e-5*2^32)
        i64 inv = div_near(i64{1}<<32, r);
        for (int i=0; i<w; ++i) {
            i64 u = rs(get(x,i)*inv,12); // Q8 x Q16 -> Q12
            out[i] = clamp(rs(u*norm[w*layer+i],16), NORM);
        }
    }
    void phase_for(i16* phase) const {
        auto a = phases.data()+(pos%span)*D;
        auto b = phases.data()+(span+(pos/span)%32)*D;
        for (int j=0; j<D; j+=2) {
            phase[j] = i16(rs(a[j]*b[j]-a[j+1]*b[j+1],14));
            phase[j+1] = i16(rs(a[j]*b[j+1]+a[j+1]*b[j],14));
        }
    }
    void rotate(i16* x, const i16* phase) {
        for (int j=0; j<D/2; j++) {
            int a=x[j], b=x[j+D/2], c=phase[2*j], s=phase[2*j+1];
            x[j] = clamp(rs(a*c-b*s,14),ROTATE);
            x[j+D/2] = clamp(rs(a*s+b*c,14),ROTATE);
        }
    }
    static u16 quantize(const i16* v, i8* dst) {
        int peak = 1;
        for (int j=0; j<D; j++) peak = std::max(peak,std::abs(int(v[j])));
        for (int j=0; j<D; j++) dst[j] = i8(div_near(KV_SCALE*v[j],peak));
        return u16(peak); // implicit scale peak/(KV_SCALE*1024)
    }
#if defined(NF_KV4) || defined(NF_KV6)
    static u16 quantize(const i16* v, decltype(KV::k) &dst) {
        i8 lanes[D];
        auto peak = quantize(v,lanes);
        dst.pack(lanes);
        return peak;
    }
#endif
    // Nearest 1/128 octave. 47274 is log2(e) in Q15.
    int exp_neg(int delta, bool output) const {
        int u = int(rs(i64{delta}*47274,output ? 17 : 16));
        i64 top = i64{lut[u&127]} << (output ? 15 : 0);
        int shift = u >> 7;
        return shift >= 32 ? 0 : shift == 0 ? int(top) : int(rs(top,shift));
    }
    // One SRAM read of a K or V vector for up to four query heads.
    void attend(const i16* q, const KV* ring, i16* tmp, i16* y, int count) {
        int seen=std::min(pos+1,span), peak[TILE];
        std::fill_n(peak,TILE,-32768);
        for (int i=0; i<seen; i++) for (int a=0; a<count; a++) {
            int dot=0;
            for (int j=0; j<D; j++) dot += q[D*a+j]*ring[i].k[j];
            // Approximate 1/KV_SCALE, divide by sqrt(D), convert Q20 to Q8.
            int s=clamp(rs(i64{dot}*ring[i].key_peak*KEY_FACTOR,KEY_SHIFT),SCORES);
            tmp[i*count+a]=i16(s);
            peak[a]=std::max(peak[a],s);
        }
        i64 sums[TILE][D]{}, den[TILE]{};
        for (int i=0; i<seen; i++) for (int a=0; a<count; a++) {
            int e=exp_neg(peak[a]-tmp[i*count+a],false);
            den[a] += e;
            i64 alpha=e*int(ring[i].value_peak);
            for (int j=0; j<D; j++) sums[a][j] += alpha*ring[i].v[j];
        }
        for (int a=0; a<count; a++) {
            // Biased numerator < 2^RECIP_BITS, so one correction suffices.
            static_assert(256LL*32768*KV_SCALE*32769 < (i64{1}<<RECIP_BITS));
            i64 divisor=KV_SCALE*den[a], inv=(i64{1}<<RECIP_BITS)/divisor;
            for (int j=0; j<D; j++) {
                auto v=sums[a][j];
                i64 n=std::abs(v)+(v<0 ? (divisor-1)/2 : divisor/2);
                i64 result=(n*inv)>>RECIP_BITS;
                result += n-result*divisor >= divisor;
                y[a*D+j]=clamp(v<0 ? -result : result,ATTENDED);
            }
        }
    }
    // Choose the nearest four longest matching suffixes from visible inputs.
    Copy choose_copy(int token) {
        Copy out;
        history[pos%RING]=u16(token);
        auto back = [&](int lag) { return history[(pos-lag)%RING]; };
        int best=0, count=0;
        for (int lag=1; lag<std::min(pos,RING); ++lag) {
            int order=0;
            while (order < 8 && lag+order < std::min(pos,RING)
                   && back(order)==back(lag+order)) ++order;
            if (!order || order<best) continue;
            if (order>best) { best=order; count=0; }
            if (count<4) out.tickets[count++]=back(lag-1);
        }
        if (count) {
            for (int i=count;i<4;++i) out.tickets[i]=out.tickets[i%count];
            bool agree = true;
            for (int i=1;i<4;++i) agree &= out.tickets[i]==out.tickets[0];
            int bin = 6*(std::min(best,5)-1)+2*(count==1?0:agree?1:2)+(out.tickets[0]>=512);
            out.mix = policy[bin];
        }
        return out;
    }

public:
    explicit Decoder(std::istream& rom) {
        u16 a[16];
        read(rom,a,16);
        w=a[1]; h=a[2]; ff=a[3]; layers=a[4]; span=a[5];
        inv_temp=a[10]; sqrt_w=a[11]; copy=a[12]; vocab=a[14];
        check(a[0]==0x3146 && w>0 && w<=512 && w%16==0 && h>0 && h<=32 &&
              ff>0 && ff<=2048 && ff%16==0 && layers>0 && layers<=16 &&
              span>0 && span<=256 && inv_temp>=128 && inv_temp<=512 &&
              a[12]<=1 && a[13]>2*(vocab+1) && a[15]<=6 &&
              (vocab==1024 || vocab==2048 || vocab==4096), "unsupported config");
        for (int i=6;i<=9;++i) check(a[i]==2 || a[i]==4, "invalid bits");
        check(a[6]==4, "embedding must be W4");
        matrices.emplace_back(rom,vocab,w,4);
        for (int l=0;l<layers;++l) {
            matrices.emplace_back(rom,(h+2)*D,w,a[7]);
            matrices.emplace_back(rom,w,h*D,a[7]);
            matrices.emplace_back(rom,ff,w,a[8]);
            matrices.emplace_back(rom,w,ff,a[9]);
        }
        for (auto& matrix:matrices) matrix.adj=a[15];
        norm.resize((2*layers+1)*w);
        phases.resize((span+32)*D);
        read(rom,norm.data(),norm.size());
        read(rom,phases.data(),phases.size());
        for (auto c : phases) check(std::abs(int(c))<=16384, "bad rotation");
        read(rom,lut.data(),lut.size());
        check(lut[0]==32768, "invalid exp table");
        for (auto e : lut) check(e<=32768, "invalid exponent");
        read(rom,policy.data(),policy.size());
        for (auto a0 : policy) check(a0<=192, "invalid copy table");
        offsets.resize(vocab+1);
        text.resize(a[13]-2*(vocab+1));
        read(rom,offsets.data(),offsets.size());
        read(rom,text.data(),text.size());
        check(offsets[0]==0 && offsets[1]==0 && offsets.back()==text.size() && rom.peek()==EOF,
              "bad ROM length or token table");
        for (int i=1; i<vocab; i++)
            check(offsets[i]<offsets[i+1] && offsets[i+1]-offsets[i]<=32,"bad text piece");
        cache.resize(layers*span);
        q_offset=2*w+std::max(w,h*D);
        scratch.resize(std::max({q_offset+(h+2)*D+std::min(h,TILE)*span, 3*w+ff, w+vocab}));
        size_t sram=sizeof(KV)*cache.size()+2*scratch.size()+sizeof(history)+sizeof(lut);
        check(sram<=32768, "on-chip SRAM exceeded");
    }

    void reset() { pos=0; } // old entries become invisible when position resets

    Copy forward(int token, std::ostream* trace) {
        check(token>=0 && token<vocab && (token==0)==(pos==0), "invalid input");
        auto* x=scratch.data();
        auto* z=x+2*w;
        auto* q=x+q_offset;
        const Matrix& table=matrices[0];
        auto coeff=i64{table.scales[token]} * sqrt_w;
        for (int i=0; i<w; i++) {
            int a = ((table.packed[(token*w+i)/2]>>(4*(i&1)))&15)-8;
            put(x,i,rs(a*coeff,21-table.adj));
        }
        i16 phase[D];
        phase_for(phase);
        for (int l=0;l<layers;l++) {
            auto mat=matrices.data()+1+4*l;
            rms(x,2*l,z);
            for (int i=0;i<(h+2)*D;++i) q[i]=clamp(mat[0].project(i,z,10),QKV);
            for (int i=0;i<=h;++i) rotate(q+i*D,phase);
            auto ring=cache.data()+l*span;
            KV& slot=ring[pos%span];
            slot.key_peak=quantize(q+h*D,slot.k);
            slot.value_peak=quantize(q+(h+1)*D,slot.v);
            if (trace) emit(*trace,&slot,1);
            for (int i=0;i<h;i+=TILE)
                attend(q+i*D,ring,q+(h+2)*D,z+i*D,std::min(TILE,h-i));
            for (int i=0;i<w;++i) put(x,i,get(x,i)+mat[1].project(i,z,8));
            rms(x,2*l+1,z);
            auto* hidden=z+w;
            for (int i=0;i<ff;++i) hidden[i]=clamp(std::max<i64>(mat[2].project(i,z,10),0),RELU);
            for (int i=0;i<w;++i) put(x,i,get(x,i)+mat[3].project(i,hidden,8));
        }
        // Compact to int16 in place. Each write is behind the next x32 read.
        rms(x,2*layers,x);
        auto* logits=x+w;
        for (int i=0;i<vocab;++i) logits[i]=clamp(table.project(i,x,9),LOGIT);
        if (trace) emit(*trace,logits,vocab);
        auto tickets=copy ? choose_copy(token) : Copy{};
        ++pos;
        return tickets;
    }

    // A power-of-two sample space avoids unbounded rejection sampling.
    // Assign the small division remainder to the first maximum logit.
    struct Distribution {
        int first, peak;
        u64 scale, remainder;
    };
    Distribution distribution(bool calibrated) {
        auto* logits=scratch.data()+w;
        int first=0;
        for (int i=0;i<vocab;i++) {
            if (calibrated) logits[i]=clamp(rs(int(logits[i])*inv_temp,8),LOGIT);
            if (logits[i]>logits[first]) first=i;
        }
        int peak=logits[first];
        u64 sum=0;
        for (int i=0;i<vocab;i++) sum+=std::max(1,exp_neg(peak-logits[i],true));
        return {first,peak,UNIT/sum,UNIT%sum};
    }
    u64 numerator(Distribution dist, int target, bool track) {
        int mass=exp_neg(dist.peak-scratch[w+target],true);
        target_floors += (track && mass==0);
        return std::max(1,mass)*dist.scale + (target==dist.first ? dist.remainder : 0);
    }
    Probability step(int token, int target, std::ostream* trace) {
        check(target>0 && target<vocab, "invalid target");
        auto tickets=forward(token,trace);
        // The extra uncalibrated measurement is an offline diagnostic.
        auto plain=numerator(distribution(false),target,false);
        auto base=numerator(distribution(true),target,true);
        u64 hits=0;
        for (int t:tickets.tickets) hits+=t==target;
        return {plain,base,4*(256-tickets.mix)*base+tickets.mix*hits*UNIT};
    }

    int sample(int token, Rng& rng) {
        auto tickets=forward(token,nullptr);
        auto dist=distribution(true);
        auto choice=rng.next();
        auto draw=u64{rng.next()}<<20;
        draw |= rng.next()>>12;
        if (int(choice&255)<tickets.mix) return tickets.tickets[(choice>>8)&3];
        if (draw<dist.remainder) return dist.first;
        auto ticket=(draw-dist.remainder)/dist.scale;
        for (int i=0;i<vocab;i++) {
            u64 mass=std::max(1,exp_neg(dist.peak-scratch[w+i],true));
            if (ticket<mass) return i;
            ticket-=mass;
        }
        throw std::runtime_error("sample outside mass table");
    }
    void generate(uint32_t seed, int limit) {
        Rng rng(seed);
        int token=0;
        for (int i=0; i<limit; i++) {
            token=sample(token,rng);
            if (token==0) break;
            emit(std::cout,text.data()+offsets[token],offsets[token+1]-offsets[token]);
        }
    }

    void stats() const {
        for (auto v:clips) std::cout << v << ' ';
        std::cout << target_floors << '\n';
    }
};
} // namespace

int main(int argc, char** argv) try {
    if (argc==5 && std::string(argv[1])=="--sample") {
        std::ifstream rom(argv[2],std::ios::binary);
        Decoder net(rom);
        auto seed=std::stoull(argv[3]);
        int limit=std::stoi(argv[4]);
        check(seed<=UINT32_MAX && limit>=1 && limit<=1000000, "invalid seed or limit");
        net.generate(uint32_t(seed),limit);
        return 0;
    }
    check(argc==4 || argc==5, "usage: decoder ROM STORIES MASSES [TRACE] or decoder --sample ROM SEED LIMIT");
    std::ifstream rom(argv[1],std::ios::binary), stories(argv[2],std::ios::binary);
    std::ofstream masses(argv[3],std::ios::binary), trace;
    if (argc==5) trace.open(argv[4],std::ios::binary);
    Decoder net(rom);
    int count=0;
    while (stories.peek()!=EOF) {
        uint32_t n;
        read(stories,&n,1);
        check(n>1 && n<=1000000, "invalid sequence size");
        u16 token;
        read(stories,&token,1);
        check(token==0, "cold start requires BOS");
        net.reset();
        for (uint32_t i=1;i<n;i++) {
            u16 next;
            read(stories,&next,1);
            auto prob=net.step(token,next,(argc==5 && count==0)?&trace:nullptr);
            emit(masses,&prob,1);
            token=next;
        }
        count++;
    }
    check(count>0, "no stories");
    net.stats();
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
