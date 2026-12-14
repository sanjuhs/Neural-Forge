// Standalone bank128. No neural backbone, suffix copy or learned temperature.
// The fixed D82 image supplies only the shared exponent LUT and BPE byte table.
#include "fsm.hpp"
#include <bit>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <utility>

namespace {
using namespace std;
static_assert(endian::native == endian::little);
constexpr size_t vocab=2048;
constexpr uint64_t unit=uint64_t{1}<<52;
using Logits=array<int16_t,vocab>;
using Bytes=vector<uint8_t>;

void check(bool valid, const char* msg) {
    if (!valid) throw runtime_error(msg);
}
template<typename T> T get(istream& file) {
    T v;
    check(bool(file.read(reinterpret_cast<char*>(&v),sizeof v)), "short input");
    return v;
}
Bytes load(const char* path) {
    ifstream file(path,ios::binary);
    check(bool(file),"cannot open input");
    return Bytes(istreambuf_iterator<char>(file), {});
}
uint16_t word(const Bytes& data,size_t i) {
    return data.at(i) | (uint16_t(data.at(i+1))<<8);
}

struct Shared {
    array<uint16_t,128> lut;
    array<unsigned,vocab> bytes{}, chars{};
    explicit Shared(const Bytes& image) {
        auto n=word(image,26);
        check(word(image,0)==0x3146 && word(image,28)==vocab &&
              n>2*(vocab+1) && image.size()>=size_t(n)+32+256,"invalid shared ROM");
        auto base=image.size()-n;
        for (size_t i=0;i<lut.size();++i) lut[i]=word(image,base-32-256+2*i);
        check(lut[0]==32768 && *min_element(lut.begin(),lut.end())>0 &&
              *max_element(lut.begin(),lut.end())==32768,"invalid exponent table");
        auto data=base+2*(vocab+1);
        check(word(image,base)==0 && word(image,base+2)==0 &&
              word(image,base+2*vocab)+data==image.size(),"invalid BPE table");
        for (size_t t=1;t<vocab;++t) {
            size_t a=data+word(image,base+2*t), b=data+word(image,base+2*t+2);
            check(a<b && b<=image.size(),"invalid BPE offset");
            bytes[t]=b-a;
            // Count each UTF-8 code point on its leading byte, even across BPE splits.
            for (size_t j=a;j<b;++j) chars[t]+=(image[j]&192)!=128;
        }
    }

    // Same 1/128-octave table and 52-bit normalization as fixed/decoder.cpp.
    uint64_t exponential(int delta) const {
        unsigned u=(int64_t(delta)*47274+65536)>>17;
        auto shift=u>>7;
        if (shift>=32) return 0;
        uint64_t a=uint64_t(lut[u&127])<<15;
        return shift ? (a+(uint64_t(1)<<(shift-1)))>>shift : a;
    }
};

struct Score {
    int top;
    double observed, peak, bits;
    bool floored;
};
Score score(const Logits& logits, const Shared& shared, int target) {
    int top=int(max_element(logits.begin(),logits.end())-logits.begin());
    uint64_t sum=0;
    double fp=0;
    for (int16_t q : logits) {
        int gap=int(logits[top])-q;
        fp+=exp(-gap/512.);
        sum+=max<uint64_t>(1,shared.exponential(gap));
    }
    int gap=int(logits[top])-logits[target];
    uint64_t e=shared.exponential(gap);
    uint64_t numerator=max<uint64_t>(1,e)*(unit/sum)+(target==top ? unit%sum : 0);
    check(numerator>0 && numerator<=unit,"invalid mass");
    double peak=-log(fp);
    return {top, peak-gap/512., peak, 52-log2(double(numerator)), e==0};
}

struct Group {
    int n=0, hits=0;
    double bits=0, reset_bits=0;
    void add(int target, const Score& result, double reset) {
        ++n;
        hits+=result.top==target;
        bits+=result.bits;
        reset_bits+=reset;
    }
    void print() const {
        check(n>0,"empty development bucket");
        cout << "{\"targets\":" << n << ",\"top1_hits\":" << hits
             << ",\"bits_per_token\":" << bits/n
             << ",\"reset_every_token_bits_per_token\":" << reset_bits/n << "}";
    }
};
} // namespace

int main(int argc, char** argv) try {
    check(argc==5,"usage: bank SIDE.bin TOKENS.bin D82_FIXED.bin GPU_DEV.bin");
    auto image=load(argv[1]);
    nf::Fsm model(image), reset(image);
    check(model.vocab()==int(vocab) && model.lanes()==128,"need bank128 and 2048 tokens");
    Shared shared(load(argv[3]));
    ifstream in(argv[2],ios::binary), reference(argv[4],ios::binary);
    check(bool(in) && bool(reference),"missing tokens or reference");
    int stories=0, chars=0, bytes=0, floors=0;
    double gpu=0, fp=0, error=0, error_peak=0;
    Group all;
    array<Group,3> position;
    array<Group,2> seen_before;
    array<uint64_t,6> age_hist{};
    // The raw command of each lane stores the sign in bit 0 and the write
    // flag in bit 1. Track overwrite age for analysis outside the predictor.
    auto age_bucket=[](unsigned age) {
        return (age>0)+(age>2)+(age>8)+(age>32)+(age>144);
    };
    // For the ablation, a fully reset model depends on the latest ID alone.
    // Cache per-ID outputs on the host. This cache is outside the measured model.
    vector<Logits> isolated(vocab);
    array<bool,vocab> ready{};
    while (in.peek()!=EOF) {
        auto n=get<uint32_t>(in);
        int token=get<uint16_t>(in);
        check(token==0 && n>1 && n<=1000000, "invalid record");
        ++stories;
        model.reset();
        array<bool,vocab> seen{};
        array<unsigned,128> last{};
        for (unsigned t=1;t<n;++t) {
            Logits logits{};
            model.apply(token,logits.data());
            for (size_t lane=0;lane<last.size();++lane) {
                unsigned command=image[16+32*token+lane/4]>>(2*(lane%4));
                if (command&2) last[lane]=t;
                if (last[lane]) ++age_hist[age_bucket(t-last[lane])];
            }
            if (!ready[token]) {
                reset.reset();
                reset.apply(token,isolated[token].data());
                ready[token]=true;
            }
            seen[token]=true;
            int next=get<uint16_t>(in);
            check(next>0 && next<int(vocab),"invalid text ID");
            Score r=score(logits,shared,next);
            double ablated=score(isolated[token],shared,next).bits;
            double actual=get<float>(reference), peak=get<float>(reference);
            check(isfinite(actual) && isfinite(peak),"nonfinite GPU trace");
            error=max(error,abs(r.observed-actual));
            error_peak=max(error_peak,abs(r.peak-peak));
            gpu-=actual;
            fp-=r.observed;
            floors+=r.floored;
            chars+=shared.chars[next];
            bytes+=shared.bytes[next];
            all.add(next,r,ablated);
            position[(t>32)+(t>144)].add(next,r,ablated);
            seen_before[seen[next]].add(next,r,ablated);
            token=next;
        }
    }
    check(reference.peek()==EOF,"extra reference rows");
    check(stories==192 && all.n==40676 && chars==149864 && bytes==149912,
          "not the campaign development stream");
    const double bpc=gpu/log(2.)/chars, exact=fp/log(2.)/chars;
    check(abs(exact-bpc)<1e-6 && max(error,error_peak)<1e-4,"GPU parity failed");
    cout << setprecision(15)
         << "{\n  \"stories\":" << stories << ", \"targets\":" << all.n
         << ", \"chars\":" << chars << ", \"bytes\":" << bytes
         << ",\n  \"image_bytes\":" << image.size()
         << ",\n  \"gpu_bpc\":" << bpc << ", \"q9_softmax_bpc\":" << exact
         << ",\n  \"max_target_nats_error\":" << error << ", \"max_peak_nats_error\":" << error_peak
         << ",\n  \"integer_bpc\":" << all.bits/chars << ", \"integer_bpb\":" << all.bits/bytes
         << ", \"target_floors\":" << floors
         << ",\n  \"reset_every_token_bpc\":" << all.reset_bits/chars << ",\n  \"all\":";
    all.print();
    cout << ",\n  \"lane_age\":{";
    array<string,6> ages={"current","1_2","3_8","9_32","33_144","145_plus"};
    uint64_t unwritten=128ULL*all.n;
    for (size_t i=0;i<ages.size();++i) {
        cout << '"' << ages[i] << "\":" << age_hist[i] << ",";
        unwritten-=age_hist[i];
    }
    cout << "\"never_written\":" << unwritten << "}";
    cout << ",\n  \"positions_1_32\":"; position[0].print();
    cout << ",\n  \"positions_33_144\":"; position[1].print();
    cout << ",\n  \"positions_145_plus\":"; position[2].print();
    cout << ",\n  \"first_occurrence\":"; seen_before[0].print();
    cout << ",\n  \"repeat\":"; seen_before[1].print();
    cout << "\n}\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
