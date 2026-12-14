#define NF_PROBE
#include "codec.cpp"

// Host demo. The categorical probabilities are exactly the arithmetic coder's.
// A single 62-bit interval draw consumes a different PRNG stream from D82.
int main(int argc, char** argv) try {
    check(argc == 4 || argc == 5,"usage: sample ROM SEED LIMIT [SIDE]");
    auto image=load(argv[1]), side=argc==5 ? load(argv[4]) : Bytes{};
    auto seed=std::stoull(argv[2]);
    auto limit=std::stoi(argv[3]);
    check(seed<=UINT32_MAX && limit>=1 && limit<=1000000,"seed or limit out of range");
    Predictor model(image, side);
    u16 header[16];
    std::memcpy(header,image.data(),sizeof(header));
    auto n=header[13],vocab=header[14];
    check(image.size()>=n && n>2*(vocab+1),"bad text decoder");
    std::vector<u16> ends(vocab+1);
    auto pieces=image.data()+image.size()-n;
    std::memcpy(ends.data(),pieces,2*(vocab+1));
    auto text=pieces+2*(vocab+1);
    static_assert(TOTAL==(u64{1}<<62));
    model.reset();
    Rng rng(seed);
    int token=0;
    for (int i=0;i<limit;++i) {
        model.predict(token);
        u64 draw=u64{rng.next()}<<30;
        draw|=(rng.next()>>2);
        auto it=std::upper_bound(model.cdf.begin(),model.cdf.end(),draw);
        token=int(it-model.cdf.begin())-1;
        if (token==0) break;
        check(token>0 && token<vocab,"draw outside alphabet");
        emit(std::cout,text+ends[token],ends[token+1]-ends[token]);
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr<<e.what()<<std::endl;
    return 1;
}
