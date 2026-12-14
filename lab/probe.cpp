#define NF_PROBE
// Project the integer coder's distribution to observed log-probability and
// maximum log-probability. The latter feature is available before the target.
#include "codec.cpp"

int main(int argc,char**argv) try {
    check(argc==4||argc==5,"usage: probe ROM TOKENS OUTPUT [FSM]");
    auto rom=load(argv[1]), src=load(argv[2]), side=argc==5 ? load(argv[4]):Bytes{};
    Predictor model(rom,side);
    std::span<const u8> in(src);
    std::ofstream out(argv[3],std::ios::binary);
    long double bits=0;
    int count=0;
    while(!in.empty()){
        auto n=take<uint32_t>(in);
        check(n>1 && n<1000000 && take<uint16_t>(in)==0,"bad prefix");
        model.reset();
        int token=0;
        for (unsigned t=1;t<n;t++){
            model.predict(token);
            auto &cdf=model.cdf;
            u64 top=0;
            for(unsigned i=1;i<cdf.size();i++) top=std::max(top,cdf[i]-cdf[i-1]);
            token=take<uint16_t>(in);
            check(token>0&&size_t(token)<model.logits.size(),"token");
            u64 mass=cdf[token+1]-cdf[token];
            double logp=std::log(double(mass)/TOTAL);
            bits-=logp/std::log(2.);
            float obs[2]={float(logp),float(std::log(double(top)/TOTAL))};
            emit(out,obs,2);
            count++;
        }
    }
    std::cout<<std::setprecision(17)<<count<<" "<<bits<<" ";
    model.net.stats();
    return 0;
} catch (const std::exception& ex) { std::cerr<<ex.what()<<std::endl;return 1; }
