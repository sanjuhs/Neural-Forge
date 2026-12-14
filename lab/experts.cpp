// Host measurement. Outputs log probability of the observed token and log peak
// in source order. Predictions are normalized before the target is supplied.
#include "stat.hpp"
#include "phrase.hpp"
#include "symbolic.hpp"
#include <cmath>
#include <iostream>
#include <numeric>
#include <fstream>

using namespace lab;
static void check(bool ok,const std::string& msg) {if(!ok) throw std::runtime_error(msg);}
template<class T> T take(std::istream& f) {
    T x;
    check(bool(f.read(reinterpret_cast<char*>(&x),sizeof x)),"truncated input");
    return x;
}
int main(int argc,char** argv) try {
    check(argc==6,"usage: experts tokens.bin decoder.bin prior.bin phrase_folder output_folder");
    std::ifstream decoder(argv[2],std::ios::binary), counts(argv[3],std::ios::binary);
    std::vector<std::string> pieces;
    std::array<unsigned,2049> offsets;
    for(auto &v:offsets) v=take<uint16_t>(decoder);
    Dist prior{};
    for(unsigned i=0;i<2048;i++){
        auto n=offsets[i+1]-offsets[i];
        check(n<=32,"decoder length");
        std::string s(n,' ');
        check(bool(decoder.read(s.data(),n)),"short decoder");
        pieces.push_back(s);
        prior[i]=take<uint16_t>(counts);
        check(prior[i]>0,"zero prior");
    }
    double sum=std::accumulate(prior.begin(),prior.end(),0.);
    for(auto& x:prior)x/=sum;
    auto measure=[&](std::string name,std::unique_ptr<Predictor> p,Cost c) {
        std::ifstream f(argv[1],std::ios::binary);
        std::ofstream out(std::string(argv[5])+"/"+name+".bin",std::ios::binary);
        check(bool(f)&&bool(out),"cannot open input or output");
        int total=0;
        while(f.peek()!=EOF) {
            unsigned n=take<uint32_t>(f);
            check(n>1 && n<=1000000,"bad length");
            if(p) p->reset();
            int token=take<uint16_t>(f);
            check(token==0,"missing BOS");
            for(unsigned j=1;j<n;j++) {
                Dist pred;
                if(p) {p->observe(token);p->predict(pred);} else pred=prior;
                double mass=0,peak=0;
                for(double x:pred) {
                    if(!(x>0))throw std::runtime_error("bad probability");
                    mass+=x;peak=std::max(x,peak);
                }
                check(std::abs(mass-1)<1e-8,"normalization "+name);
                token=take<uint16_t>(f);
                check(token>0 && token<2048,"token");
                float obs[2]={float(std::log(pred[token])),float(std::log(peak))};
                out.write(reinterpret_cast<char*>(obs),sizeof obs);
                total++;
            }
        }
        check(total>0&&bool(out),"missing evidence");
        std::cout<<name<<'\t'<<total<<'\t'<<c.rom_bytes<<'\t'<<c.sram_bytes<<'\t'<<c.cycles<<'\t'<<c.assumptions<<std::endl;
    };
    measure("prior",nullptr,Cost{0,0,12288,"Unigram only"});
    for(auto& name:stat_names()) measure(name,make_stat(name,prior),stat_cost(name));
    for(auto& name:symbolic_names()) measure(name,make_symbolic(name,prior,pieces),symbolic_cost(name));
    for(auto& name:phrase_names()) measure(name,make_phrase(name,prior,argv[4]),phrase_cost(name));
    return 0;
} catch(const std::exception &e) {std::cerr<<e.what()<<std::endl; return 1;}
