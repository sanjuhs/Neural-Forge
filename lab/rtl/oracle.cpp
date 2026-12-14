// Issue a complete pre-temperature Q9 logit vector per input to the C++ oracle.
#include "../faststate.hpp"
#include <array>
#include <bit>
#include <fstream>
#include <iostream>
#include <iterator>

int main(int argc, char** argv) try {
    static_assert(std::endian::native == std::endian::little);
    if (argc!=2) throw std::invalid_argument("usage: oracle side.bin");
    std::ifstream input(argv[1],std::ios::binary);
    std::vector<uint8_t> rom(std::istreambuf_iterator<char>(input),{});
    nf::FastState f(rom);
    if (f.vocab()!=2048) throw std::invalid_argument("need 2048 entries");
    std::array<int16_t,2048> logits;
    uint16_t token;
    while (std::cin.peek()!=EOF) {
        if (!std::cin.read(reinterpret_cast<char*>(&token),2) ||
            !std::cin.read(reinterpret_cast<char*>(logits.data()),4096))
            throw std::runtime_error("truncated vector");
        f.apply(token,logits.data());
        if (!std::cout.write(reinterpret_cast<char*>(logits.data()),4096))
            throw std::runtime_error("oracle output error");
    }
    return 0;
} catch(const std::exception& ex) {
    std::cerr<<ex.what()<<'\n';
    return 1;
}
