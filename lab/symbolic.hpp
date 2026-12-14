#pragma once

#include "base.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <stdexcept>
#include <string_view>

namespace lab {
namespace symbolic_detail {

// The host works in probabilities. The proposed datapath keeps a short list
// of token / weight pairs and streams the prior through the shared output.
class Tickets {
    struct Vote { std::uint16_t id, weight; };
    std::array<Vote,96> votes;
    unsigned n = 0, sum = 0;
public:
    void add(int token, int weight) {
        if (!token || !weight) return;
        if (n == votes.size()) throw std::logic_error("symbolic vote capacity");
        votes[n++] = Vote{std::uint16_t(token), std::uint16_t(weight)};
        sum += weight;
    }
    void finish(Dist &out, const Dist &prior, unsigned mass256) const {
        const double mass = sum ? double(mass256) / 256 : 0;
        const double scale = sum ? mass / sum : 0;
        for (unsigned i=0; i<out.size(); ++i) out[i] = (1 - mass) * prior[i];
        for (unsigned i=0; i<n; ++i) out[votes[i].id] += votes[i].weight * scale;
    }
};

inline Dist normalized(Dist prior) {
    double total = 0;
    for (double &p : prior) {
        if (!std::isfinite(p) || p < 0) throw std::invalid_argument("invalid prior");
        p = std::max(p, 1e-12);
        total += p;
    }
    for (double &p : prior) p /= total;
    return prior;
}

// P7. A small transducer proposes bindings only from *observed* words.
// One byte per BPE token, generated once from the token-to-byte dictionary.
// Bits 0..6 hold a cue. Bit 7 marks a bare name available after a newline.
enum Cue : unsigned char {
    Other, Start, Boundary, Newline, Name, Continuation, NameIntro,
    Article, Possessive, Male, Female, Neutral, MaleNoun, FemaleNoun,
    Possession, Transfer, To, And, With, Color, Modifier, Content, Vocative
};

inline bool in(std::string_view s, std::initializer_list<std::string_view> words) {
    return std::find(words.begin(), words.end(), s) != words.end();
}

inline unsigned char classify(std::string_view s) {
    if (s.empty()) return Other;
    if (s.find('\n') != s.npos) return Newline;
    if (s.find_first_of(".?!") != s.npos) return Boundary;
    if (s == "," || s == " \"") return Vocative;
    const bool spaced = s[0]==' ';
    if (spaced) s.remove_prefix(1);
    if (s.empty()) return Other;
    if (in(s, {"he","He","him"})) return Male;
    if (in(s, {"she","She"})) return Female;
    if (in(s, {"it","It"})) return Neutral;
    if (in(s, {"The","the","a","A","an","another"})) return Article;
    if (in(s, {"his","His","her","Her","their","my","your","its"})) return Possessive;
    if (in(s, {"and","And"})) return And;
    if (s=="with") return With;
    if (s=="to") return To;
    if (in(s, {"named","called"})) return NameIntro;
    if (in(s, {"boy","man","dad","Dad","brother"})) return MaleNoun;
    if (in(s, {"girl","mom","Mom","mother","sister","Mommy","woman"})) return FemaleNoun;
    if (in(s, {"has","have","had","found","got","took","picked","bought","loved","lost","held"}))
        return Possession;
    if (in(s, {"gave","give","shared","share","showed"})) return Transfer;
    if (in(s, {"red","green","blue","yellow","white","purple","pink","black","brown","orange"}))
        return Color;
    if (in(s, {"little","big","small","beautiful","new","old","good","favorite","shiny",
               "very","pretty","tiny","happy","funny","kind","nice","magic","soft","special"}))
        return Modifier;
    if (s[0]>='A' && s[0]<='Z') {
        if (in(s, {"Once","One","On","Then","When","But","We","They","That","This",
                   "I","You","All","As","At","Can","Do","If","So","Now","After","In","Wh",
                   "Every","What","From","Suddenly","Everyone","There","Maybe","Let","To",
                   "Th","No","Yes","Hi","Thank","Just","Look","Oh","Wow","Why","Okay",
                   "Good","Please","While","Inside","Finally","Hello","Soon","Don","OK"})) return Other;
        return Name | (spaced ? 0 : 128);
    }
    if (!(s[0]>='a' && s[0]<='z')) return Other;
    if (!spaced) return Continuation;
    if (in(s, {"was","is","were","are","said","asked","could","went","did","be","but","they",
               "you","for","in","of","on","by","that","we","when","as","so","at","all","from",
               "not","will","can","what","saw","out","up","down","one","day","too"})) return Other;
    return Content;
}

class Entity final : public Predictor {
    using Id = std::uint16_t;
    struct Alias { Id bare, spaced; };
    struct Person {
        Id key=0, partner=0;
        Id suffix[3]{};
        unsigned char gender=0;
    };
    struct Item {
        Id key=0, owner=0, color=0;
    };
    std::array<unsigned char,2048> tags{};
    std::array<Alias,96> aliases{};
    unsigned n_alias=0;
    // Entries are ordered by most recent use. Relations store token IDs
    // directly, so moving a slot does not change the relation's referent.
    struct State {
        std::array<Person,16> people{};
        std::array<Item,24> items{};
        Id actor=0, last_name=0, last_verb_actor=0, partner_of=0;
        Id male=0, female=0, color=0, gift=0, last_item=0;
        int noun_ttl=0, owner_ttl=0, gift_ttl=0, bind_ttl=0;
        int pending_gender=0, suffix_idx=-1;
        bool recipient=false;
        Cue prev=Start;
    } st;
    bool relations;
    Dist prior;

    Id canonical(Id token) const {
        if (!(tags[token] & 128)) return token;
        for (unsigned i=0; i<n_alias; ++i)
            if (token==aliases[i].bare) return aliases[i].spaced;
        return token;
    }
    Id emitted(Id key) const {
        if (st.prev==Newline || st.prev==Start) {
            for (unsigned i=0; i<n_alias; ++i)
                if (key==aliases[i].spaced) return aliases[i].bare;
        }
        return key;
    }
    template<class Slot, std::size_t N>
    static Slot &touch(std::array<Slot,N>& a, Id token) {
        std::size_t i=0;
        while (i<N && a[i].key!=token) ++i;
        Slot saved = i<N ? a[i] : Slot{};
        saved.key=token;
        for (i=std::min(N-1,i); i>0; --i) a[i]=a[i-1];
        return a[0]=saved;
    }
    void mention(Id token) {
        const Id key = canonical(token);
        auto &p=touch(st.people,key);
        st.last_name=key;
        st.suffix_idx=0;
        if (st.bind_ttl && st.pending_gender) p.gender=st.pending_gender;
        if (p.gender==Male) st.male=key;
        if (p.gender==Female) st.female=key;
        st.pending_gender=st.bind_ttl=0;
        if (st.prev==And && st.partner_of && key!=st.partner_of) {
            p.partner=st.partner_of;
            for (auto &person:st.people)
                if (person.key==st.partner_of) person.partner=key;
        }
        if (st.gift_ttl && st.recipient && st.gift) {
            for (auto &item:st.items)
                if (item.key==st.gift) item.owner=key;
            st.gift_ttl=0;
        }
        st.actor=key;
    }

public:
    Entity(const Dist &base, const std::vector<std::string> &pieces, bool roles)
        : relations(roles), prior(normalized(base)) {
        if (pieces.size()!=tags.size()) throw std::invalid_argument("expected 2048 BPE pieces");
        for (std::size_t i=1; i<pieces.size(); ++i) {
            tags[i] = classify(pieces[i]);
            if ((tags[i]&128) && n_alias<aliases.size()) {
                auto it=std::find(pieces.begin(),pieces.end()," "+pieces[i]);
                if (it!=pieces.end()) aliases[n_alias++]={Id(i),Id(it-pieces.begin())};
            }
        }
    }
    void reset() override { st = State{}; }
    void observe(int token) override {
        if (token==0) { reset(); return; }
        Cue c=Cue(tags.at(token)&127);
        for (int *ttl:{&st.noun_ttl,&st.owner_ttl,&st.gift_ttl,&st.bind_ttl})
            if (*ttl>0) --*ttl;
        if (c==Continuation && st.suffix_idx>=0 && st.suffix_idx<3) {
            auto &p=st.people[0];
            if (p.suffix[st.suffix_idx]!=token) {
                for (int j=st.suffix_idx+1; j<3; ++j) p.suffix[j]=0;
                p.suffix[st.suffix_idx]=Id(token);
            }
            ++st.suffix_idx;
        } else {
            if (st.suffix_idx>=0 && st.suffix_idx<3) st.people[0].suffix[st.suffix_idx]=0;
            st.suffix_idx=-1;
        }
        switch (c) {
        case Name: mention(Id(token)); break;
        case MaleNoun: case FemaleNoun:
            st.pending_gender = c==MaleNoun ? Male : Female;
            st.bind_ttl=4; st.noun_ttl=0; break;
        case Male: if (st.male) st.actor=st.male; break;
        case Female: if (st.female) st.actor=st.female; break;
        case And: st.partner_of=st.last_name; break;
        case Possession:
            st.last_verb_actor=st.actor; st.owner_ttl=5; st.noun_ttl=3; st.color=0; break;
        case Transfer:
            st.gift_ttl=8; st.gift=st.last_item; st.recipient=false; st.noun_ttl=3; st.color=0;
            st.owner_ttl=0; break;
        case Article: case Possessive: st.noun_ttl=4; st.color=0; break;
        case To: case With: st.recipient=st.gift_ttl>0; st.noun_ttl=0; break;
        case Color: st.color=Id(token); st.noun_ttl=3; break;
        case Content:
            if (st.noun_ttl) {
                auto &i=touch(st.items, Id(token));
                if (st.color) i.color=st.color;
                if (st.owner_ttl) i.owner=st.last_verb_actor;
                if (st.gift_ttl) st.gift=Id(token);
                st.last_item=Id(token);
                st.noun_ttl=st.owner_ttl=0; st.color=0;
            }
            break;
        case Newline: case Boundary:
            st.noun_ttl=st.owner_ttl=st.gift_ttl=st.bind_ttl=0;
            st.color=st.gift=0; st.recipient=false; break;
        default: break;
        }
        st.prev=c;
    }
    void predict(Dist &out) override {
        Tickets votes;
        int mass=0;
        if (st.suffix_idx>=0 && st.suffix_idx<3 && st.people[0].suffix[st.suffix_idx]) {
            votes.add(st.people[0].suffix[st.suffix_idx],1);
            mass=208;
        } else if (relations && st.noun_ttl && (st.prev==Article || st.prev==Color ||
                   st.prev==Possessive || st.prev==Modifier)) {
            int rank=0;
            for (auto &item:st.items) {
                if (!item.key) break;
                const bool owned=st.actor && item.owner==st.actor;
                const bool matching=st.color && item.color==st.color;
                int weight = (rank<2 ? 5 : 1) + 15*owned + 80*matching;
                votes.add(item.key,weight);
                if (item.color && !st.color) votes.add(item.color,weight/2);
                ++rank;
                mass=std::max(mass,matching ? 168 : owned ? 92 : 48);
            }
        } else if (st.prev==Start || st.prev==Newline || st.prev==Boundary ||
                   st.prev==And || st.prev==With || st.prev==To || st.prev==Vocative) {
            int rank=0;
            for (auto &p:st.people) {
                if (!p.key) break;
                int w=rank==0 ? 12 : rank==1 ? 8 : 2;
                if (relations && st.prev==And && st.partner_of && p.partner==st.partner_of) {
                    w+=72; mass=164;
                }
                if ((st.prev==And || st.prev==With || st.prev==To) && p.key==st.actor) w=1;
                votes.add(emitted(p.key),w);
                ++rank;
            }
            mass=std::max(mass,st.prev==Boundary || st.prev==Newline ? 72 :
                          st.prev==And ? 38 : 20);
        }
        votes.finish(out,prior,mass);
    }
};

// P9. A fixed ring binds a bipolar context hypervector to each observed
// successor. Probes compare keys using XOR + population count. A position
// permutation keeps the same token at different lags distinguishable.
template<int D,int N>
class Hyper final : public Predictor {
    using Id=std::uint16_t;
    using Key=std::array<std::uint32_t,D/32>;
    struct Slot { Key key; Id value; };
    std::array<Slot,N> memory{};
    std::array<Key,4> history{};
    Key query{};
    int size=0, write=0;
    bool live=false;
    Dist prior;
    static std::uint32_t scramble(std::uint32_t x) {
        // Unsigned wraparound. No stored embedding table.
        for (int j=0; j<3; ++j) {
            x ^= x<<13;
            x ^= x>>17;
            x ^= x<<5;
            x += 0x9e3779b9u;
        }
        return x;
    }
    static Key fingerprint(int token) {
        Key key;
        std::uint32_t x=std::uint32_t(token)+0xcafed00du;
        for (auto &v : key) v=x=scramble(x);
        return key;
    }
    static std::uint32_t majority(std::uint32_t a,std::uint32_t b,std::uint32_t c) {
        return (a&b) | ((a|b)&c);
    }
    void update(int token) {
        for (int j=3; j>0; --j) history[j]=history[j-1];
        history[0]=fingerprint(token);
        // One quarter of lanes directly encode the most recent token. The
        // remaining lanes bundle three roles each via bit-wise majority vote.
        for (int j=0; j<D/32; ++j) {
            auto a=history[0][j], b=std::rotl(history[1][j],7);
            auto c=std::rotl(history[2][j],13), d=std::rotl(history[3][j],19);
            switch(j%4) {
                case 0: query[j]=a; break;
                case 1: query[j]=majority(a,b,c); break;
                case 2: query[j]=majority(a,b,d); break;
                case 3: query[j]=majority(a,b,c^d); break;
            }
        }
    }
public:
    explicit Hyper(const Dist &base): prior(normalized(base)) { reset(); }
    void reset() override {
        size=write=0; live=false;
        history.fill(fingerprint(0));
        query={};
    }
    void observe(int token) override {
        if (token==0) reset();
        if (live) {
            memory[write]={query,Id(token)};
            write=(write+1)%N; size=std::min(N,size+1);
        }
        update(token);
        live=true;
    }
    void predict(Dist &out) override {
        struct Neighbor {int gap=D, token=0;};
        std::array<Neighbor,4> best{};
        for (int j=0; j<size; ++j) {
            int address=write-1-j;
            const auto &slot=memory[address<0 ? address+N : address];
            int gap=0;
            for (int k=0; k<D/32; ++k) gap+=std::popcount(query[k]^slot.key[k]);
            Neighbor v{gap,slot.value};
            for (auto &n:best) if (v.gap<n.gap) std::swap(n,v);
        }
        Tickets votes;
        const int d=best.front().gap*128/D;
        for (auto &n:best) {
            const int penalty=((n.gap-best.front().gap)*32)/D;
            if (n.gap<D && penalty<=6) votes.add(n.token,64>>penalty);
        }
        votes.finish(out,prior,d==0 ? 190 : d<=14 ? 120 : d<=24 ? 70 :
                              d<=32 ? 44 : d<=38 ? 25 : d<=43 ? 10 : 0);
    }
};
} // namespace symbolic_detail

inline std::vector<std::string> symbolic_names() {
    return {"entity","roles","hdc128","hdc256"};
}
inline std::unique_ptr<Predictor> make_symbolic(const std::string &name, const Dist& prior,
                                               const std::vector<std::string>& pieces) {
    if (name=="entity" || name=="roles")
        return std::make_unique<symbolic_detail::Entity>(prior,pieces,name=="roles");
    if (name=="hdc128") return std::make_unique<symbolic_detail::Hyper<128,224>>(prior);
    if (name=="hdc256") return std::make_unique<symbolic_detail::Hyper<256,144>>(prior);
    throw std::invalid_argument("unknown symbolic predictor");
}
inline Cost symbolic_cost(const std::string& name) {
    if (name=="entity" || name=="roles")
        return {2560,1024,24000,
            "2048 lexical tags + 96 alias pairs + constants. 16 names, 24 items, 96 votes. "
            "Serial x32 prior, lexical and alias scans, sparse normalization, shared output."};
    if (name=="hdc128" || name=="hdc256")
        return {128, name=="hdc128" ? 4864 : 6016, 24000,
            "Packed key/value ring, four lag registers and four nearest neighbors. "
            "Serial x32 reads, pipelined XOR/popcount, shared output. No embedding ROM."};
    throw std::invalid_argument("unknown symbolic predictor");
}
} // namespace lab
