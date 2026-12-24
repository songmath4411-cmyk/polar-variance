// C++17. Independent exact counter for each sampled unit upper triangular T.
// All indices here are zero-based. No weight-distribution formula is used.
#include <algorithm>
#include <array>
#include <bitset>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
using namespace std;

template<int N> struct Counter {
    using Bits = bitset<N>;
    array<Bits,N> row{};
    Bits info;
    int d=N;
    // Cost difference (minimum cost at 1 minus that at 0) for each child.
    // Store a polar tree in a heap with root 1 and leaves N,...,2N-1.
    short cost[2*N][N]{};
    unsigned char word[2*N][N]{};

    Counter(bool pw) {
        vector<pair<double,int>> scores;
        for(int i=0;i<N;++i) {
            double score=0;
            for(int k=0;(1<<k)<N;++k)
                if(i&(1<<k)) score+=pw ? exp2(k/4.0) : 1.0;
            scores.emplace_back(score,i);
            cost[1][i]=1;
        }
        sort(scores.rbegin(),scores.rend());
        if(scores[N/2-1].first==scores[N/2].first) throw logic_error("ambiguous set");
        for(int t=0;t<N/2;++t) info.set(scores[t].second);
        for(int i=0;i<N;++i)
            if(info[i]) d=min(d,1<<__builtin_popcount(i));
    }

    void draw(mt19937_64 &rng) {
        for(int i=0;i<N;++i) if(info[i]) {
            // Only information rows matter. The diagonal is implicit.
            Bits r;
            for(int k=0;k<N;k+=64) r |= Bits(rng())<<k;
            row[i]=r & (~Bits()<<(i+1));
        }
    }

    long long visit(int i,int metric,Bits pending) {
        if(i==N) return metric==d;
        int len=i ? (i&-i) : N;
        int node=(N+i)/len;
        if(i) {
            // Right child. The left sibling's word is already determined.
            auto *p=cost[node/2];
            for(int k=0;k<len;++k)
                cost[node][k]=p[k+len]+(word[node-1][k] ? -p[k] : p[k]);
        }
        while(len>1) {
            auto *p=cost[node];
            len/=2;
            node*=2;
            for(int k=0;k<len;++k) {
                int a=p[k], b=p[k+len];
                cost[node][k]=((a<0)^(b<0) ? -1 : 1)*min(abs(a),abs(b));
            }
        }
        int delta=cost[node][0];
        long long total=0;
        for(int u=0;u<=int(info[i]);++u) {
            int bit=pending[i]^u;
            int next=metric+max(0,bit ? delta : -delta);
            if(next>d) continue; // lower bound over all unrestricted suffixes
            int a=node, w=1;
            word[a][0]=bit;
            while(a&1) {
                for(int k=0;k<w;++k) {
                    word[a/2][k]=word[a-1][k]^word[a][k];
                    word[a/2][k+w]=word[a][k];
                }
                a/=2;
                w*=2;
            }
            total+=visit(i+1,next,u ? pending^row[i] : pending);
        }
        return total;
    }

    long long full() const {
        // Direct encoding for N<=32, used only to test the pruning search.
        vector<Bits> words(1);
        for(int i=0;i<N;++i) if(info[i]) {
            Bits y=row[i]; y.set(i);
            for(int k=1;k<N;k*=2)
                for(int j=0;j<N;++j) if(!(j&k)) y[j]=y[j]^y[j+k];
            int size=words.size();
            for(int t=0;t<size;++t) words.push_back(words[t]^y);
        }
        return count_if(words.begin(),words.end(),[&](Bits y){return int(y.count())==d;});
    }
};

template<int N> void run(bool pw,int trials,uint64_t seed) {
    static Counter<N> counter(pw);
    mt19937_64 rng(seed);
    for(int t=1;t<=trials;++t) {
        counter.draw(rng);
        auto count=counter.visit(0,0,{});
        if(N<=32 && count!=counter.full()) throw logic_error("full enumeration disagrees");
        cout<<(pw?"PW":"RM")<<','<<N<<','<<N/2<<','<<counter.d<<','<<seed<<','<<t<<','<<count<<'\n';
    }
}

// Independent full weight spectrum at length 32. Enumerate messages in
// Gray order so that a single generator row changes at each step.
void spectrum32(bool pw,int trials,uint64_t seed) {
    Counter<32> counter(pw);
    mt19937_64 rng(seed);
    cout<<"family,N,K,seed,trial";
    for(int d=0;d<=32;++d) cout<<",w"<<d;
    cout<<'\n';
    for(int t=1;t<=trials;++t) {
        counter.draw(rng);
        array<uint32_t,16> gen{};
        int r=0;
        for(int i=0;i<32;++i) if(counter.info[i]) {
            uint32_t v=uint32_t(counter.row[i].to_ulong()) | (uint32_t(1)<<i);
            // F^{tensor 5} has entry (a,b)=1 exactly when b is a submask of a.
            for(int a=0;a<32;++a) if((v>>a)&1u) {
                for(int b=a;;b=(b-1)&a) {
                    gen[r]^=uint32_t(1)<<b;
                    if(!b) break;
                }
            }
            ++r;
        }
        array<int,33> freq{};
        freq[0]=1;
        uint32_t x=0;
        for(unsigned tcode=1;tcode<(1u<<16);++tcode) {
            x^=gen[__builtin_ctz(tcode)];
            ++freq[__builtin_popcount(x)];
        }
        if(freq[counter.d]!=counter.visit(0,0,{})) throw logic_error("minimum count disagrees");
        cout<<(pw?"PW":"RM")<<",32,16,"<<seed<<','<<t;
        for(int v:freq) cout<<','<<v;
        cout<<'\n';
    }
}

int main(int argc,char** argv) {
    if(argc!=5) throw invalid_argument("usage: count_min RM|PW 32|128|512|full32 trials seed");
    bool pw=string(argv[1])=="PW";
    if(!pw && string(argv[1])!="RM") throw invalid_argument("construction");
    int trials=stoi(argv[3]);
    uint64_t seed=stoull(argv[4]);
    if(string(argv[2])=="full32") {
        spectrum32(pw,trials,seed);
        return 0;
    }
    cout<<"family,N,K,d,seed,trial,count\n";
    switch(stoi(argv[2])) {
    case 32: run<32>(pw,trials,seed);break;
    case 128: run<128>(pw,trials,seed);break;
    case 512: run<512>(pw,trials,seed);break;
    default: throw invalid_argument("unsupported length");
    }
}
