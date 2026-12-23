// Offline deterministic magic-multiplier generator for src/bitboard.rs.
// Build manually: g++ -O3 -std=c++17 scripts/generate_magics.cpp -o /tmp/generate-magics
// Run manually: /tmp/generate-magics > magic-multipliers.txt
// This program is not part of the engine build and is never run at startup.
#include <array>
#include <cstdint>
#include <cstdio>
#include <vector>
#include <chrono>
#include <algorithm>
using U64=uint64_t;
static inline U64 rng_next(U64 &s){ s^=s>>12; s^=s<<25; s^=s>>27; return s*0x2545F4914F6CDD1DULL; }
static inline U64 sparse(U64 &s){ const U64 a=rng_next(s); const U64 b=rng_next(s); const U64 c=rng_next(s); return a&b&c; }
struct D{int r,f;};
U64 mask_for(int sq,bool rook){int r=sq/8,f=sq%8;U64 m=0;
 if(rook){for(int rr=r+1;rr<7;rr++)m|=1ULL<<(rr*8+f);for(int rr=1;rr<r;rr++)m|=1ULL<<(rr*8+f);for(int ff=f+1;ff<7;ff++)m|=1ULL<<(r*8+ff);for(int ff=1;ff<f;ff++)m|=1ULL<<(r*8+ff);}
 else {int drs[4]={1,1,-1,-1}, dfs[4]={1,-1,1,-1};for(int d=0;d<4;d++){int nr=r+drs[d],nf=f+dfs[d];while(nr>0&&nr<7&&nf>0&&nf<7){m|=1ULL<<(nr*8+nf);nr+=drs[d];nf+=dfs[d];}}} return m;}
U64 attacks(int sq,U64 occ,bool rook){int r=sq/8,f=sq%8;U64 a=0;int drs[4],dfs[4]; if(rook){int x[4]={1,-1,0,0},y[4]={0,0,1,-1};std::copy(x,x+4,drs);std::copy(y,y+4,dfs);}else{int x[4]={1,1,-1,-1},y[4]={1,-1,1,-1};std::copy(x,x+4,drs);std::copy(y,y+4,dfs);}for(int d=0;d<4;d++){int nr=r+drs[d],nf=f+dfs[d];while(nr>=0&&nr<8&&nf>=0&&nf<8){U64 b=1ULL<<(nr*8+nf);a|=b;if(occ&b)break;nr+=drs[d];nf+=dfs[d];}}return a;}
int main(){U64 seed=0x9E3779B97F4A7C15ULL;std::array<U64,64> rook{},bishop{};
 for(int typ=0;typ<2;typ++){bool isrook=typ==0;for(int sq=0;sq<64;sq++){U64 mask=mask_for(sq,isrook);int bits=__builtin_popcountll(mask);int size=1<<bits;int shift=64-bits;std::vector<U64> occ(size),atk(size);U64 sub=0;for(int i=0;i<size;i++){occ[i]=sub;atk[i]=attacks(sq,sub,isrook);sub=(sub-mask)&mask;}
 std::vector<U64> used(size);std::vector<uint32_t> epoch(size,0);uint32_t cur=0;uint64_t tries=0;U64 magic;
 for(;;){magic=sparse(seed);tries++;if(bits>=10&&__builtin_popcountll((mask*magic)&0xFF00000000000000ULL)<6)continue;cur++;if(cur==0){std::fill(epoch.begin(),epoch.end(),0);cur=1;}bool ok=true;for(int i=0;i<size;i++){size_t idx=(occ[i]*magic)>>shift;if(epoch[idx]!=cur){epoch[idx]=cur;used[idx]=atk[i];}else if(used[idx]!=atk[i]){ok=false;break;}}if(ok)break;}
 (isrook?rook:bishop)[sq]=magic;printf("%s %2d 0x%016llX tries=%llu bits=%d\n",isrook?"rook":"bishop",sq,(unsigned long long)magic,(unsigned long long)tries,bits);fflush(stdout);
 }}
 puts("ROOK");for(auto x:rook)printf("0x%016llX,\n",(unsigned long long)x);puts("BISHOP");for(auto x:bishop)printf("0x%016llX,\n",(unsigned long long)x);
}
