// Appendix C. Probabilities fluctuate together for a full counting window.
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>
using namespace std;
using Vec = array<double,4>;
using Pair = array<double,2>;
using U64 = uint64_t;

struct Noise {
    double a, b, s;
    Noise(double rho, bool opposite) {
        // The normal CDF maps a Gaussian pair to uniforms with Pearson
        // correlation (6/pi)*asin(r/2). Invert it before mixing the normals.
        double r=2*sin(acos(-1.)*rho/6);
        assert(r > -1./3 && r < 1.);
        a=sqrt(1-r);
        b=(sqrt(1+3*r)-a)/4;
        s=opposite ? -1 : 1;
    }
    Vec operator()(const Vec& u) const {
        double v=b*(u[0]+u[1]+s*(u[2]+u[3]));
        Vec z={a*u[0]+v,a*u[1]+v,a*u[2]+s*v,a*u[3]+s*v};
        for(auto& t:z) t=sqrt(3.)*erf(t/sqrt(2.));
        return z; // Uniform on [-sqrt(3),sqrt(3)], SD 1.
    }
};

struct State {
    double t=0,w=0,force=0;
    array<int,4> ready{};
    int fail=0;
};
struct Candidate { int bin, neuron; double u; };

static U64 mix(U64 u) {
    u=(u+1)*0x9e3779b97f4a7c15ULL;
    u=(u^(u>>30))*0xbf58476d1ce4e5b9ULL;
    u=(u^(u>>27))*0x94d049bb133111ebULL;
    return u^(u>>31);
}

// Independent calibration sample, unaffected by survival selection.
void check_noise(const vector<Noise>& transforms) {
    mt19937_64 rng(391121);
    normal_distribution<double> normal;
    constexpr int n=1000000;
    for(auto& transform:transforms) {
        Vec sum{};
        array<Vec,4> products{};
        for(int t=0;t<n;++t) {
            Vec raw{};
            for(auto& u:raw) u=normal(rng);
            Vec z=transform(raw);
            for(int i=0;i<4;++i) {
                sum[i]+=z[i];
                for(int j=0;j<=i;++j) products[i][j]+=z[i]*z[j];
            }
        }
        for(int i=0;i<4;++i) printf("%.10g ",sum[i]/n);
        for(int i=0;i<4;++i) for(int j=0;j<=i;++j)
            printf("%.10g ",products[i][j]/n-(sum[i]/n)*(sum[j]/n));
        printf("\n");
    }
}

int main() {
    int startTrial,n,nstarts,steps,bins,gap,grid,ncorr,ncv;
    double h,limit,mass,mp,length,gravity,kp,scale;
    if(scanf("%d%d%d%d%d%d%d%d%d",&startTrial,&n,&nstarts,&steps,&bins,&gap,
             &grid,&ncorr,&ncv)!=9) return 1;
    if(scanf("%lf%lf%lf%lf%lf%lf%lf%lf",
            &h,&limit,&mass,&mp,&length,&gravity,&kp,&scale)!=8) return 2;
    assert(bins==200 && gap==4 && steps==300 && ncorr==9);
    vector<Pair> starts(nstarts);
    for(auto& t:starts) if(scanf("%lf%lf",&t[0],&t[1])!=2) return 3;
    vector<Noise> noise;
    for(int i=0;i<ncorr;++i) {
        double rho; int opposite;
        if(scanf("%lf%d",&rho,&opposite)!=2) return 4;
        noise.emplace_back(rho,opposite);
    }
    if(!n) { check_noise(noise); return 0; }
    vector<double> cv(ncv);
    for(auto& c:cv) if(scanf("%lf",&c)!=1) return 5;
    if(getchar()!='\n') return 6;
    vector<Pair> prob(grid+1);
    if(fread(prob.data(),sizeof(Pair),grid+1,stdin)!=size_t(grid+1)) return 7;
    double peak=0;
    for(auto& v:prob) peak=max({peak,v[0],v[1]});
    const double span=sqrt(3.)*(*max_element(cv.begin(),cv.end()));
    const double upper=peak*(1+span);
    assert(span<1 && upper>0 && upper<1);
    const double logmiss=log1p(-upper);
    vector<State> states(1+ncorr*ncv);
    vector<Candidate> events;
    vector<Vec> fluctuations(ncorr);
    for(int trial=startTrial;trial<startTrial+n;++trial) {
        mt19937_64 gain_rng(mix(31000000ULL+trial)), spike_rng(mix(32000000ULL+trial));
        normal_distribution<double> normal;
        uniform_real_distribution<double> uniform;
        const auto& initial=starts[trial%nstarts];
        for(auto& x:states) {
            x=State{};
            x.t=initial[0]; x.w=initial[1];
        }
        for(int k=0;k<steps;++k) {
            // Common random numbers across cases. Only the gains are correlated
            // across neurons, and they are redrawn just once per window.
            Vec raw;
            for(auto& u:raw) u=normal(gain_rng);
            for(int c=0;c<ncorr;++c) fluctuations[c]=noise[c](raw);
            // Geometric skipping samples independent uniforms below upper
            // in the flattened (millisecond,neuron) sequence. All other
            // uniforms exceed every possible probability and cannot spike.
            events.clear();
            for(int m=0;m<4*bins;++m) {
                m+=int(log1p(-uniform(spike_rng))/logmiss);
                if(m>=4*bins) break;
                events.push_back({m/4,m%4,upper*uniform(spike_rng)});
            }
            int alive=0;
            for(size_t c=0;c<states.size();++c) {
                auto& x=states[c];
                if(x.fail) continue;
                Vec gain{1,1,1,1};
                if(c) {
                    const auto& z=fluctuations[(c-1)%ncorr];
                    const double sd=cv[(c-1)/ncorr];
                    for(int j=0;j<4;++j) gain[j]+=sd*z[j];
                }
                int difference=0;
                const double increment=h*x.w/bins;
                for(const auto& event:events) {
                    int i=event.bin, j=event.neuron;
                    if(k*bins+i<x.ready[j]) continue;
                    double t=x.t+i*increment;
                    long idx=min(long(grid),lround(abs(t)*grid/limit));
                    int side=(j/2) ^ (t<0);
                    if(event.u<prob[idx][side]*gain[j]) {
                        x.ready[j]=k*bins+i+gap;
                        difference+=(j<2 ? 1 : -1);
                    }
                }
                // Count and motion overlap. The old command drives this step.
                double s=sin(x.t), co=cos(x.t);
                double a=(x.force+mp*length*x.w*x.w*s)/mass;
                double dd=(gravity*s-a*co)/(length*(1-mp*co*co/mass));
                x.t+=h*x.w; x.w+=h*dd; x.force=kp*scale*difference;
                if(abs(x.t)>limit) x.fail=k+1;
                else ++alive;
            }
            if(!alive) break;
        }
        for(auto& x:states) printf("%d ",x.fail);
        printf("\n");
    }
}
