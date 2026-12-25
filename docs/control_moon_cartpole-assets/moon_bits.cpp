// Two independently decoded bits. Each has one pair, two pooled pairs or three voting pairs.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>
using namespace std;
using U64 = uint64_t;

// As in moon_trials.cpp, disjoint blocks pair the random draws across designs.
static double uniform01(U64 counter) {
    U64 z = (counter + 1) * 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z ^= z >> 31;
    return ((z >> 12) + 0.5) * 0x1p-52;
}

int main() {
    int reps, trials, starts, steps, bins, gap, seed, traces;
    double h, limit, mass, mp, len, gravity, kp, high, low;
    if (scanf("%d%d%d%d%d%d%d%d%lf%lf%lf%lf%lf%lf%lf%lf%lf",
              &reps,&trials,&starts,&steps,&bins,&gap,&seed,&traces,
              &h,&limit,&mass,&mp,&len,&gravity,&kp,&high,&low)!=17) return 1;
    if ((reps<1 || reps>3) || bins!=200 || gap!=4 || steps>512 || trials%starts) return 2;
    vector<double> tilt(starts),speed(starts);
    for(int i=0;i<starts;++i) if(scanf("%lf%lf",&tilt[i],&speed[i])!=2) return 3;
    double inv=1/log1p(-high);
    double g,edge,slope;
    int power,code,weakTie;
    const int levels[4]={-2,-1,1,2};
    const int words[3][4]={{0,1,3,2},{0,1,2,3},{0,3,1,2}};
    // Each input line after the starts is a different controller.
    while(scanf("%lf%lf%lf%d%d%d",&g,&edge,&slope,&power,&code,&weakTie)==6) {
        int passes=0, length=0;
        double force[4];
        for(int z=0;z<4;++z) force[words[code][z]]=g*levels[z];
        for(int i=0;i<trials;++i) {
            const U64 trial=U64(seed+i)<<32;
            double t=tilt[i%starts],w=speed[i%starts],f=uniform01(trial)<.5?-g:g;
            double error=0;
            int skip[12]={},k=0;
            bool record=i<traces;
            if(record) printf("%.17g ",t);
            while(k<steps && abs(t)<=limit) {
                const U64 base=trial+((k+1ULL)<<16);
                int sent[200];
                const double dt=h/bins;
                // Residual is local to the sender. No receiver information
                // enters its update. Recompute the transmitted word every ms.
                double sum=0;
                for(int j=0;j<bins;++j) {
                    double theta=t+dt*j*w;
                    if(!power) {
                        int z=(theta>=0?2:1);
                        if(abs(theta)>=edge) z=theta>=0?3:0;
                        sent[j]=words[code][z];
                    } else {
                        double z=min(1.,abs(theta)/edge);
                        double q=slope*z+(1-slope)*(power==2?z*z:z*z*z);
                        double input=copysign(min(2*g,kp*edge*q),theta)+error;
                        bool positive=input==0 ? uniform01(base+7)<.5 : input>0;
                        int idx=positive?2:1;
                        if(abs(input)>=1.5*g) idx=positive?3:0;
                        sent[j]=words[code][idx];
                        sum+=input-g*levels[idx];
                    }
                }
                error=sum/bins;
                if(abs(error)>g+1.e-9) return 4;
                int received=0;
                for(int bit=0;bit<2;++bit) {
                    int ones=0, pooled=0;
                    for(int copy=0;copy<reps;++copy) {
                        int pair=2*copy+bit;
                        int diff=0;
                        for(int side=0;side<2;++side) {
                            int neuron=2*pair+side;
                            int j=skip[neuron];
                            U64 draw=base+(neuron+1)*512;
                            // Geometric proposals at the high rate. Rejected
                            // proposals consume one bin and cause no dead time.
                            while(j<bins) {
                                j+=int(log(uniform01(draw++))*inv);
                                if(j>=bins) { j=bins; break; }
                                bool active=((sent[j]>>bit)&1)==side;
                                double u=uniform01(draw++);
                                if(active || u<low/high) {
                                    diff+=side?1:-1;
                                    j+=gap;
                                } else ++j;
                            }
                            skip[neuron]=j-bins;
                        }
                        // With two copies, pool raw counts per bit before
                        // resolving a tie. With three, each pair votes once.
                        if(reps==2) {
                            pooled+=diff;
                            if(copy==0) continue;
                            diff=pooled;
                        }
                        // Gray bit zero encodes small magnitude with a one.
                        bool tieOne=(weakTie && code==0 && bit==0) || uniform01(base+pair)<.5;
                        ones+=(diff==0 ? tieOne : diff>0);
                    }
                    if(ones>=(reps==3 ? 2 : 1)) received|=1<<bit;
                }
                if(record) printf("%.17g %d ",f,received);
                double s=sin(t),c=cos(t);
                double a=(f+mp*len*w*w*s)/mass;
                double dd=(gravity*s-a*c)/(len*(1-mp*c*c/mass));
                t+=h*w; w+=h*dd;
                f=force[received];
                if(record) printf("%.17g ",t);
                ++k;
            }
            bool ok=abs(t)<=limit;
            passes+=ok;
            length+=k;
            if(traces) printf("%d\n",ok?0:k);
        }
        if(!traces) printf("%d %d\n",passes,length);
    }
}
