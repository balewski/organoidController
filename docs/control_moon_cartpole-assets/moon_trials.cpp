// Monte Carlo worker for moon_encoding.py. One run per input channel table.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

using namespace std;
using U64 = uint64_t;

// SplitMix64. Disjoint counter blocks keep each neuron's uniforms paired
// across encoders, even when the number of spikes changes.
static double uniform01(U64 counter) {
    U64 z = (counter + 1) * 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z ^= z >> 31;
    return ((z >> 12) + 0.5) * 0x1p-52;
}

int main(int argc, char **argv) {
    // A carrier pools all counts. Additional arguments give the expected
    // baseline count, the number of initial states and paths to record.
    // Windowed comparison runs select a pooled or paired
    // population, a force unit (zero for continuous force) and a count cutoff.
    const bool comparison = argc == 7 || argc == 8;
    if (!comparison && argc != 4 && argc != 1) return 4;
    const bool carrier = argc == 4 || (comparison && string(argv[4]) == "pool");
    const double baseline = argc > 1 ? stod(argv[1]) : 0;
    const int numStarts = argc > 1 ? stoi(argv[2]) : 1;
    const int traces = argc > 1 ? stoi(argv[3]) : 0;
    const double unit = comparison ? stod(argv[5]) : 0;
    const int cutoff = comparison ? stoi(argv[6]) : 0;
    // Optional Appendix E filter on the continuous, differential readout.
    const double beta = argc == 8 ? stod(argv[7]) : 0.;
    if (argc == 8 && (carrier || unit || !(beta >= 0 && beta < 1))) return 6;
    int trials, steps, channels, bins, gap, seed, n;
    double h, limit, mass, mp, len, gravity, kp, scale, t0, w0;
    if (scanf("%d%d%d%d%d%d%d%lf%lf%lf%lf%lf%lf%lf%lf%lf%lf",
              &trials,&steps,&channels,&bins,&gap,&seed,&n,&h,&limit,
              &mass,&mp,&len,&gravity,&kp,&scale,&t0,&w0) != 17 || getchar() != '\n')
        return 1;
    if (channels > 16 || bins > 256 || bins / gap + 2 >= 64 || steps >= 2048) return 2;
    vector<array<double,2>> rates(n+1), invLog(n+1);
    for (auto &pair : rates) {
        if (fread(pair.data(), sizeof(double), 2, stdin) != 2) return 3;
    }
    invLog = rates;
    for (auto &pair : invLog) {
        for (double &p : pair) p = p == 0 ? 0 : 1 / log1p(-p);
    }
    vector<array<double,2>> starts(numStarts, {t0,w0});
    if (argc > 1 && fread(starts.data(), sizeof(starts[0]), numStarts, stdin) != size_t(numStarts))
        return 5;
    // Signed tilt lookup. The two probability curves are monotone in
    // opposite directions, so their maxima occur at window endpoints.
    auto index = [&](double theta) { return min(long(n),lround(abs(theta)*n/limit)); };
    for (int readout : {0,1}) {
        if (comparison && !readout) continue;
        for (int r=0; r<trials; ++r) {
            double t=starts[r%numStarts][0], w=starts[r%numStarts][1], previous=0;
            // Independent coins for startup and zero excess counts.
            U64 coin = (U64(1)<<62) + U64(seed+r)*2048;
            if (unit) previous = uniform01(coin)<0.5 ? -unit : unit;
            double residual = -previous;  // startup request is zero
            bool record = (comparison || readout) && r<traces;
            if (record) printf("%.17g ",t);
            int skip[16]={};
            int step=0;
            while (step < steps && abs(t) <= limit) {
                // The Euler angle within the step is t + elapsed*w.
                const double increment = h*w/bins;
                const double end = t + (bins-1)*increment;
                const long firstIndex = index(t), lastIndex = index(end);
                int diff=0;
                U64 base = ((U64(seed + r)*2 + readout)*2048 + step)*16*64;
                for (int j=0; j<channels; ++j) {
                    const int group = carrier ? 0 : j%2;
                    const bool useEnd = readout && (group ? w<0 : w>0);
                    const long bound = useEnd ? lastIndex : firstIndex;
                    const int side = group ^ ((useEnd ? end : t)<0);
                    const double upper = rates[bound][side], inv = invLog[bound][side];
                    int i=skip[j], count=0;
                    // One uniform for each geometric proposal and one for
                    // thinning. Use a separate counter range for readout.
                    U64 draw = readout ? (U64(1)<<63) + (base+64*j)*8 : base+64*j;
                    while (inv && i < bins) {
                        double failures = log(uniform01(draw++))*inv;
                        if (failures >= bins-i) break;
                        i += int(failures);
                        if (readout) {
                            const double angle = t+i*increment;
                            const double p = rates[index(angle)][group ^ (angle<0)];
                            // Rejecting a proposal consumes just this bin.
                            // Only an accepted spike starts refractoriness.
                            if (uniform01(draw++)*upper >= p) {
                                ++i;
                                continue;
                            }
                        }
                        ++count;
                        i += gap;
                    }
                    skip[j] = max(0, i-bins);
                    diff += !carrier && j%2 ? -count : count;
                }
                double f = kp*scale*(diff-baseline);
                // Constant gain makes this identical to filtering decoded
                // angles before multiplication by kp. F_0 and filter start at zero.
                if (beta) f = (1-beta)*f + beta*previous;
                if (unit && cutoff) {
                    const double excess = diff-baseline;
                    const bool right = excess==0 ? uniform01(coin+step+1)<0.5 : excess>0;
                    f = (right ? unit : -unit) * (abs(excess)>=cutoff ? 2 : 1);
                } else if (unit) {
                    // Carry only the rounding error. Clipping the requested
                    // force first prevents accumulation beyond actuator range.
                    const double x = clamp(f,-2*unit,2*unit) + residual;
                    const bool right = x==0 ? uniform01(coin+step+1)<0.5 : x>0;
                    f = (right ? unit : -unit) * (abs(x)>=1.5*unit ? 2 : 1);
                    residual = x-f;
                }
                // Hold the force already in effect until this count is ready.
                if (readout) swap(f,previous);
                if (record && comparison) printf("%.17g %d ", f, diff);
                double s=sin(t), c=cos(t);
                double a=(f + mp*len*w*w*s)/mass;
                double dd=(gravity*s-a*c)/(len*(1-mp*c*c/mass));
                t += h*w;
                w += h*dd;
                if (record) printf("%.17g ",t);
                ++step;
            }
            // A zero encodes survival through the last update.
            printf("%d\n", abs(t)>limit ? step : 0);
        }
    }
}
