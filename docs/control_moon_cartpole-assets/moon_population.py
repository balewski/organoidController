"""Population encoder for Section 4. Run directly to regenerate the raw results."""
from bisect import bisect_left
from functools import lru_cache
from math import copysign, degrees, exp, log, log1p, radians
from pathlib import Path
from random import Random
from statistics import mean, stdev
import json

from moon_pd import H, LIMIT, KP, STEPS, acceleration, initial_states

DT, GAP, IDLE = .001, 4, 1.
BINS = round(H/DT)
RATES, PAIRS, TILTS = (5, 10, 20), (1, 2, 4), (1, 5, 10, 15)
TRIALS = 1000
# Full scale in degrees, central slope, exponent.
TUNED = (10, .60, 2)
# Section 4 uses the unsmoothed gain validated in Appendix E.
TWO_SIDED_KP = 30.
GRID = 8192
START = initial_states()[-1]
OUT = Path(__file__).with_name('tmp')
DATA = OUT/'moon_population.json'


def probability(rate):
    return DT*rate/(1-(GAP-1)*DT*rate)


P0 = probability(IDLE)


def mean_count(p):
    """Expected count in a fresh window. The three blocking events are disjoint."""
    assert GAP == 4
    x = y = z = total = 0.
    for _ in range(BINS):
        x,y,z = p*(1-x-y-z),x,y
        total += x
    return total


class Calibration:
    """Map count fractions to a shared log-probability shift for both groups."""
    def __init__(self,peak):
        self.b = log(probability(peak)/P0)
        self.du = self.b/4096
        self.diffs = [mean_count(P0*exp(k*self.du))-mean_count(P0*exp(-k*self.du))
                      for k in range(4097)]
        self.span = self.diffs[-1]
        assert all(a < b for a,b in zip(self.diffs,self.diffs[1:]))

    def drive(self,q):
        target = self.span*q
        i = max(1, bisect_left(self.diffs,target))
        lo, hi = self.diffs[i-1],self.diffs[i]
        return self.du*(i-1+(target-lo)/(hi-lo))


@lru_cache(None)
def calibration(peak):
    return Calibration(peak)


class Encoder:
    """One scalar drives all neurons, with opposite signs for the two groups."""
    def __init__(self,peak,edge=TUNED[0],slope=TUNED[1],power=TUNED[2]):
        self.cal = calibration(peak)
        self.span = self.cal.span
        self.b = self.cal.b
        self.edge = radians(edge)
        self.slope, self.power = slope, power

    def fraction(self,t):
        z = min(abs(t)/self.edge,1.)
        return self.slope*z+(1-self.slope)*z**self.power

    def target(self,t):
        return copysign(self.edge*self.fraction(t),t)

    def step(self,size):
        """Radians of control signal per excess spike, with size neurons per group."""
        return self.edge/(size*self.span)

    def probabilities(self,t):
        u = copysign(self.cal.drive(self.fraction(t)),t)
        return P0*exp(u),P0*exp(-u)


def count(rng, p, skip):
    """Geometric skips sample the same eligible bins as Bernoulli draws."""
    if p == 0:
        return 0, max(0,skip-BINS)
    n, i = 0, skip
    log_q = log1p(-p)
    while i < BINS:
        k = i + int(log1p(-rng.random())/log_q)
        if k >= BINS:
            break
        n += 1
        i = k + GAP
    return n, max(0, i-BINS)


@lru_cache(None)
def count_law(p):
    """Exact distribution over spike count and remaining blocked bins."""
    states = {(0,0):1.}
    for _ in range(BINS):
        new = {}
        for (n,skip),mass in states.items():
            if skip:
                key = (n,skip-1)
                new[key] = new.get(key,0.)+mass
            else:
                new[n,0] = new.get((n,0),0.)+mass*(1-p)
                new[n+1,GAP-1] = mass*p
        states = new
    law = [sum(states.get((n,j),0.) for j in range(GAP)) for n in range(BINS//GAP+1)]
    assert abs(sum(n*v for n,v in enumerate(law))-mean_count(p)) < 1e-10
    return law


def pool_law(p,size):
    law = [1.]
    single = count_law(p)
    for _ in range(size):
        result = [0.] * (len(law)+len(single)-1)
        for i,a in enumerate(law):
            if a < 1e-20:
                continue
            for j,b in enumerate(single):
                result[i+j] += a*b
        law = result
    assert abs(sum(law)-1) < 1e-12
    return [(i,p) for i,p in enumerate(law) if p > 1e-20]


def reconstruction(enc,size,tilt,seed):
    ps = enc.probabilities(radians(tilt))
    scale = degrees(enc.step(size))
    high,low = [pool_law(p,size) for p in ps]
    dist = [(scale*(i-j), a*b) for i,a in high for j,b in low]
    mu = sum(x*p for x,p in dist)
    sd = sum((x-mu)**2*p for x,p in dist)**.5
    assert abs(mu-degrees(enc.target(radians(tilt)))) < 1e-5
    rng = Random(seed)
    values = [scale*sum(count(rng,ps[0],0)[0]-count(rng,ps[1],0)[0]
                        for _ in range(size)) for _ in range(TRIALS)]
    sem = stdev(values)/TRIALS**.5
    assert abs(mean(values)-mu) < 5*sem
    return [tilt,mu-tilt,mu,sd,mean(values),sem,stdev(values)]


def moving_count(rng, enc, group, t, w, upper, skip):
    """Sample the changing Bernoulli probability by thinning a constant bound."""
    n, i = 0, skip
    log_q = log1p(-upper)
    while i < BINS:
        i += int(log1p(-rng.random())/log_q)
        if i >= BINS:
            return n, 0
        p = enc.probabilities(t + i*DT*w)[group]
        if rng.random()*upper < p:
            n += 1
            i += GAP
        else:
            i += 1
    return n, i-BINS


def feedback(enc,size,windowed,gain):
    scale = enc.step(size)
    retained = []
    successes = intervals = 0
    trace = []
    for trial in range(TRIALS):
        rng = [Random(81000+2*trial+j+10000*(j//2)) for j in range(2*size)]
        skip = [0]*(2*size)
        t,w = START
        path = [degrees(t)]
        previous = 0.
        for _ in range(STEPS):
            ps = enc.probabilities(t)
            if windowed:
                # The Euler tilt is linear in elapsed time. Both firing
                # probabilities are monotone, including through zero.
                end = enc.probabilities(t + (BINS-1)*DT*w)
                upper = [max(a,b) for a,b in zip(ps,end)]
            n = 0
            for j,stream in enumerate(rng):
                if windowed:
                    c,skip[j] = moving_count(stream,enc,j%2,t,w,upper[j%2],skip[j])
                else:
                    c,skip[j] = count(stream,ps[j%2],skip[j])
                n += c if j%2 == 0 else -c
            signal = n*scale
            f = gain*signal
            if windowed:
                previous,f = f,previous
            if trial == 0:
                trace.append([n,degrees(signal),f])
            intervals += 1
            t,w = t+H*w,w+H*acceleration(t,w,f)
            path.append(degrees(t))
            if abs(t)>LIMIT:
                break
        else:
            successes += 1
        if trial < 10:
            retained.append(path)
    return dict(survivors=successes, duration=intervals*H/TRIALS,
                paths=retained, trace=trace)


def study(encoder=Encoder,output=DATA,*,gain=TWO_SIDED_KP):
    results = []
    for peak in RATES:
        enc = encoder(peak)
        for size in PAIRS:
            total = 2*size
            rows = [reconstruction(enc,size,t,1000000+peak*10000+total*100+t) for t in TILTS]
            later = feedback(enc,size,True,gain)
            results.append(dict(peak=peak,pairs=size,total=total,b=enc.b,unit=degrees(enc.step(size)),
                                rows=rows,later=later))
            print(peak,size,later['survivors'],flush=True)
    OUT.mkdir(exist_ok=True)
    output.write_text(json.dumps(dict(gain=gain,results=results)))
    return results


if __name__ == '__main__':
    study()
