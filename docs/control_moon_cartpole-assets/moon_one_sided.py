"""Section 5. Run with --search to repeat tuning, or without it for the report."""
from array import array
from bisect import bisect_left
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import json
from math import degrees, radians, log
from statistics import mean
import sys

import moon_quantized as trials
from moon_population import (Encoder, GRID, KP, LIMIT, OUT, P0, PAIRS, RATES,
                             TRIALS, TUNED, mean_count, probability, study)
from moon_spikes import grid, tables, timeline, sig

CELLS = [(rate,2*k) for rate in RATES for k in PAIRS]
SELECTED = (8,.35,2)

# Replace only the Section 4 calibration. The step, response and signs still
# use the population decoder, including counts from the undriven group.
@lru_cache(None)
def calibration(peak):
    ps = [P0+(probability(peak)-P0)*i/4096 for i in range(4097)]
    return ps, list(map(mean_count,ps))


class OneSided(Encoder):
    def __init__(self,peak,edge,slope,power):
        self.edge, self.slope, self.power = radians(edge), slope, power
        self.ps, self.means = calibration(peak)
        self.b = log(self.ps[-1]/P0)
        self.span = self.means[-1]-self.means[0]

    def probabilities(self,t):
        target = self.means[0]+self.span*self.fraction(t)
        i = min(len(self.ps)-1,max(1,bisect_left(self.means,target)))
        w = (target-self.means[i-1])/(self.means[i]-self.means[i-1])
        active = self.ps[i-1]+w*(self.ps[i]-self.ps[i-1])
        return (active,P0) if t>=0 else (P0,active)


def channel(peak,spec):
    enc = OneSided(peak,*spec)
    ps = array('d')
    for i in range(GRID+1):
        t = LIMIT*i/GRID
        a,b = enc.probabilities(t)
        if i%256==0:
            assert enc.probabilities(-t)==(b,a) and b==P0
            assert abs(mean_count(a)-enc.means[0]-enc.span*enc.fraction(t))<1e-6
        ps.extend((a,b))
    assert all(x<=y for x,y in zip(ps[::2],ps[2::2]))
    return ps.tobytes(), enc.step(1)


def evaluate(pool,spec,n,seed,original=False):
    tables = {p:trials.original(p) if original else channel(p,spec) for p in RATES}
    def run(job):
        idx,cell = job
        return trials.run(cell,'original',(*spec,0,0),n,seed+20000*idx,
                          paired_table=tables[cell[0]])
    return list(pool.map(run,enumerate(CELLS)))


def search(pool):
    def rank(specs,n,seed):
        scores = []
        for spec in specs:
            cases = evaluate(pool,spec,n,seed)
            scores.append((spec,[c['passes']/n for c in cases]))
        scores.sort(key=lambda x:mean(x[1]),reverse=True)
        print(len(scores),n,[(s,round(mean(v),5)) for s,v in scores[:10]],flush=True)
        return scores
    specs = [(e,a,k) for e in range(6,17) for k in (2,3,5)
             for a in (.3,.4,.5,.6,.7,.8,.9,1.) if a!=1 or k==2]
    screen = rank(specs,200,10000000)
    leaders = [s for s,_ in screen[:12]]
    fine = sorted(set((e,round(a+da,2),k) for e,a,k in leaders
                      for da in (-.05,0,.05) if a+da<=1))
    refined = rank(fine,1000,11000000)
    finalists = rank([s for s,_ in refined[:5]],5000,12000000)
    (OUT/'one_sided_search.json').write_text(json.dumps([screen,refined,finalists]))


def validate(pool):
    # A disjoint set of trials for estimating the 60 s survival probabilities.
    cases = [{} for _ in CELLS]
    for key,spec in [('both',TUNED),('linear',(16,1.,2)),('same',TUNED),('tuned',SELECTED)]:
        for row,case in zip(cases,evaluate(pool,spec,TRIALS,13000000,key=='both')):
            row[key] = case
    (OUT/'one_sided_validation.json').write_text(json.dumps(cases))
    with (OUT/'one_sided_fom.tex').open('w') as f:
        print(r'\def\onesidedrows{%',file=f)
        for i,(peak,total) in enumerate(CELLS):
            if i and total==2:
                print(r'\midrule',file=f)
            fields = [sig(peak) if total==2 else '',str(total)]
            for key in ('both','same','tuned'):
                fields.append(trials.probability_cell([cases[i]],key))
            print(' & '.join(fields)+r'\\',file=f)
        print(r'\midrule',file=f)
        print(r'\multicolumn{2}{l}{Equal weights} & ' +
              ' & '.join(trials.probability_cell(cases,k) for k in ('both','same','tuned'))+r'\\',file=f)
        print('}',file=f)
    for key in ('linear','both','same','tuned'):
        print(key,trials.estimate(cases,key),trials.estimate(cases,'tuned',key),flush=True)


def render():
    def encoder(peak):
        return OneSided(peak,*SELECTED)
    rows = study(encoder,OUT/'one_sided_population.json',gain=KP)
    timeline(encoder(20),'one_sided_timeline.tex',one_sided=True)
    tables(rows,'one_sided')
    grid(rows,'one_sided_noise.tex')


if __name__=='__main__':
    trials.WORKER = OUT/'one_sided_trials'
    trials.compile_worker()
    with ThreadPoolExecutor(5) as pool:
        if '--search' in sys.argv:
            search(pool)
        validate(pool)
    render()
