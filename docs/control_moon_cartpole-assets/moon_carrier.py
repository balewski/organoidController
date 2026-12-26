"""Pooled carrier control. Run python3 moon_carrier.py to repeat the search and generate TeX."""
from array import array
from concurrent.futures import ThreadPoolExecutor
from math import degrees, radians, copysign, sqrt
from random import Random
from statistics import mean, stdev
import json
import subprocess
import sys

from moon_pd import CAP, M, MP, L, G, initial_states
from moon_population import (BINS, GAP, DT, H, KP, LIMIT, OUT, GRID,
                             PAIRS, START, TILTS, TRIALS, STEPS, probability,
                             count, count_law)
from moon_encoding import HERE, success, scores
from moon_spikes import sig, grid, timeline

WORKER = OUT/'carrier_trials'
CARRIERS = (5,10,20)
STARTS = initial_states()
LINEAR = (16,1.,2,1.)


class Carrier:
    def __init__(self,fc,spec):
        edge,self.slope,self.power,depth = spec
        self.edge = radians(edge)
        self.fc = fc
        # Full modulation spans zero to twice the upright rate.
        assert 0 < depth <= 1
        self.span = fc*depth

    def fraction(self,t):
        z = min(1.,abs(t)/self.edge)
        return copysign(self.slope*z+(1-self.slope)*z**self.power,t)

    def rate(self,t):
        return self.fc+self.span*self.fraction(t)

    def step(self,total):
        return self.edge/(total*H*self.span)

    def baseline(self,total):
        return total*H*self.fc

    def table(self):
        data = array('d')
        for i in range(GRID+1):
            diff = self.span*self.fraction(LIMIT*i/GRID)
            assert 0 <= diff <= self.span+1.e-12
            data.extend((probability(self.fc+diff),probability(self.fc-diff)))
        return data.tobytes()


def trial(job):
    enc,probs,n,trials,starts,seed,traces = job
    assert trials%len(starts)==0
    args = (trials,STEPS,n,BINS,GAP,seed,GRID,H,LIMIT,M,MP,L,G,KP,enc.step(n),*starts[0])
    data = (' '.join(map(str,args))+'\n').encode()+probs
    data += array('d',(v for start in starts for v in start)).tobytes()
    raw = subprocess.check_output([WORKER,str(enc.baseline(n)),str(len(starts)),str(traces)],input=data)
    lines = raw.splitlines()
    paths = []
    for i in range(trials,trials+traces):
        *path,lines[i] = lines[i].split()
        paths.append([degrees(float(t)) for t in path])
        assert len(path)==(int(lines[i]) or STEPS)+1
        assert (abs(paths[-1][-1])>degrees(LIMIT)) == bool(int(lines[i]))
    times = list(map(int,lines))
    assert len(times)==2*trials
    return [times[:trials],times[trials:]],paths


def run(pool,fc,spec,trials,seed,starts=STARTS,traces=0):
    enc = Carrier(fc,spec)
    probs = enc.table()
    jobs = [(enc,probs,2*k,trials,starts,seed+10000*(3*CARRIERS.index(fc)+i),traces)
            for i,k in enumerate(PAIRS)]
    rows,paths = zip(*pool.map(trial,jobs))
    return dict(rows=rows,paths=paths,mean=scores(rows),success=success(rows),spec=spec)


def search(pool):
    # Fixed readout scale for a given span and edge. All curves are monotone.
    candidates = [(edge,1.,2,1.) for edge in range(5,17)]
    candidates += [(edge,a,p,1.) for edge in range(5,17)
                   for p in (2,3) for a in (.40,.50,.60,.70,.80,.90,1.2)]
    selected = {}
    for fc in CARRIERS:
        def evaluate(specs,trials,seed):
            rows = [(spec,run(pool,fc,spec,trials,seed)['success']) for spec in specs]
            return sorted(rows,key=lambda r:mean(r[1]),reverse=True)

        screen = evaluate(candidates,200,1000000)
        print('Screen',fc,screen[:4],flush=True)
        shortlist = [spec for spec,_ in screen[:8]]
        # Check whether smaller modulation spans improve the top curves.
        shortlist += [(*spec[:3],d) for spec in shortlist[:4] for d in (.50,.75)]
        refined = evaluate(shortlist,1200,1200000)
        print('Refine',fc,refined[:4],flush=True)
        selected[fc] = refined[0][0]
        (OUT/f'carrier_search_{fc}.json').write_text(json.dumps([screen,refined]))
    return selected


def validate(pool,selected):
    results = {}
    for fc,spec in selected.items():
        cases = dict(linear=run(pool,fc,LINEAR,TRIALS,2400000),
                     matched=run(pool,fc,(spec[0],1.,2,1.),TRIALS,2400000),
                     tuned=run(pool,fc,spec,TRIALS,2400000),
                     example=run(pool,fc,spec,TRIALS,2600000,[START],10),
                     mirror=run(pool,fc,spec,TRIALS,2800000,[tuple(-v for v in START)]))
        results[fc] = cases
        for key,case in cases.items():
            print(fc,key,case['spec'],case['success'],case['mean'],
                  [[d.count(0) for d in row] for row in case['rows']],flush=True)
    (OUT/'carrier_validation.json').write_text(json.dumps(results))
    return results


# Freeze the choices for routine document builds. Repeat the search separately.
SELECTED = {5:(7,.60,2,1.), 10:(7,.50,3,1.), 20:(8,.50,3,1.)}


def study(repeat_search):
    OUT.mkdir(exist_ok=True)
    subprocess.run(['c++','-std=c++17','-O3','-ffp-contract=off',HERE/'moon_trials.cpp','-o',WORKER],check=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        selected = search(pool) if repeat_search else SELECTED
        return validate(pool,selected)


def fixed_tilt(enc,n,tilt):
    """Exact fresh-window moments; independent Monte Carlo of the positive side."""
    def moments(angle):
        law = count_law(probability(enc.rate(radians(angle))))
        mu = sum(i*p for i,p in enumerate(law))
        var = sum(p*(i-mu)**2 for i,p in enumerate(law))
        return (n*mu-enc.baseline(n))*scale,sqrt(n*var)*scale

    scale = degrees(enc.step(n))
    mu,sd = moments(tilt)
    _,minus = moments(-tilt)
    p = probability(enc.rate(radians(tilt)))
    rng = Random(3000000+10000*enc.fc+100*n+tilt)
    sample = [scale*(sum(count(rng,p,0)[0] for _ in range(n))-enc.baseline(n))
              for _ in range(TRIALS)]
    sem = stdev(sample)/sqrt(TRIALS)
    assert abs(mu-mean(sample))<5*sem
    # Starting ready instead of at stationarity adds a small count excess.
    # After 200 bins the transient tail is below floating-point precision.
    rate = enc.rate(radians(tilt))
    excess = GAP*(GAP-1)/2*(DT*rate)**2
    target = degrees(enc.edge*enc.fraction(radians(tilt)))
    assert abs(mu-target-n*scale*excess)<1.e-9
    return [sig(mu),'$'+sig(mu-tilt)+'$',sig(sd),sig(minus),
            r'$%s\pm %s$'%(sig(mean(sample)),sig(sem)),sig(stdev(sample))]


def tables(results):
    rows = {name:[] for name in ('carriermap','carrierstats','carrierscores','carriertrials','carrierexamples')}
    def add(name,fields):
        rows[name].append(' & '.join(fields)+r'\\')
    for fc,cases in results.items():
        enc = Carrier(fc,cases['tuned']['spec'])
        if fc!=CARRIERS[0]:
            for name in ('carrierstats','carriertrials','carrierexamples'):
                rows[name].append(r'\midrule')
        add('carriermap',[sig(fc),sig(enc.fc-enc.span),sig(enc.fc+enc.span),
                          sig(degrees(enc.edge)),sig(enc.slope),str(enc.power)])
        add('carrierscores',[sig(fc)]+[sig(100*cases[key]['success'][1])
                            for key in ('linear','matched','tuned')])
        for i,k in enumerate(PAIRS):
            n = 2*k
            head = [sig(fc) if i==0 else '',str(n)]
            if i:
                rows['carrierstats'].append(r'\addlinespace[3pt]')
            for j,t in enumerate(TILTS):
                add('carrierstats',(head if not j else ['',''])+[sig(t)]+fixed_tilt(enc,n,t))
            fields = head+[sig(round(degrees(enc.step(n)),12))]
            steps = cases['example']['rows'][i][1]
            fields += [sig(mean(s*H if s else CAP for s in steps)),format(steps.count(0),',')]
            fields.append(format(cases['mirror']['rows'][i][1].count(0),','))
            add('carrierexamples',fields)
            fields = head.copy()
            steps = cases['tuned']['rows'][i][1]
            fields += [sig(mean(s*H if s else CAP for s in steps)),format(steps.count(0),',')]
            add('carriertrials',fields)
    with (OUT/'carrier_tables.tex').open('w') as f:
        for name,lines in rows.items():
            print(r'\def'+'\\'+name+'{%',*lines,'}',sep='\n',file=f)


def rate_plot(results):
    with (OUT/'carrier_rates.tex').open('w') as f:
        def emit(line):
            print(line,file=f)
        emit(r'\begin{tikzpicture}[x=1bp,y=1bp,font=\footnotesize]')
        for j,(fc,case) in enumerate(results.items()):
            enc=Carrier(fc,case['tuned']['spec'])
            emit(r'\begin{scope}[xshift=%dbp]'%(j*151))
            emit(r'\node[font=\small\bfseries] at (60,112) {$f_c=%s$ Hz};'%sig(fc))
            for t in (-16,-8,0,8,16):
                x=60+3.75*t
                emit(r'\draw[black!15] (%d,0)--(%d,100);\node[below] at (%d,0) {$%s$};'%(x,x,x,t))
            def y(rate):
                return 50+45*(rate-fc)/enc.span
            for rate in (enc.fc-enc.span,enc.fc,enc.fc+enc.span):
                emit(r'\draw[black!25] (0,%.2f)--(120,%.2f);\node[left] at (0,%.2f) {%s};'%(y(rate),y(rate),y(rate),sig(rate)))
            emit(r'\draw[black!50] (0,0) rectangle (120,100);')
            emit(r'\draw[black!55,dashed] (0,5)--(120,95);')
            pts=[(60+3.75*i/4,y(enc.rate(radians(i/4)))) for i in range(-64,65)]
            emit(r'\draw[teal!75!black,line width=1.4pt] '+'--'.join('(%.2f,%.2f)'%pt for pt in pts)+';')
            emit(r'\end{scope}')
        emit(r'\node at (211,-23) {True tilt (deg)};\node[rotate=90] at (-30,50) {Rate (Hz)};\end{tikzpicture}')


def render(results):
    tables(results)
    timeline(Carrier(10,results[10]['tuned']['spec']),'carrier_raster.tex')
    rate_plot(results)
    plots=[]
    for fc,cases in results.items():
        case=cases['example']
        for k,paths,row in zip(PAIRS,case['paths'],case['rows']):
            plots.append(dict(peak=fc,pairs=k,title=f'{2*k} neurons',
                              later=dict(paths=paths,survivors=row[1].count(0))))
    grid(plots,'carrier_grid.tex')


if __name__=='__main__':
    render(study('--render' not in sys.argv))
