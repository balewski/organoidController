"""Compare lunar P-control encoders. Run python3 moon_encoding.py from this directory.
Only the standard library and a C++17 compiler are required.
"""
from array import array
from concurrent.futures import ThreadPoolExecutor
from math import sqrt
from pathlib import Path
from statistics import mean, stdev
import json
import subprocess

from moon_pd import CAP, G, L, M, MP, initial_states
from moon_population import (BINS, GAP, H, GRID, KP, LIMIT, OUT,
                             TUNED, RATES, START, PAIRS, TRIALS, Encoder,
                             mean_count, probability)

WORKER = OUT/'moon_trials'
HERE = Path(__file__).resolve().parent


def channel(peak, edge, slope=1., power=2):
    """Tabulate the Section 4 encoder for the Monte Carlo worker."""
    enc = Encoder(peak, edge, slope, power)
    probs = array('d')
    for i in range(GRID+1):
        t = LIMIT*i/GRID
        pair = enc.probabilities(t)
        assert min(pair) >= 0 and max(pair) <= probability(peak)+1e-12
        if i % 128 == 0:
            assert abs(mean_count(pair[0])-mean_count(pair[1])-enc.span*enc.fraction(t))<1e-6
        probs.extend(pair)
    return probs.tobytes(), enc.step(1)


def simulate(job):
    pairs, table, trials, seed, start = job
    probs, scale = table
    args = (trials,round(CAP/H),2*pairs,BINS,GAP,seed,GRID,H,LIMIT,
            M,MP,L,G,KP,scale/pairs,*start)
    data = (' '.join(map(str,args))+'\n').encode()+probs
    raw = subprocess.check_output([WORKER],input=data)
    steps = list(map(int,raw.split()))
    assert len(steps) == 2*trials
    return [steps[:trials],steps[trials:]]


def run(pool, spec, trials, seed, starts=(START,)):
    jobs = []
    for peak in RATES:
        table = channel(peak,*spec)
        for pairs in PAIRS:
            for start in starts:
                jobs.append((pairs,table,trials,seed+10000*len(jobs),start))
    return list(pool.map(simulate,jobs))


def seconds(steps):
    return [(s*H if s else CAP) for s in steps]


def scores(rows):
    return [mean(mean(seconds(row[d])) for row in rows) for d in (0,1)]


def success(rows):
    # Only a zero means success. A crossing at exactly 60 s is a failure.
    return [mean(row[d].count(0)/len(row[d]) for row in rows) for d in (0,1)]


def study():
    OUT.mkdir(exist_ok=True)
    subprocess.run(['c++','-std=c++17','-O3','-ffp-contract=off',HERE/'moon_trials.cpp','-o',WORKER],check=True)
    specs = [(edge,) for edge in (8,10,11,12,13,14,15,16)]
    specs += [(16,s,p) for p in (2,3,5,9)
              for s in (.55,.65,.70,.75,.8,.9,1.1)]
    specs += [(edge,s,2) for edge in range(10,17) for s in (.6,.65,.7,.75,.8,.85,.9,.95)]
    specs = list(dict.fromkeys(specs))
    with ThreadPoolExecutor(max_workers=4) as pool:
        screening = []
        for spec in specs:
            score = success(run(pool,spec,150,0))
            screening.append((spec,score))
            print(*spec, *[round(x,2) for x in score],flush=True)
        (OUT/'moon_screen.json').write_text(json.dumps(screening))
        evaluate(pool,screening)


def evaluate(pool,screening):
    # Recheck the leading candidates on separate streams before testing.
    shortlist = sorted(screening,key=lambda r:mean(r[1]),reverse=True)[:8]
    refined = [(spec,success(run(pool,spec,TRIALS,150000))) for spec,_ in shortlist]
    (OUT/'moon_refinement.json').write_text(json.dumps(refined))
    best = max(refined,key=lambda r:mean(r[1]))[0]
    print('Best in this search',best,'Selected for the document',TUNED)
    finalists = dict(linear=(16,),early=(10,),nonlinear=TUNED)
    results = {}
    for label,spec in finalists.items():
        rows = run(pool,spec,TRIALS,300000)
        print(label,spec,scores(rows),success(rows),flush=True)
        results[label] = dict(spec=spec,rows=rows)
    (OUT/'moon_encodings.json').write_text(json.dumps(results))
    check_starts(pool,results)
    report(results)


def check_starts(pool,results):
    starts = initial_states()
    assert TRIALS % len(starts) == 0
    checks = {}
    for key in ('linear','nonlinear'):
        rows = run(pool,results[key]['spec'],TRIALS//len(starts),500000,starts)
        checks[key] = dict(mean=scores(rows),success=success(rows))
        print('20 starts',key,checks[key],flush=True)
    (OUT/'moon_starts.json').write_text(json.dumps(checks))


def report(results):
    """Save the two tables and the sampled survival plot for the LaTeX build."""
    def fmt(x):
        value = float(format(x,'.2g'))
        places = max(0,1-int(format(value,'.1e').split('e')[1]))
        return f'{value:.{places}f}'

    def delta(rows, d):
        baseline = results['linear']['rows']
        def outcomes(steps):
            return [100 if s==0 else 0 for s in steps]
        diffs = [[x-y for x,y in zip(outcomes(a[d]),outcomes(b[d]))]
                 for a,b in zip(rows,baseline)]
        sem = sqrt(sum(stdev(t)**2/len(t) for t in diffs))/len(diffs)
        diff = mean(map(mean,diffs))
        return r'$%s \pm %s$' % (('+' if diff>0 else '')+fmt(diff),fmt(1.96*sem))

    names = dict(linear=r'Linear to $16^\circ$',early=r'Linear to $10^\circ$',
                 nonlinear=r'Nonlinear to $10^\circ$')
    with (HERE/'moon_encoding_results.tex').open('w') as f:
        def emit(s):
            print(s,file=f)
        emit('% Generated by moon_encoding.py. Times in seconds.')
        emit(r'\def\encoderrows{%')
        for key,name in names.items():
            rows = results[key]['rows']
            fields = [name]
            fields.extend([fmt(scores(rows)[1]),fmt(100*success(rows)[1]),
                           delta(rows,1) if key!='linear' else '---'])
            emit(' & '.join(fields)+r'\\')
        emit('}')
        emit(r'\def\hardwareexamples{%')
        for i,rows in enumerate(results['linear']['rows']):
            peak,pairs = RATES[i//len(PAIRS)], PAIRS[i%len(PAIRS)]
            if i and pairs == PAIRS[0]:
                emit(r'\midrule')
            fields = [fmt(peak) if pairs == PAIRS[0] else '',str(2*pairs)]
            for key in ('linear','nonlinear'):
                fields.append(format(results[key]['rows'][i][1].count(0),','))
            emit(' & '.join(fields)+r'\\')
        emit('}')
        # Draw at integer seconds, i.e. every fifth update, including time 0.
        for key in ('linear','nonlinear'):
            times = [s for row in results[key]['rows'] for s in row[1]]
            coords = []
            for sec in range(CAP+1):
                alive = sum(s == 0 or s>round(sec/H) for s in times)
                coords.append('(%d,%.3f)' % (sec,100*alive/len(times)))
            emit(r'\def\%spoints{%s}' % (key,' '.join(coords)))


if __name__ == '__main__':
    study()
