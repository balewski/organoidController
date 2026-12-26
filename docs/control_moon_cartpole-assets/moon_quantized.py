"""Quantized carrier control with four force levels. Run without arguments for a fresh search, --render for validation."""
from array import array
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from decimal import Decimal, ROUND_HALF_UP
from itertools import product
from math import degrees, radians, sqrt
from random import Random
from statistics import mean, stdev
import json
import subprocess
import sys

from moon_carrier import Carrier, CARRIERS, SELECTED, STARTS
from moon_encoding import HERE, channel
from moon_pd import M, MP, L, G, acceleration
from moon_population import (BINS, GAP, H, KP, LIMIT, OUT, GRID,
                             TRIALS, STEPS, TUNED, probability)
from moon_spikes import sig, grid as plot_grid, timeline

WORKER = OUT/'quantized_trials'
CELLS = list(product(CARRIERS, (4,8,12)))
CHOICES = HERE/'moon_quantized_choices.json'
# A map is (edge in degrees, inner fraction or slope, power).
# Power zero gives a rate step at the edge. Other powers use the carrier mapping.
@lru_cache(maxsize=192)
def table(fc,edge,a,p):
    if p:
        return Carrier(fc,(edge,a,p,1.)).table()
    def pair(q):
        return array('d',(probability(fc+s*fc*q) for s in (1,-1))).tobytes()
    inner = sum(degrees(LIMIT)*i < edge*GRID for i in range(1,GRID+1))
    return pair(0)+pair(a)*inner+pair(1)*(GRID-inner)


@lru_cache(None)
def original(fc):
    return channel(fc,*TUNED)


def run(cell,method,spec,trials,seed,starts=STARTS,traces=0,paired_table=None,*,beta=None,gain=KP):
    fc,n = cell
    edge,a,p,force,k = spec
    baseline = round(n*H*fc) if method in ('quant','carrier','carry','stepped') else 0
    assert not baseline or abs(baseline - n*H*fc) < 1e-12
    if paired_table is not None or method == 'original':
        assert not baseline
        probs,scale = paired_table if paired_table is not None else original(fc)
        scale /= n//2
    else:
        probs = table(fc,edge,a,p)
        scale = radians(edge)/(n*H*fc)
    assert trials%len(starts)==0
    args = (trials,STEPS,n,BINS,GAP,seed,GRID,H,LIMIT,M,MP,L,G,gain,scale,*starts[0])
    data = (' '.join(map(str,args))+'\n').encode()+probs
    data += array('d',(v for start in starts for v in start)).tobytes()
    cmd = [WORKER,str(baseline),str(len(starts)),str(traces),
           'pool' if baseline else 'pair',str(force),str(k)]
    if beta is not None:
        assert method=='original' and force==0 and 0<=beta<1
        cmd.append(str(beta))
    lines = subprocess.check_output(cmd,input=data).splitlines()
    assert len(lines)==trials
    paths = []
    for i in range(traces):
        *path,lines[i] = lines[i].split()
        t,f,c = (list(map(float,path[j::3])) for j in range(3))
        assert len(t)==len(c)+1==(int(lines[i]) or STEPS)+1
        assert (abs(t[-1])>LIMIT)==bool(int(lines[i]))
        if beta is not None:
            assert f[0]==0
            filtered=0.
            for v,count in zip(f[1:],c):
                filtered=(1-beta)*scale*count+beta*filtered
                assert abs(v-gain*filtered)<1.e-10
        if force:
            assert all(abs(v) in (force,2*force) for v in f)
            assert abs(f[0])==force
            residual = -f[0]
            for value,count in zip(f[1:],c):
                d = count-baseline
                if k:
                    assert value*d>=0 and abs(value)==force*(2 if abs(d)>=k else 1)
                else:
                    x = residual+min(2*force,max(-2*force,gain*scale*d))
                    assert value*x>=0 and abs(value)==force*(2 if abs(x)>=1.5*force else 1)
                    residual = x-value
                    assert abs(residual)<=force+1.e-12
        w = starts[i%len(starts)][1]
        for x,y,v in zip(t,t[1:],f):
            assert abs(x+H*w-y)<1.e-9
            w += H*acceleration(x,w,v)
        paths.append(dict(angle=list(map(degrees,t)),force=f,count=c))
    times = list(map(int,lines))
    return dict(passes=times.count(0),trials=trials,seconds=mean(H*(v or STEPS) for v in times),
                spec=spec,paths=paths,times=times)


def candidates(cell):
    fc,n = cell
    span = n*H*fc
    cutoffs = sorted({max(1,round(span*x)) for x in (.25,.45,.65,.85,1.05)})
    discrete = list(product((3,5,7,9),(.08,.20,.40,.60),(0,)))
    smooth = [(e,a,p) for e in (5,7,9,11) for a,p in
              ((.25,2),(.45,3),(.65,2),(1.,2))]
    cont = [(e,a,p,0,0) for e in (5,6,7,8,9,10,12,14,16)
            for a,p in ((.4,2),(.5,2),(.6,2),(.7,2),(.5,3),(.7,3),(.8,3),(1.,2))]
    quant = [(e,a,p,g,k) for e,a,p in discrete+smooth
             for g,k in product((1.2,1.6,2.,2.4,2.8,3.2),cutoffs)]
    carry = [(e,a,p,g,0) for e,a,p,_,_ in cont
             for g in (1.6,2.,2.4,2.8,3.2,4.,5.)]
    return dict(quant=quant,carrier=cont,paired=cont,carry=carry)


def search(pool):
    choices = {}
    for idx,cell in enumerate(CELLS):
        choices[str(cell)] = {}
        for method,specs in candidates(cell).items():
            def rank(specs,trials,seed):
                def score(spec):
                    r = run(cell,method,spec,trials,seed+10000*(idx+1))
                    return (r['passes'],r['seconds'],spec)
                return sorted(pool.map(score,specs),reverse=True)
            screen = rank(specs,60,4000000)
            if method=='quant':
                # Retain both stepped and smooth modulation for the second round.
                top = [nextitem[2] for stepped in (False,True)
                       for nextitem in [v for v in screen if (v[2][2]==0)==stepped][:10]]
            else:
                top = [r[2] for r in screen[:10]]
            refined = rank(top,600,4200000)
            (OUT/f'qsearch_{cell[0]}_{cell[1]}_{method}.json').write_text(json.dumps([screen,refined]))
            if method=='quant':
                choices[str(cell)]['stepped'] = next(v[2] for v in refined if not v[2][2])
                refined = [v for v in refined if v[2][2]]
            choices[str(cell)][method] = refined[0][2]
            print(cell,method,len(specs),refined[:2],flush=True)
    return choices


def compile_worker():
    OUT.mkdir(exist_ok=True)
    subprocess.run(['c++','-std=c++17','-O3','-ffp-contract=off',
                    HERE/'moon_trials.cpp','-o',WORKER],check=True)

def save_choices(choices):
    lines = [json.dumps(key)+': '+json.dumps(value) for key,value in choices.items()]
    CHOICES.write_text('{\n  '+',\n  '.join(lines)+'\n}\n')


def common_unit(pool,choices):
    """Use one actuator for the nine channels. The edge and shape stay fixed."""
    units = (1.6,2.,2.4,2.8,3.2,4.,4.5,5.,5.5,6.,7.,8.,10.,14.)
    def score(job):
        idx,g = job
        cell = CELLS[idx]
        spec = (*choices[str(cell)]['carry'][:3],g,0)
        return run(cell,'carry',spec,1000,4600000+10000*idx)['passes']
    grid = {}
    for g in units:
        grid[g] = list(pool.map(score,product(range(len(CELLS)),[g])))
        print('G',g,sum(grid[g]),grid[g],flush=True)
    best = max(grid,key=lambda g:sum(grid[g]))
    for d in choices.values():
        d['carry'] = (*d['carry'][:3],best,0)
    (OUT/'quantized_sweep.json').write_text(json.dumps(grid))
    save_choices(dict(choices, sweep=grid))
    return grid


def validate(pool,choices):
    def evaluate(job):
        idx,cell = job
        specs = dict(choices[str(cell)])
        specs['original'] = (*TUNED,0,0)
        specs['prior'] = (*SELECTED[cell[0]][:3],0,0)
        cases = {key:run(cell,'carrier' if key=='prior' else key,spec,TRIALS,
                         5000000+10000*idx,traces=20 if key=='carry' else 1)
                 for key,spec in specs.items()}
        if cell[0]==5:
            cases['original10'] = run(cell,'original',(*TUNED,0,0),TRIALS,
                                      5000000+10000*idx,paired_table=original(10))
        print(cell,{key:case['passes'] for key,case in cases.items()},flush=True)
        return cases
    results = list(pool.map(evaluate,enumerate(CELLS)))
    (OUT/'quantized_validation.json').write_text(json.dumps(results))
    return results


def estimate(results,key,other=None):
    """Probability or paired difference and its Monte Carlo SD across fixed starts."""
    m = len(STARTS)
    strata = []
    for case in results:
        values = [int(t==0) for t in case[key]['times']]
        if other:
            values = [x-int(t==0) for x,t in zip(values,case[other]['times'])]
        strata.extend(values[i::m] for i in range(m))
    variance = sum(stdev(v)**2/len(v) for v in strata)/len(strata)**2
    return mean(map(mean,strata)),sqrt(variance)


def probability_cell(results,key):
    p,sd = estimate(results,key)
    # Keep half-way cases consistent across the individual and comparison tables.
    def rounded(x):
        return Decimal(str(x)).quantize(Decimal('.001'),rounding=ROUND_HALF_UP)
    return r'$%s\,\pm\,%s$'%(rounded(p),rounded(sd))


def exponent_cell(spec):
    # The nonlinear term vanishes at unit slope.
    return '---' if spec[1] == 1 else str(spec[2])


def actuator(request,unit):
    rng = Random(3700)
    forces,errors = [],[]
    error = 0.
    for u in request:
        x = u+error
        sign = rng.choice((-1,1)) if x==0 else (1 if x>0 else -1)
        f = sign*unit*(2 if abs(x)>=1.5*unit else 1)
        error = x-f
        assert abs(error) <= unit+1.e-12
        forces.append(f)
        errors.append(error)
    assert abs(sum(request)-sum(forces)-error)<1e-9
    return forces,errors


def render(results,sweep):
    plots = []

    with (OUT/'quantized_tables.tex').open('w') as f:
        def macro(name,rows):
            print(r'\def'+'\\'+name+'{%',file=f)
            for fields in rows:
                if isinstance(fields,str):
                    print(fields,file=f)
                else:
                    print(' & '.join(fields)+r'\\',file=f)
            print('}',file=f)
        def points(name,xy):
            macro(name,[' '.join('(%.5g,%.5g)'%(x,y) for x,y in xy)])

        rows,compare = [],[]
        keys = ('original10','prior','paired','carrier','carry')
        peak10 = [cases for (fc,_),cases in zip(CELLS,results) if fc==5]
        for (fc,n),cases in zip(CELLS,results):
            if fc!=5 and n==4:
                rows.append(r'\midrule')
            case = cases['carry']
            edge,a,p,g,k = case['spec']
            head = [sig(fc) if n==4 else '',str(n)]
            rows.append(head+[sig(edge),sig(a),exponent_cell(case['spec']),sig(case['seconds'])]+[
                format(cases[key]['passes'],',') for key in ('stepped','quant','carry')])
            if fc==5:
                compare.append([str(n)]+[probability_cell([cases],key) for key in keys])
            plots.append(dict(peak=fc,pairs=n//2,title=f'{n} neurons',
                       later=dict(paths=[v['angle'] for v in case['paths'][1::2]],
                                survivors=case['passes'])))
        compare += [r'\midrule',['Mean']+[probability_cell(peak10,key) for key in keys]]
        macro('qrows',rows)
        for name,key in [('qStepped','stepped'),('qSmooth','quant'),('qCorrected','carry')]:
            passes = sum(row[key]['passes'] for row in results)
            trials = sum(row[key]['trials'] for row in results)
            print(fr'\def\{name}{{{100*passes/trials:.0f}\%}}',file=f)
        macro('qcompare',compare)
        for key in keys:
            delta,sd = estimate(peak10,'carry',key)
            print('peak10',key,probability_cell(peak10,key),
                  'equivalent' if abs(delta)<=sd else 'different')
        # Use the mapping associated with each actual population size.
        ramp = results[CELLS.index((10,4))]['carry']['spec']
        edge,a,p,g,_ = ramp
        def commands(angles):
            requests = [0.]+[max(-2*g,min(2*g,KP*radians(y))) for y in angles]
            return actuator(requests,g)[0][1:]
        decoded = timeline(Carrier(10,(edge,a,p,1.)),'quantized_raster.tex',force=commands)
        (OUT/'quantized_decoded.json').write_text(json.dumps(decoded))
        points('qsweep',[(float(g),100*mean(passes)/TRIALS) for g,passes in sweep.items()])
        best = max(sweep,key=lambda u:sum(sweep[u]))
        assert all(c['carry']['spec'][3]==float(best) for c in results)
        print(r'\def\qbestunit{%s}'%best,file=f)
        print(r'\def\qbestscore{%s}'%(100*mean(sweep[best])/TRIALS),file=f)
    plot_grid(plots,'quantized_grid.tex')


if __name__=='__main__':
    compile_worker()
    with ThreadPoolExecutor(max_workers=5) as pool:
        if '--render' in sys.argv:
            choices = json.loads(CHOICES.read_text())
            sweep = choices.pop('sweep')
        else:
            choices = search(pool)
            sweep = common_unit(pool,choices)
        render(validate(pool,choices),sweep)
