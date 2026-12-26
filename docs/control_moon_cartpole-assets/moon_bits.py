"""Gray-code differential control with four force levels. Use --search to repeat tuning."""
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal, ROUND_HALF_UP
from itertools import product
from math import degrees, radians
from pathlib import Path
from random import Random
from statistics import mean
import json
import subprocess
import sys

from moon_pd import M, MP, L, G, initial_states, acceleration
from moon_population import (P0, probability, H, BINS, GAP, DT, KP, LIMIT, STEPS,
                             OUT, START, RATES, count_law)
from moon_spikes import sig

HERE = Path(__file__).resolve().parent
WORKER = OUT/'bit_trials'
STARTS = initial_states()


def bit_probabilities(peak):
    high = probability(peak)
    return high,P0**2/high


# The ramp and the word assignment study use the 10 Hz reference case.
HIGH,LOW = bit_probabilities(10)
WORDS = ((0,1,3,2),(0,1,2,3),(0,3,1,2))
LEVELS = (-2,-1,1,2)
COPIES = (1,2,3)
TESTS = 10000


def compile_worker():
    OUT.mkdir(exist_ok=True)
    subprocess.run(['c++','-std=c++17','-O3','-ffp-contract=off',
                    HERE/'moon_bits.cpp','-o',WORKER],check=True)


def run(copies,specs,n,seed,starts=STARTS,traces=0,peak=10,gain=KP):
    args=(copies,n,len(starts),STEPS,BINS,GAP,seed,traces,H,LIMIT,M,MP,L,G,gain,*bit_probabilities(peak))
    rows=[args,*starts]+[(g,radians(e),a,p,c,*(tie or [0])) for g,e,a,p,c,*tie in specs]
    data=''.join(' '.join(map(str,row))+'\n' for row in rows)
    lines=subprocess.check_output([WORKER],input=data,text=True).splitlines()
    if not traces:
        assert len(lines)==len(specs)
        return [tuple(map(int,line.split())) for line in lines]
    assert len(specs)==1 and len(lines)==n
    g,_,_,_,code=specs[0][:5]
    paths=[]
    for i in range(traces):
        *values,lines[i]=lines[i].split()
        angle,force,bits=[list(map(float,values[j::3])) for j in range(3)]
        assert len(force)==len(bits)==len(angle)-1==(int(lines[i]) or STEPS)
        t,w=starts[i%len(starts)]
        assert t==angle[0] and abs(force[0])==g
        for j,f in enumerate(force):
            if j:
                assert f==g*LEVELS[WORDS[code].index(int(bits[j-1]))]
            t,w=t+H*w,w+H*acceleration(t,w,f)
            assert abs(t-angle[j+1])<1e-8
        assert (abs(t)>LIMIT)==bool(int(lines[i]))
        paths.append(dict(angle=list(map(degrees,angle)),force=force,word=list(map(int,bits))))
    times=list(map(int,lines))
    return dict(spec=specs[0],trials=n,times=times,paths=paths,passes=times.count(0),
                seconds=mean(H*(k or STEPS) for k in times))


def search(pool,sizes=COPIES):
    def rank(copies,specs,n,seed):
        specs=sorted(set(specs))
        batches=[specs[i:i+4] for i in range(0,len(specs),4)]
        scores=[v for group in pool.map(lambda ss:run(copies,ss,n,seed),batches) for v in group]
        ranked=sorted(zip(specs,scores),key=lambda item:item[1],reverse=True)
        print(copies,len(specs),n,ranked[:4],flush=True)
        return ranked
    history={}
    for copies,carry in product(sizes,(False,True)):
        scales=(1.,1.4,1.8,2.2,2.6,3.,3.5,4.,5.,6.)
        if carry:
            specs=[(g,e,a,p,c) for g,e,(a,p),c in product(scales,(5,6,7,8,10,12),
                   ((.4,2),(.6,2),(.8,2),(.5,3),(.7,3),(1.,2)),range(3))]
        else:
            specs=list(product(scales,(1,2,3,4,5,6,8,10),(0,),(0,),range(3)))
        first=rank(copies,specs,60,20000000)
        # Keep candidates from each labeling before comparing their winners.
        leaders=[s for c in range(3) for s in [r[0] for r in first if r[0][-1]==c][:12]]
        second=rank(copies,leaders,600,21000000)
        refined=[]
        for c in range(3):
            for g,e,a,p,_ in [r[0] for r in second if r[0][-1]==c][:2]:
                for dg,de,da in product((-.2,0,.2),(-.5,0,.5),(-.1,0,.1) if carry else (0,)):
                    if a+da<=1:
                        refined.append((round(g+dg,2),e+de,round(a+da,2),p,c))
        third=rank(copies,refined,600,22000000)
        finalists=[s for c in range(3) for s in [r[0] for r in third if r[0][-1]==c][:3]]
        last=rank(copies,finalists,3000,23000000)
        history[str((copies,carry))]=[first,second,third,last]
        (OUT/'bit_search.json').write_text(json.dumps(history))
    return history


def practical(pool,sizes=COPIES):
    # Compare integer angle scales near the Gray finalists.
    results={}
    for copies in sizes:
        if copies==1:
            scales=(2.4,2.7,3.,3.3)
            curves=((.65,3),(.75,3),(.85,3),(.75,2))
        elif copies==2:
            scales=(2.4,2.6,2.8,3.)
            curves=((.4,2),(.5,2),(.6,2),(.5,3))
        else:
            scales=(2.4,2.6,2.8,3.)
            curves=((.35,2),(.40,2),(.45,2),(.50,3))
        specs=[(g,e,a,n,0,tie) for g,e,(a,n),tie in product(scales,(9,10,11,12),curves,(0,1))]
        def rank(candidates,n,seed):
            def test(spec):
                return spec,run(copies,[spec],n,seed)[0]
            return sorted(pool.map(test,candidates),key=lambda v:v[1],reverse=True)
        first=rank(specs,400,24000000)
        best=[s for tie in (0,1) for s in [s for s,_ in first if s[-1]==tie][:5]]
        last=rank(best,3000,25000000)
        results[copies]=[first,last]
        print(copies,last,flush=True)
        (OUT/'bit_practical.json').write_text(json.dumps(results))
    return results

# G (N), full-scale angle (degrees), slope, exponent, labeling, weak tie flag.
SELECTED = {1:(3.,10,.75,2,0,1),2:(2.8,10,.5,3,0,1),3:(2.8,12,.40,2,0,1)}
# Re-tuned within +-20% at 5 Hz (KP = 1.2 * 2Mg, E = -20%, alpha = +20%) to offset bit-error attenuation.
SELECTED_5HZ = {1:(3.,8.,.90,2,0,1),2:(2.8,8.,.60,3,0,1),3:(2.8,9.6,.48,2,0,1)}
GAIN_5HZ = 1.2*KP
DIRECT = {1:(2.2,5.5,0,0,1),2:(2.,6.5,0,0,0),3:(2.,6.5,0,0,0)}


def validate(pool):
    jobs={}
    for peak,copies in product(RATES,COPIES):
        spec=SELECTED_5HZ[copies] if peak==5 else SELECTED[copies]
        gain=GAIN_5HZ if peak==5 else KP
        variants=dict(selected=spec)
        if peak==10:
            variants.update(fair=(*spec[:-1],0),direct=DIRECT[copies],
                            binary=(*spec[:4],1,0),parity=(*spec[:4],2,0))
        for name,v in variants.items():
            jobs[peak,copies,name]=pool.submit(run,copies,[v],TESTS,26000000,STARTS,1,peak,gain)
        jobs[peak,copies,'start']=pool.submit(run,copies,[spec],1000,27000000,[START],10,peak,gain)
    results={rate:{k:{} for k in COPIES} for rate in RATES}
    for (peak,k,name),job in jobs.items():
        r=results[peak][k][name]=job.result()
        print(peak,k,name,r['passes'],r['seconds'],flush=True)
    (OUT/'bit_validation.json').write_text(json.dumps(results))
    return results


def raster(spec):
    """Prescribed tilt with four independent, bin-by-bin Bernoulli streams."""
    from moon_spikes import cart_poses
    g,e,a,p,code,tie=spec
    assert code==0 and tie==1
    def tilt(t):
        return max(-10.,min(10.,20-2*t))
    spikes=[[] for _ in range(4)]
    ready=[0]*4
    streams=[Random(3284+j) for j in range(4)]
    coins=Random(777)
    levels=[[],[]]
    decoded=[]
    error=0.
    for window in range(100):
        total=0.
        sent=set()
        counts=[0]*4
        for i in range(window*BINS,(window+1)*BINS):
            theta=tilt(DT*i)
            z=min(1.,abs(theta)/e)
            target=KP*radians(e)*(a*z+(1-a)*z**p)
            u=min(2*g,target)*(1 if theta>=0 else -1)
            x=u+error
            sign=coins.choice([-1,1]) if x==0 else (1 if x>0 else -1)
            level=sign*(2 if abs(x)>=1.5*g else 1)
            word=WORDS[code][LEVELS.index(level)]
            sent.add(word)
            total+=x-g*level
            for j,stream in enumerate(streams):
                bit=1-j//2
                value=(word>>bit)&1
                if j%2==0: levels[j//2].append(value)
                prob=HIGH if value==j%2 else LOW
                if ready[j]<=i and stream.random()<prob:
                    counts[j]+=1
                    spikes[j].append(i*DT)
                    ready[j]=i+GAP
        error=total/BINS
        assert abs(error)<=g+1.e-10
        sign=coins.randrange(2) if counts[1]==counts[0] else int(counts[1]>counts[0])
        small=int(counts[3]>=counts[2])
        word=2*sign+small
        decoded.append((g*LEVELS[WORDS[code].index(word)],len(sent)>1,word in sent))
    with (OUT/'bit_raster.tex').open('w') as f:
        def emit(s):
            print(s,file=f)
        emit(r'''\begin{tikzpicture}[x=1bp,y=1bp,font=\footnotesize,line join=round]
\definecolor{ink}{HTML}{20394A}
\definecolor{bankA}{HTML}{007C82}
\definecolor{bankB}{HTML}{BF4D13}
\definecolor{command}{HTML}{2858A0}
\foreach \lo/\hi in {0/62,195/260}{
 \fill[bankA!5] (0,\lo) rectangle (95,\hi);
 \fill[ink!3] (95,\lo) rectangle (285,\hi);
 \fill[bankB!5] (285,\lo) rectangle (380,\hi);
 \foreach \t in {0,10,20}{\draw[black!18] ({19*\t},\lo)--({19*\t},\hi);}
 \foreach \t in {5,15}{\draw[black!45,dashed] ({19*\t},\lo)--({19*\t},\hi);}}
\node[font=\footnotesize\bfseries,text=bankA] at (47.5,253) {Hold $+10^\circ$};
\node[font=\footnotesize\bfseries,text=ink] at (190,253) {Linear ramp through upright};
\node[font=\footnotesize\bfseries,text=bankB] at (332.5,253) {Hold $-10^\circ$};
\foreach \t in {0,5,10,15,20}{\node[below] at ({19*\t},0) {\t};}
\node at (190,-21) {Time (s)};
\foreach \letter/\y in {a/232,b/179,c/52}{
 \node[font=\small\bfseries,text=ink] at (-42,\y) {(\letter)};}
\node[align=center,text=ink] at (-42,211) {True tilt\\$\theta$ ($^\circ$)};
\node[align=center,text=command] at (-42,31) {Decoded\\force (N)};
\foreach \y/\v in {195/-10,211/0,227/10,1/-6,16/-3,46/3,61/6}{
 \draw[black!14] (0,\y)--(380,\y);
 \node[left] at (0,\y) {$\v$};}
\draw[ink!65,dashed] (0,31)--(380,31) node[left,pos=0] {$0$};
\draw[ink,line width=1.35pt] (0,227)--(95,227)--(285,195)--(380,195);
\node[anchor=west,font=\footnotesize\bfseries,text=bankA] at (0,179) {Sign bit $S$};
\node at (204,179) {$S=0$: negative \qquad $S=1$: positive};
\node[anchor=west,font=\footnotesize\bfseries,text=bankB] at (0,120) {Magnitude bit $W$};
\node at (204,120) {$W=0$: $2G$ \qquad $W=1$: $G$};''')
        cart_poses(emit,tilt)
        for j,train in enumerate(spikes):
            y=(160,141,101,82)[j]
            col='bankA' if j<2 else 'bankB'
            row=levels[j//2]
            start=0
            for k in range(1,len(row)+1):
                if k==len(row) or row[k]!=row[start]:
                    if row[start]==j%2:
                        emit(r'\fill[%s!18] (%.3f,%d) rectangle (%.3f,%d);'%
                             (col,start*DT*19,y-7,k*DT*19,y+7))
                    start=k
            label=('S','W')[j//2]
            emit(r'\node[left,text=%s] at (-31,%d) {$%s_%d$};'%(col,y,label,j%2))
            emit(r'''\begin{scope}[color=%s,yshift=%dbp]
\draw[thick] (-28,4)--(-22,0)--(-28,-4) (-22,0)--(-29,0)
(-19,0)--(-7,0)--(-4,3) (-7,0)--(-4,-3);
\filldraw[fill=white,thick] (-20,0) circle[radius=3.5bp];
\fill (-20,0) circle[radius=1.3bp];
\draw[opacity=.35] (0,0)--(380,0);'''%(col,y))
            for t in train:
                emit(r'\draw[line width=.7pt] (%.3f,-4.8)--++(0,9.6);'%(19*t))
            emit(r'\end{scope}')
        for k,(force,mixed,correct) in enumerate(decoded,1):
            style='draw=ink,fill=white' if mixed else ('command' if correct else 'bankB')
            emit(r'\filldraw[%s] (%.2f,%.2f) circle[radius=1.4bp];'%(style,19*H*k,31+5*force))
        emit(r'\end{tikzpicture}')


def fmt(x):
    return str(Decimal(str(x)).quantize(Decimal('.001'),rounding=ROUND_HALF_UP))


def render(results):
    from moon_spikes import population_paths
    from moon_quantized import probability_cell as cell_for_cases
    def cell(r,key):
        return cell_for_cases([r],key)
    raster(SELECTED[1])
    titles = {4*k:f'{4*k} neurons' for k in COPIES}
    population_paths({(peak,4*k):results[peak][k]['start']
                      for peak,k in product(RATES,COPIES)},'bit_paths.tex',column_titles=titles)
    def law(p,k):
        single = count_law(p)
        if k!=2:
            return single
        # The eight-neuron decoder sums two independent counts on each side.
        pooled = [0.]*(2*len(single)-1)
        for i,a in enumerate(single):
            for j,b in enumerate(single):
                pooled[i+j] += a*b
        assert abs(sum(pooled)-1)<1e-10
        return pooled
    with (OUT/'bit_tables.tex').open('w') as f:
        def rows(name,records):
            print(r'\def\%s{%%'%name,file=f)
            for index,fields in enumerate(records):
                if name in ('bitErrors','bitScores') and index and fields[0]:
                    print(r'\midrule',file=f)
                print(' & '.join(fields)+r'\\',file=f)
            print('}',file=f)
        def vote(v,k):
            return v if k!=3 else v*v*(3-2*v)
        terms=[]
        for peak,k in product(RATES,COPIES):
            hi,lo=(law(p,k) for p in bit_probabilities(peak))
            tied=sum(x*y for x,y in zip(hi,lo))
            wrong=sum(x*sum(lo[i+1:]) for i,x in enumerate(hi))
            sign=vote(wrong+.5*tied,k)
            sizes=[vote(m,k) for m in (wrong,wrong+tied)]
            errors=[sign+size-sign*size for size in sizes]
            terms.append([sig(peak) if k==1 else '',str(4*k),fmt(sign),
                          *map(fmt,sizes),*map(fmt,errors)])
        rows('bitErrors',terms)
        rows('bitRules',[[title]+[cell(results[10][k],key) for k in COPIES] for title,key in (
            ('Direct threshold','direct'),('Parity, fair ties','parity'),
            ('Binary, fair ties','binary'),('Gray, fair ties','fair'),
            ('Gray, weak on ties','selected'))])
        rows('bitScores',[[sig(peak) if k==1 else '',str(4*k),rule,
             format(results[peak][k]['selected']['passes'],','),
             sig(results[peak][k]['selected']['seconds']),cell(results[peak][k],'selected')]
             for peak in RATES
             for k,rule in zip(COPIES,('One pair per bit','Sum counts','Majority vote'))])


if __name__=='__main__':
    compile_worker()
    with ThreadPoolExecutor(6) as pool:
        if '--search' in sys.argv:
            search(pool)
            practical(pool)
        render(validate(pool))
