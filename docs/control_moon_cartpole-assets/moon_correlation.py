"""Appendix C. Run from this directory with Python 3 and a C++17 compiler."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from math import sqrt
from pathlib import Path
import json
import subprocess
import sys

from moon_encoding import channel
import moon_quantized as q
from moon_population import OUT, BINS, GAP, GRID, H, KP, LIMIT, STEPS, TUNED
from moon_pd import M, MP, L, G

HERE = Path(__file__).resolve().parent
WORKER = OUT/'corr_trials'
DATA = OUT/'correlation_windows.json'
TESTS = 100000
RHO = (-.2,-.1,.1,.2)
SETTINGS = [(0.,0)] + [(rho,split) for split,rho in product((0,1),RHO)]
CV = (.10,.20,.40)
CASES = [(0.,0.,0)]+[(sd,rho,mode) for sd in CV for rho,mode in SETTINGS]


def config():
    assert len(q.STARTS)==20
    table,scale=channel(10,*TUNED)
    args=(H,LIMIT,M,MP,L,G,KP,scale/2)
    header=[args,*q.STARTS,*SETTINGS,CV]
    raw=''.join(' '.join(map(str,row))+'\n' for row in header).encode()
    return raw+table


def validate_transform(rows):
    """Check all four means, variances and six correlations in each pattern."""
    assert len(rows)==len(SETTINGS)
    for (rho,split),row in zip(SETTINGS,rows):
        v=list(map(float,row.split()))
        assert len(v)==14 and max(map(abs,v[:4]))<.005
        def cov(i,j):
            return v[4+i*(i+1)//2+j]
        errors=[]
        for i in range(4):
            assert abs(cov(i,i)-1)<.005
            for j in range(i):
                observed=cov(i,j)/sqrt(cov(i,i)*cov(j,j))
                desired=-rho if split and i//2!=j//2 else rho
                errors.append(abs(observed-desired))
        print('Correlation check',rho,split,'max error',max(errors),flush=True)
        assert max(errors)<.005


def simulate(trials=TESTS):
    OUT.mkdir(exist_ok=True)
    subprocess.run(['c++','-std=c++17','-O3','-ffp-contract=off',
                    HERE/'moon_correlation.cpp','-o',WORKER],check=True)
    body=config()
    def run(begin,size):
        args=(begin,size,len(q.STARTS),STEPS,BINS,GAP,GRID,len(SETTINGS),len(CV))
        data=(' '.join(map(str,args))+'\n').encode()+body
        return subprocess.check_output([WORKER],input=data).splitlines()
    validate_transform(run(0,0))
    def batch(begin):
        size=min(250,trials-begin)
        lines=run(begin,size)
        assert len(lines)==size
        return [list(map(int,row.split())) for row in lines]
    cases=[dict(times=[]) for _ in CASES]
    with ThreadPoolExecutor(6) as pool:
        for block in pool.map(batch,range(0,trials,250)):
            for values in block:
                assert len(values)==len(cases)
                for v,case in zip(values,cases):
                    assert 0<=v<=STEPS
                    case['times'].append(v)
            if len(cases[0]['times'])%5000==0:
                print(len(cases[0]['times']),flush=True)
    for spec,case in zip(CASES,cases):
        assert len(case['times'])==trials
        print(spec,case['times'].count(0),flush=True)
    if trials==TESTS:
        DATA.write_text(json.dumps(dict(settings=CASES,cases=cases)))
    return cases


# The independent reference is shared across both correlation patterns.
LEVELS=sorted((0.,*RHO))
COLORS=('244FA2','008578','303846','D96A0D','9C2260')


def survival(case):
    losses=Counter(case['times'])
    alive=[len(case['times'])]
    for k in range(1,STEPS+1):
        alive.append(alive[-1]-losses[k])
    assert alive[-1]==losses[0]
    return alive


def step_curve(values,color):
    points=[(0,values[0])]
    for k,y in enumerate(values[1:],1):
        x=182*k/STEPS
        if y!=points[-1][1]:
            points.extend([(x,points[-1][1]),(x,y)])
    if points[-1][0]<182:
        points.append((182,points[-1][1]))
    style='densely dashed,line width=.7pt' if color==2 else 'line width=.8pt'
    return r'\draw[corr%d,%s] '%(color,style)+'--'.join('(%.3f,%.3f)'%p for p in points)+';'


def survival_plot(rows,mode):
    """Each amplitude has its own independent-probability reference."""
    parts=[r'\begin{tikzpicture}[x=1bp,y=1bp,font=\footnotesize,line join=round]']
    for i,(rho,color) in enumerate(zip(LEVELS,COLORS)):
        label=r'$\rho=%+.2f$'%rho if rho else r'$\rho=0$'
        parts.append(r'\definecolor{corr%d}{HTML}{%s}'%(i,color))
        style='densely dashed' if not rho else 'solid'
        parts.append(r'\draw[corr%d,%s,line width=1.5pt] (%d,340)--++(17,0) node[right,text=black] {%s};'%
                     (i,style,85*i+2,label))
    parts.append(r'''\node[font=\small\bfseries] at (91,317) {(a) Survival probability};
\node[font=\small\bfseries] at (315,317) {(b) Change per 1,000 trials};''')
    for j,sd in enumerate(CV):
        parts.append(r'''\begin{scope}[yshift=%dbp]
\node[rotate=90,font=\small\bfseries] at (-36,44) {$c=%d\%%$};
\foreach \t in {0,10,20,30,40,50,60}{
 \foreach \x in {0,224}{
 \draw[black!12] ({\x+182*\t/60},0)--++(0,88);
 \node[below,inner sep=1.5pt] at ({\x+182*\t/60},0) {\t};}}
\foreach \v in {0.70,0.80,0.90,1.00}{
 \draw[black!14] (0,{230*(\v-0.64)})--++(182,0)
 node[left,pos=0,text=black] {\v};}
\foreach \v in {-10,-5,0,5,10}{
 \draw[black!14] (224,{44+4*\v})--++(182,0)
 node[left,pos=0,text=black] {$\v$};}
\draw[black!35] (0,0) rectangle (182,88) (224,0) rectangle (406,88);'''%
                     (107*(2-j),round(100*sd)))
        series=[survival(rows[sd,rho,mode if rho else 0]) for rho in LEVELS]
        for side in (0,1):
            parts.append(r'\begin{scope}[xshift=%dbp]'%(224*side))
            for i in (0,4,1,3,2):
                if side:
                    values=[44+4000*(n-b)/TESTS for n,b in zip(series[i],series[2])]
                else:
                    values=[230*(n/TESTS-.64) for n in series[i]]
                assert min(values)>=0 and max(values)<=88
                parts.append(step_curve(values,i))
            parts.append(r'\end{scope}')
        parts.append(r'\end{scope}')
    parts.append(r'''\node at (91,-23) {Elapsed time (s)};
\node at (315,-23) {Elapsed time (s)};
\end{tikzpicture}''')
    (OUT/f'corr_survival_{mode}.tex').write_text('\n'.join(parts))


def difference(a,b):
    return q.estimate([{'a':a,'b':b}],'a','b')


def change_plot(rows):
    """Paired changes from zero correlation at the same fluctuation amplitude."""
    parts=[r'\begin{tikzpicture}[x=1bp,y=1bp,font=\footnotesize]']
    markers=('circle','rectangle','rectangle,rotate=45')
    for i,(sd,color) in enumerate(zip(CV,('244FA2','008578','9C2260'))):
        parts.append(r'\definecolor{amp%d}{HTML}{%s}'%(i,color))
        parts.append(r'\node[%s,fill=amp%d,inner sep=2.2pt] at (%d,209) {};'
                     r'\node[anchor=west] at (%d,209) {$c=%d\%%$};'%
                     (markers[i],i,86+96*i,91+96*i,round(sd*100)))
    for mode,title in enumerate(('(a) Equal correlations','(b) Opposite signs')):
        parts.append(r'''\begin{scope}[xshift=%dbp]
\node[font=\small\bfseries] at (91,186) {%s};
\foreach \v in {-8,-4,0,4,8}{
 \draw[black!14] (0,{76+8*\v})--++(182,0) node[left,pos=0,text=black] {$\v$};}
\draw[black!50,dashed] (0,76)--++(182,0);
\draw[black!30] (0,0) rectangle (182,172);'''%(218*mode,title))
        for j,rho in enumerate(RHO):
            x=22.75+45.5*j
            parts.append(r'\node[below] at (%.2f,0) {$%+.2f$};'% (x,rho))
            for i,sd in enumerate(CV):
                mu,se=difference(rows[sd,rho,mode],rows[sd,0,0])
                y=76+8000*mu
                dy=8000*se
                assert dy<y<172-dy
                parts.append(r'''\begin{scope}[xshift=%.2fbp,yshift=%.3fbp,color=amp%d]
\draw[line width=.9pt] (0,-%.3f)--(0,%.3f) (-3,-%.3f)--++(6,0) (-3,%.3f)--++(6,0);
\node[%s,fill,inner sep=2.1pt] at (0,0) {};
\end{scope}'''%(x+10*(i-1),y,i,dy,dy,dy,dy,markers[i]))
        parts.append(r'\end{scope}')
    parts.append(r'''\node[rotate=90] at (-29,86) {Change per 1,000 trials};
\node at (200,-27) {Within-group probability correlation $\rho$};
\end{tikzpicture}''')
    (OUT/'corr_change.tex').write_text('\n'.join(parts))


def render(cases):
    assert len(cases)==len(CASES) and all(len(c['times'])==TESTS for c in cases)
    rows=dict(zip(CASES,cases))
    def prob(case):
        return q.probability_cell([{'test':case}],'test')
    with (OUT/'corr_tables.tex').open('w') as f:
        def emit(s):
            print(s,file=f)
        emit(r'\def\corrreference{%')
        for sd in (0.,*CV):
            row=rows[sd,0,0]
            bounds=r'$0$' if not sd else r'$\pm%d\%%$'%round(100*sqrt(3)*sd)
            emit(r'$%d\%%$ & %s & %s & %s\\'%
                 (round(100*sd),bounds,format(row['times'].count(0),','),prob(row)))
        emit('}')
        for mode,name in enumerate(('equal','opposed')):
            survival_plot(rows,mode)
            emit(r'\def\corr%s{%%'%name)
            for rho in LEVELS:
                within=between='$0$'
                if rho:
                    within='$%+.2f$'%rho
                    between='$%+.2f$'%(-rho if mode else rho)
                values=[prob(rows[sd,rho,mode if rho else 0]) for sd in CV]
                emit(' & '.join([within,between,*values])+r'\\')
            emit('}')
    change_plot(rows)


if __name__=='__main__':
    sources=[HERE/'moon_correlation.cpp',*HERE.glob('moon_*.py')]
    if '--render' in sys.argv and DATA.exists() and all(
            p.stat().st_mtime_ns<=DATA.stat().st_mtime_ns for p in sources):
        stored=json.loads(DATA.read_text())
        assert list(map(tuple,stored['settings']))==CASES
        cases=stored['cases']
    else:
        cases=simulate()
    render(cases)
