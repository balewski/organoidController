"""Fresh paired validation of gain and smoothing in Appendix E.

Run from this directory with python3 moon_gain_validation.py to regenerate the
joint outcome counts. --render uses existing counts when available.
"""
from concurrent.futures import ThreadPoolExecutor
from math import sqrt
import json
import sys

import moon_quantized as q
from moon_population import H, KP, LIMIT, OUT, START, STEPS, TUNED, TWO_SIDED_KP
from moon_smoothing import PRIMARY

TRIALS = 1_000_000
BLOCK = 20_000
# Freeze settings before generating validation trials. The first two
# define the original and retuned unsmoothed references.
SETTINGS = [(KP,0.), (30.,0.), (30.,.01), (30.,.05), (30.,.10), (29.,0.), (31.,0.)]
assert SETTINGS[1] == (TWO_SIDED_KP,0.)
GROUPS = [('single',60_000_000,[START]), ('all',62_000_000,q.STARTS)]
DATA = OUT/'gain_validation.json'


def config():
    return dict(settings=SETTINGS,groups=GROUPS,trials=TRIALS,cell=PRIMARY,
                encoder=TUNED,step=H,steps=STEPS,limit=LIMIT,
                plant=[q.M,q.MP,q.L,q.G],bins=q.BINS,gap=q.GAP,grid=q.GRID)


def study():
    """Each bin records one joint pattern of successes for a fixed start."""
    q.compile_worker()
    q.original(PRIMARY[0])
    assert TRIALS%BLOCK==0 and all(BLOCK%len(starts)==0 for _,_,starts in GROUPS)
    def block(task):
        name,seed,starts,offset = task
        masks = bytearray(BLOCK)
        for i,(gain,beta) in enumerate(SETTINGS):
            case=q.run(PRIMARY,'original',(*TUNED,0,0),BLOCK,seed+offset,
                       starts=starts,beta=beta,gain=gain,traces=1)
            for j,t in enumerate(case['times']):
                if t==0:
                    masks[j] |= 1<<i
        return name,masks
    tasks=[(name,seed,starts,offset) for offset in range(0,TRIALS,BLOCK)
           for name,seed,starts in GROUPS]
    counts={name:[[0]*(1<<len(SETTINGS)) for _ in starts] for name,_,starts in GROUPS}
    with ThreadPoolExecutor(6) as pool:
        for i,(name,masks) in enumerate(pool.map(block,tasks),1):
            rows=counts[name]
            for j,mask in enumerate(masks):
                rows[j%len(rows)][mask]+=1
            if i%10==0:
                print(f'{i}/{len(tasks)} blocks complete',flush=True)
    for rows in counts.values():
        assert all(sum(row)==TRIALS//len(rows) for row in rows)
    DATA.write_text(json.dumps(dict(config=config(),counts=counts),indent=1))
    return counts


def estimate(rows,index,reference=None):
    """Mean and Monte Carlo SE for one setting or a paired difference."""
    total=variance=0.
    for row in rows:
        n=sum(row)
        assert n*len(rows)==TRIALS
        s=ss=0
        for mask,count in enumerate(row):
            d=(mask>>index)&1
            if reference is not None:
                d-=(mask>>reference)&1
            s+=count*d
            ss+=count*d*d
        total+=s/n
        variance+=(ss-s*s/n)/(n*(n-1))
    return total/len(rows),sqrt(variance)/len(rows)


def interval(rows,index,reference):
    """Pointwise normal interval for a change in percentage points."""
    mean,se=estimate(rows,index,reference)
    return tuple(100*x for x in (mean,mean-1.96*se,mean+1.96*se))


def render(counts):
    groups=[counts[name] for name,_,_ in GROUPS]
    table=[r'\newcommand{\gainValidationRows}{%']
    for i in (0,1,5,6,2,3,4):
        gain,beta=SETTINGS[i]
        if i in (5,2):
            table.append(r'\midrule')
        label={0:'Original gain',1:r'\textbf{New baseline}'}.get(
            i,'Nearby gain' if beta==0 else 'Smoothed')
        gain_label=r'$2Mg$' if i==0 else f'{gain:g}'
        cells=[label,gain_label,f'{beta:.2f}']
        for rows in groups:
            p,se=estimate(rows,i)
            cells.extend([f'{p:.3f}',f'{1000*se:.2f}'])
        table.append(' & '.join(cells)+r'\\')
    table.append('}')
    (OUT/'gain_table.tex').write_text('\n'.join(table))

    plot=[r'''\begin{tikzpicture}[x=1bp,y=1bp,font=\footnotesize]
\definecolor{singleStart}{HTML}{285F9A}
\definecolor{allStarts}{HTML}{A33F0F}
\fill[singleStart] (96,135) circle (2.2bp) node[right=3bp,text=black] {Section~\ref{sec:two-sided} start};
\fill[allStarts] (195,133) rectangle ++(4,4);
\node[anchor=west] at (202,135) {20 starts};
\node[anchor=east] at (427,135) {Change [95\% interval]};
\foreach \v in {-4,-3,...,4}{
 \draw[black!14] ({193+26*\v},0)--++(0,122) node[pos=0,below,text=black] {$\v$};}
\draw[black!55] (193,0)--++(0,122);
\draw[black!35] (0,91)--(427,91);
\node at (193,-23) {Change in 60-second survival (percentage points)};''']
    for j,(idx,ref) in enumerate([(1,0),(2,1),(3,1),(4,1)]):
        label='Lower gain' if j==0 else r'$\beta=%.2f$'%SETTINGS[idx][1]
        center=106-30*j
        plot.append(r'\node[anchor=west] at (0,%d) {%s};'%(center,label))
        for rows,dy,color in zip(groups,[6,-6],['singleStart','allStarts']):
            p,lo,hi=interval(rows,idx,ref)
            y=center+dy
            left,x,right=(193+26*v for v in (lo,p,hi))
            assert 76<left<=x<=right<310
            plot.append(fr'\draw[{color},line width=.85pt] ({left:.3f},{y})--({right:.3f},{y})'
                        fr' ({left:.3f},{y-3})--++(0,6) ({right:.3f},{y-3})--++(0,6);')
            mark='circle (1.6bp)' if dy>0 else '++(-1.4,-1.4) rectangle ++(2.8,2.8)'
            plot.append(fr'\fill[{color}] ({x:.3f},{y}) {mark};')
            plot.append(r'\node[anchor=east,%s] at (427,%d) {$%+.2f\ [ %+.2f, %+.2f ]$};'
                        %(color,y,p,lo,hi))
    plot.append(r'\end{tikzpicture}')
    (OUT/'gain_changes.tex').write_text('\n'.join(plot))


def load_or_run():
    sources=('moon_trials.cpp','moon_quantized.py','moon_encoding.py',
             'moon_population.py','moon_pd.py','moon_carrier.py')
    if '--render' in sys.argv and DATA.exists() and all(
            (q.HERE/name).stat().st_mtime<=DATA.stat().st_mtime for name in sources):
        saved=json.loads(DATA.read_text())
        if saved['config']==json.loads(json.dumps(config())):
            return saved['counts']
    return study()


if __name__=='__main__':
    render(load_or_run())
