"""Appendix E. Exponential smoothing of the Section 4 decoder, windowed only."""
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from math import degrees, sqrt
import json

import moon_quantized as q
from moon_population import H, KP, OUT, START, STEPS, TUNED
from moon_spikes import sig

PRIMARY = (10,4)
BETAS = (0.,.05,.10,.20,.30,.40,.50,.60,.70)
TRIALS = 10000
DATA = OUT/'smooth_trials.json'


def study():
    q.compile_worker()
    q.original(PRIMARY[0])
    def run(beta):
        # Match the original-gain reference in Section 9 for every beta.
        return q.run(PRIMARY,'original',(*TUNED,0,0),TRIALS,15000000,traces=1,beta=beta)
    with ThreadPoolExecutor(5) as pool:
        main=list(pool.map(run,BETAS))
    # The illustrative pair starts from the highlighted state in Figure 5.
    focus = {beta:q.run(PRIMARY,'original',(*TUNED,0,0),1,15100000,
                        starts=[START],traces=1,beta=beta) for beta in (0.,.50)}
    baseline = q.run(PRIMARY,'original',(*TUNED,0,0),TRIALS,15000000)
    assert baseline['times']==main[0]['times']
    comparison = OUT/'four_neuron_cases.json'
    if comparison.exists():
        ref=json.loads(comparison.read_text())
        assert baseline['times']==ref['all']['originalGain']['times']
        assert focus[0]['times'][0]==ref['window']['originalGain']['times'][0]
    DATA.write_text(json.dumps(dict(cell=PRIMARY,betas=BETAS,main=main,focus=focus)))
    return main,focus


def curve(points,style):
    return r'\draw[%s] '%style+'--'.join('(%.3f,%.3f)'%pt for pt in points)+';'


def staircase(values,x,y):
    """One step at a time, with the displayed value held to the next boundary."""
    pts=[(x(0),y(values[0]))]
    for k,v in enumerate(values[1:],1):
        if y(v)!=pts[-1][1]:
            pts.extend([(x(k),pts[-1][1]),(x(k),y(v))])
    if pts[-1][0]!=x(len(values)-1):
        pts.append((x(len(values)-1),pts[-1][1]))
    return pts


def example(focus):
    """Show a real decoder trace and the resulting paired closed-loop tilts."""
    trace=focus[.5]['paths'][0]
    base=focus[0]['paths'][0]
    assert focus[0]['times'][0]==0 and focus[.5]['times'][0]>0
    scale=degrees(q.original(PRIMARY[0])[1]/(PRIMARY[1]//2))
    raw=[0.]+[n*scale for n in trace['count'][:50]]
    filt=[degrees(f/KP) for f in trace['force'][:51]]
    assert all(abs(.5*y+.5*last-v)<1.e-9 for y,last,v in zip(raw[1:],filt,filt[1:]))
    parts=[r'''\begin{tikzpicture}[x=1bp,y=1bp,yscale=.79,font=\footnotesize,line join=round]
\definecolor{raw}{HTML}{476D9C}
\definecolor{filteredTrace}{HTML}{BD4A10}
\begin{scope}[yshift=171bp]
\node[anchor=west,font=\small\bfseries] at (0,121) {(a) Decoded signal, $\beta=0.50$};
\draw[raw,line width=1.2pt] (217,121)--++(16,0) node[right,text=black] {Raw $y_k$};
\draw[filteredTrace,line width=1.4pt] (298,121)--++(16,0) node[right,text=black] {Filtered $\bar y_k$};
\foreach \t in {0,2,4,6,8,10}{
 \draw[black!13] ({39*\t},0)--++(0,105) node[below,pos=0,text=black] {\t};}
\foreach \v in {-10,-5,0,5}{
 \draw[black!16] (0,{61+5*\v})--++(390,0) node[left,pos=0,text=black] {$\v$};}
\draw[black!35] (0,0) rectangle (390,105);
\node[rotate=90] at (-30,52) {Signal (deg)};
\node at (195,-23) {Readout time (s)};''']
    for data,style in [(raw,'raw,line width=1pt'),(filt,'filteredTrace,line width=1.25pt')]:
        pts=staircase(data,lambda k:39*k*H,lambda v:61+5*v)
        assert min(y for x,y in pts)>=0 and max(y for x,y in pts)<=105
        parts.append(curve(pts,style))
    parts.append(r'''\end{scope}
\node[anchor=west,font=\small\bfseries] at (0,121) {(b) True pole tilt in two trials};
\draw[raw,line width=1.2pt] (217,121)--++(16,0) node[right,text=black] {$\beta=0$};
\draw[filteredTrace,line width=1.4pt] (298,121)--++(16,0) node[right,text=black] {$\beta=0.50$};
\foreach \t in {0,10,20,30,40,50,60}{
 \draw[black!13] ({6.5*\t},0)--++(0,105) node[below,pos=0,text=black] {\t};}
\foreach \v in {-16,-8,0,8,16}{
 \draw[black!16] (0,{52.5+3*\v})--++(390,0) node[left,pos=0,text=black] {$\v$};}
\draw[black!50,dashed] (0,4.5)--(390,4.5) (0,100.5)--(390,100.5);
\draw[black!35] (0,0) rectangle (390,105);
\node[rotate=90] at (-30,52) {Tilt (deg)};
\node at (195,-23) {Elapsed time (s)};''')
    for path,color in ((base,'raw'),(trace,'filteredTrace')):
        pts=[(6.5*k*H,52.5+3*t) for k,t in enumerate(path['angle'])]
        parts.append(curve(pts,color+',line width=1.15pt'))
    parts.append(r'\fill[filteredTrace] (%.3f,%.3f) circle[radius=2.1bp];'%pts[-1])
    parts.append(r'\end{tikzpicture}')
    (OUT/'smooth_example.tex').write_text('\n'.join(parts))


def survival_plot(main):
    """Discrete survival fractions, with no censoring before 60 s."""
    parts=[r'''\begin{tikzpicture}[x=1bp,y=1bp,font=\footnotesize,line join=round]
\foreach \t in {0,10,20,30,40,50,60}{
 \draw[black!13] ({6.5*\t},0)--++(0,173) node[below,pos=0,text=black] {\t};}
\foreach \p in {0,0.25,0.50,0.75,1.00}{
 \draw[black!16] (0,{4+165*\p})--++(390,0) node[left,pos=0,text=black] {\p};}
\draw[black!35] (0,0) rectangle (390,173);
\node[rotate=90] at (-33,86) {Survival probability};
\node at (195,-25) {Elapsed time (s)};''']
    styles=[(0.,'244879','solid'),(.10,'00817B','densely dashed'),
            (.20,'79448B','dash dot'),(.50,'BD4A10','solid'),(.70,'704335','densely dotted')]
    for i,(beta,color,style) in enumerate(styles):
        name='smooth'+'abcde'[i]
        parts.append(r'\definecolor{%s}{HTML}{%s}'%(name,color))
        parts.append(r'\draw[%s,%s,line width=1.4pt] (%d,191)--++(18,0) node[right,text=black] {$\beta=%s$};'%
                     (name,style,5+80*i,sig(beta)))
        case=main[BETAS.index(beta)]
        fail=Counter(case['times'])
        alive=[TRIALS]
        for k in range(1,STEPS+1):
            alive.append(alive[-1]-fail[k])
        assert alive[-1]==case['passes']
        points=staircase(alive,lambda k:390*k/STEPS,lambda v:4+165*v/TRIALS)
        parts.append(curve(points,name+','+style+',line width=1.15pt'))
    parts.append(r'\end{tikzpicture}')
    (OUT/'smooth_survival.tex').write_text('\n'.join(parts))


def render(main,focus):
    assert len(main)==len(BETAS)
    example(focus)
    survival_plot(main)
    with (OUT/'smooth_table.tex').open('w') as f:
        print(r'\def\smoothScores{%',file=f)
        for b,case in zip(BETAS,main):
            trial={'current':case,'base':main[0]}
            delta,se=q.estimate([trial],'current','base')
            diff=r'$%+.3f\,\pm\,%.3f$'%(delta,se) if b else 'Reference'
            delay=1000*H*b/(1-b)
            fields=['%.2f'%b if b else '0',str(int(round(delay,-1 if delay>=100 else 0))),
                    sig(sqrt((1-b)/(1+b))),
                    format(case['passes'],','),q.probability_cell([trial],'current'),diff]
            print(' & '.join(fields)+r'\\',file=f)
        print('}',file=f)


if __name__=='__main__':
    render(*study())
