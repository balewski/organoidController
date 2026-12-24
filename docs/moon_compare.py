"""Four neurons at 10 Hz. Run after moon_quantized.py --render for the report."""
from concurrent.futures import ThreadPoolExecutor
import json
from math import radians

import moon_quantized as q
import moon_one_sided as one
from moon_carrier import SELECTED
from moon_population import H, KP, OUT, START, STEPS, TRIALS, TUNED
from moon_spikes import sig, population_paths

CELL = (10,4)
NAMES = dict(two='Two-sided',one='One-sided',pool='Carrier',four='Four forces')
COLORS = dict(two='2858A0',one='80518A',pool='007C82',four='BF4D13')
SPEC = json.loads(q.CHOICES.read_text())[str(CELL)]['carry']
EDGE, SLOPE, POWER, UNIT, _ = SPEC
CARRIER = SELECTED[10][:3]
assert SPEC == [6,.5,3,5.,0] and CARRIER == (7,.5,3)
TESTS = 10000


def simulate():
    specs = dict(two=('original',(*TUNED,0,0)),one=('original',(*one.SELECTED,0,0)),
                 pool=('carrier',(*CARRIER,0,0)),four=('carry',SPEC),
                 poolSix=('carrier',(*SPEC[:3],0,0)),fourSeven=('carry',(*CARRIER,UNIT,0)))
    other = one.channel(10,one.SELECTED)
    def task(job):
        group,key = job
        method,spec = specs[key]
        runs,seed,starts,traces = sets[group]
        return q.run(CELL,method,spec,runs,seed,starts,traces,
                     paired_table=other if key=='one' else None)
    mirror = tuple(-x for x in START)
    sets = dict(all=(TESTS,15000000,q.STARTS,0),
                window=(TRIALS,15100000,[START],10),
                mirror=(TRIALS,15300000,[mirror],10))
    sets['check'] = (TESTS,15400000,q.STARTS,0)
    jobs = [(s,k) for s in sets for k in (specs if s in ('all','check') else NAMES)]
    results = {s:{} for s in sets}
    with ThreadPoolExecutor(5) as pool:
        for (s,k),row in zip(jobs,pool.map(task,jobs)):
            results[s][k] = row
            print(s,k,row['passes'],round(row['seconds'],3))
        choices = json.loads(q.CHOICES.read_text())
        for n in (8,12):
            spec = choices[str((10,n))]['carry']
            for group in ('all','window'):
                results[group][str(n)] = q.run((10,n),'carry',spec,*sets[group])
    for a,b in [('four','pool'),('four','poolSix'),('fourSeven','pool'),('poolSix','pool'),
                ('four','fourSeven'),('four','two'),('two','pool'),('two','one')]:
        print(a,b,q.estimate([results['all']],a,b))
    for k in ('four','two','pool'):
        print('check vs',k,q.estimate([results['check']],'fourSeven',k))
    (OUT/'four_neuron_cases.json').write_text(json.dumps(results))
    return results


def curve(points,style):
    return r'\draw[%s] '%style+'--'.join('(%.3f,%.3f)'%p for p in points)+';'


def draw_actuator():
    """Apply each count to the *following* interval, including the random startup."""
    decoded = json.loads((OUT/'quantized_decoded.json').read_text())
    assert len(decoded)==100
    request = [0.]+[max(-2*UNIT,min(2*UNIT,KP*radians(y))) for y in decoded[:-1]]
    forces,errors = q.actuator(request,UNIT)
    parts = [r'''\begin{tikzpicture}[x=1bp,y=1bp,font=\footnotesize,line join=round]
\foreach \t in {0,5,10,15,20}{
 \draw[black!18] ({19*\t},0)--++(0,52) ({19*\t},74)--++(0,92);
 \node[below] at ({19*\t},0) {\t};}
\foreach \v in {-10,-5,0,5,10}{
 \draw[black!18] (0,{120+4.6*\v})--++(380,0);
 \node[left] at (0,{120+4.6*\v}) {$\v$};}
\foreach \v in {-5,0,5}{
 \draw[black!18] (0,{26+5.2*\v})--++(380,0);
 \node[left] at (0,{26+5.2*\v}) {$\v$};}
\draw[black!55,dashed] (0,26)--++(380,0) (0,120)--++(380,0);
\node at (190,-22) {Time (s)};
\node[rotate=90] at (-31,120) {Force (N)};
\node[rotate=90] at (-31,26) {Error (N)};
\foreach \x/\col/\name in {52/blue!65!black/Applied force,165/orange!90!black/Limited request,287/teal!80!black/Carried error}{
 \draw[\col,line width=1.3pt] (\x,181)--++(15,0) node[right,text=black]{\name};}''']
    for values,offset,scale,color in [(forces,120,4.6,'blue!65!black'),
            (request,120,4.6,'orange!90!black'),(errors,26,5.2,'teal!80!black')]:
        parts.append(curve(((19*H*j,offset+scale*v) for i,v in enumerate(values)
                            for j in (i,i+1)),color+',line width=.8pt'))
    (OUT/'four_force_trace.tex').write_text('\n'.join(parts+[r'\end{tikzpicture}']))


def draw_paths(results,panels,filename):
    """First ten runs from the highlighted start. Each dot is one plant state."""
    parts=[r'\begin{tikzpicture}[x=1bp,y=1bp,font=\footnotesize]']
    for i,(scenario,key,title) in enumerate(panels):
        case = results[scenario][key]
        row,col = divmod(i,2)
        parts.append(r'''\begin{scope}[xshift=%dbp,yshift=%dbp]
\node[font=\small\bfseries] at (95,148) {%s};
\foreach \t in {0,10,20,30,40,50,60}{
 \draw[black!12] ({190*\t/60},0)--++(0,135);
 \node[below] at ({190*\t/60},0) {\t};}
\foreach \v in {-16,0,16}{\node[left] at (0,{64+3.2*\v}) {$\v$};}
\draw[black!55,dashed] (0,12.8)--++(190,0) (0,115.2)--++(190,0);
\draw[black!30] (0,64)--++(190,0);
\draw[black!35] (0,0) rectangle (190,135);
\node[font=\footnotesize\bfseries] at (95,126) {%s / 1,000 survived};'''%
                     (224*col,-180*row,title,format(case['passes'],',')))
        parts.append(r'\node[inner sep=0pt] at (0,0) {\pdfliteral{q 1 J 1 j')
        for j,path in enumerate(case['paths'][::-1]):
            parts.append('0.77 0.25 0.06 RG .8 w' if j==9 else '0.20 0.47 0.63 RG .44 w')
            for k,t in enumerate(path['angle']):
                x,y = k*190/STEPS,64+3.2*t
                assert 0<y<119
                parts.append('%.3f %.3f m %.3f %.3f l'%(x,y,x+.001,y))
            parts.append('S')
        parts.append(r'Q}};\end{scope}')
    parts.append(r'''\node at (204,%d) {Elapsed time (s)};
\node[rotate=90] at (-35,%d) {Pole angle $\theta$ (deg)};
\end{tikzpicture}'''%(-26-180*row,64-90*row))
    (OUT/filename).write_text('\n'.join(parts))


def draw_survival(cases):
    parts=[r'''\begin{tikzpicture}[x=1bp,y=1bp,font=\footnotesize,line join=round]
\foreach \t in {0,10,20,30,40,50,60}{
 \draw[black!15] ({6.2*\t},0)--++(0,160);
 \node[below] at ({6.2*\t},0) {\t};}
\foreach \y/\v in {0/0.60,40/0.70,80/0.80,120/0.90,160/1.00}{
 \draw[black!15] (0,\y)--++(372,0);
 \node[left] at (0,\y) {$\v$};}
\node[rotate=90] at (-39,80) {Fraction still inside cone};
\node at (186,-23) {Elapsed time (s)};''']
    for i,key in enumerate(NAMES):
        style = ('solid','densely dashed','dash dot','solid')[i]
        parts.append(r'\definecolor{%s}{HTML}{%s}'%(key,COLORS[key]))
        parts.append(r'\draw[%s,%s,line width=1.35pt] (%d,178)--++(17,0) node[right,text=black] {%s};'%
                     (key,style,7+93*i,NAMES[key]))
        case=cases[key]
        losses = [0]*(STEPS+1)
        for step in case['times']:
            if step: losses[step]+=1
        path = [(0,160)]
        alive=case['trials']
        for k in range(1,STEPS+1):
            x=k*372/STEPS
            if losses[k]:
                path.append((x,path[-1][1]))
            alive-=losses[k]
            path.append((x,400*(alive/case['trials']-.60)))
        assert alive==case['passes'] and path[-1][1]>=0
        parts.append(curve(path,key+','+style+',line width=1.15pt'))
    (OUT/'four_survival.tex').write_text('\n'.join(parts+[r'\end{tikzpicture}']))


def render(results):
    draw_actuator()
    sizes = {4:'four',8:'8',12:'12'}
    population_paths({n:results['window'][key] for n,key in sizes.items()},'four_timing.tex')
    draw_paths(results,[('window',key,'(%s) %s'%(letter,name))
                        for letter,(key,name) in zip('abcd',NAMES.items())],'four_paths.tex')
    draw_survival(results['all'])
    def macro(name,rows):
        print(r'\def\%s{%%'%name,file=f)
        for fields in rows:
            print(' & '.join(fields)+r'\\',file=f)
        print('}',file=f)
    with (OUT/'four_tables.tex').open('w') as f:
        first=results['all']
        macro('pooledSizes',[[str(n),sig(first[key]['spec'][0]),str(2*n),
                              format(first[key]['passes'],','),sig(first[key]['seconds']),
                              q.probability_cell([first],key)] for n,key in sizes.items()])
        macro('fourTiming',[[name]+[str(results[s][key]['passes']) for s in ('window','mirror')]
                            for key,name in NAMES.items()])
        check=results['check']
        macro('fourScores',[[name,format(first[k]['passes'],','),sig(first[k]['seconds']),
                             q.probability_cell([first],k)] for k,name in NAMES.items()])
        macro('fourMatch',[[edge,q.probability_cell([check],x),q.probability_cell([check],y),
                            r'$%.3f\pm%.3f$'%q.estimate([check],y,x)]
                           for edge,x,y in [('6.0','poolSix','four'),('7.0','pool','fourSeven')]])
        for name,series,x,y in [('vsTwo',first,'four','two'),('vsCarrier',first,'four','pool'),
                                ('vsSix',check,'fourSeven','four'),('checkTwo',check,'fourSeven','two')]:
            print(r'\def\%s{$%.3f\pm%.3f$}'%((name,)+q.estimate([series],x,y)),file=f)


if __name__=='__main__':
    q.compile_worker()
    render(simulate())
