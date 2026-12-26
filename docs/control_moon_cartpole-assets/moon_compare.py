"""Quantized carrier sweep and five-controller comparison at 10 Hz. Run after moon_quantized.py --render for the report."""
from concurrent.futures import ThreadPoolExecutor
import json
from math import radians

import moon_bits as bits
import moon_quantized as q
import moon_one_sided as one
from moon_carrier import SELECTED
from moon_population import H, KP, OUT, START, STEPS, TRIALS, TUNED, TWO_SIDED_KP
from moon_spikes import sig, population_paths

CELL = (10,4)
CARRIER_CELL = (5,4)  # f_c = 5.0 Hz gives 0--10 Hz, matching the 10 Hz peak budget.
NAMES = dict(two='Two-sided differential',one='One-sided differential',pool='Pooled carrier',
             four='Quantized carrier',bits='Gray-code differential')
COLORS = dict(two='2858A0',one='80518A',pool='007C82',four='BF4D13',bits='9D205D')
SPEC = json.loads(q.CHOICES.read_text())[str(CARRIER_CELL)]['carry']
EDGE, SLOPE, POWER, UNIT, _ = SPEC
CARRIER = SELECTED[5][:3]
assert SPEC == [8,1.,2,5.,0] and CARRIER == (7,.6,2)
TESTS = 10000


# The focused study reuses the 10 Hz-peak (f_c = 5.0 Hz), four-neuron trials.
POOLED = {cell:('four' if cell==CARRIER_CELL else str(cell)) for cell in q.CELLS}


def simulate():
    specs = dict(two=('original',(*TUNED,0,0)),one=('original',(*one.SELECTED,0,0)),
                 pool=('carrier',(*CARRIER,0,0)),four=('carry',SPEC),
                 poolEight=('carrier',(*SPEC[:3],0,0)),fourSeven=('carry',(*CARRIER,UNIT,0)))
    other = one.channel(10,one.SELECTED)
    def task(job):
        group,key = job
        runs,seed,starts,traces = sets[group]
        if key=='bits':
            # Match Section 8, which uses independent streams from the count encoders.
            seed = dict(all=26000000,window=27000000,mirror=27100000)[group]
            peak,neurons = CELL
            assert neurons==4
            return bits.run(1,[bits.SELECTED[1]],runs,seed,starts,max(1,traces),peak)
        # Keep an original-gain reference for the paired comparison and Appendix E.
        method,spec = specs['two' if key=='originalGain' else key]
        cell = CARRIER_CELL if key in ('pool','four','poolEight','fourSeven') else CELL
        return q.run(cell,method,spec,runs,seed,starts,traces,
                     paired_table=other if key=='one' else None,
                     gain=TWO_SIDED_KP if key=='two' else KP)
    mirror = tuple(-x for x in START)
    sets = dict(all=(TESTS,15000000,q.STARTS,0),
                window=(TRIALS,15100000,[START],10),
                mirror=(TRIALS,15300000,[mirror],10))
    sets['check'] = (TESTS,15400000,q.STARTS,0)
    jobs = [(group,key) for group in sets for key in (specs if group=='check' else NAMES)]
    jobs += [('all','poolEight'),('all','fourSeven')]
    jobs += [(group,'originalGain') for group in ('all','window')]
    results = {s:{} for s in sets}
    with ThreadPoolExecutor(5) as pool:
        for (s,k),row in zip(jobs,pool.map(task,jobs)):
            results[s][k] = row
            print(s,k,row['passes'],round(row['seconds'],3))
        choices = json.loads(q.CHOICES.read_text())
        extra = {(group,key):pool.submit(q.run,cell,'carry',choices[str(cell)]['carry'],*sets[group])
                 for cell,key in POOLED.items() if cell!=CARRIER_CELL for group in ('all','window')}
        for (group,key),job in extra.items():
            results[group][key] = job.result()
            print(group,key,results[group][key]['passes'])
    for a,b in [('four','pool'),('four','poolEight'),('fourSeven','pool'),('poolEight','pool'),
                ('four','fourSeven'),('two','four'),('two','one'),('two','pool')]:
        print(a,b,q.estimate([results['all']],a,b))
    for k in ('fourSeven','two','pool','poolEight'):
        print('check four vs',k,q.estimate([results['check']],'four',k))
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


def angle_dots(paths,width,center,scale,ink,highlight):
    # Coordinates in PDF points relative to the lower left of the current panel.
    assert len(paths)==10
    dots=[r'\node[inner sep=0pt] at (0,0) {\pdfliteral{q 1 J 1 j']
    for j,path in reversed(list(enumerate(paths))):
        dots.append(ink if j else highlight)
        for k,t in enumerate(path['angle']):
            x,y = k*width/STEPS,center+scale*t
            assert 0<y<2*center
            dots.append('%.3f %.3f m %.3f %.3f l'%(x,y,x+.001,y))
        dots.append('S')
    return dots+['Q}};']


def draw_paths(results,panels,filename):
    """First ten runs from the highlighted start. Each dot is one plant state."""
    parts=[r'\begin{tikzpicture}[x=1bp,y=1bp,font=\footnotesize]']
    for i,(scenario,key,title) in enumerate(panels):
        case = results[scenario][key]
        row,col = divmod(i,3)
        x = 145*col+72.5*row
        parts.append(r'''\begin{scope}[xshift=%.1fbp,yshift=%dbp]
\node[font=\footnotesize\bfseries] at (63,133) {%s};
\foreach \t in {0,10,20,30,40,50,60}{
 \draw[black!12] ({126*\t/60},0)--++(0,120);
 \node[below] at ({126*\t/60},0) {\t};}
\draw[black!55,dashed] (0,10)--++(126,0) (0,106)--++(126,0);
\draw[black!30] (0,58)--++(126,0);
\draw[black!35] (0,0) rectangle (126,120);
\node[font=\footnotesize\bfseries] at (63,114) {%s / 1,000 survived};'''%
                     (x,-162*row,title,format(case['passes'],',')))
        if not col:
            parts.append(r'\foreach \v in {-16,0,16}{\node[left] at (0,{58+3*\v}) {$\v$};}')
        parts.extend(angle_dots(case['paths'],126,58,3,
                               '0.20 0.47 0.63 RG .44 w','0.77 0.25 0.06 RG .8 w'))
        parts.append(r'\end{scope}')
    parts.append(r'''\node at (208,-188) {Elapsed time (s)};
\node[rotate=90] at (-34,-23) {Pole angle $\theta$ (deg)};
\end{tikzpicture}''')
    (OUT/filename).write_text('\n'.join(parts))


def angle_insets(window,cases):
    # Keep both insets clear of the five survival curves and the parent axes.
    parts=[r'''\begin{scope}[font=\scriptsize]
\filldraw[fill=white,draw=black!20,rounded corners=3bp] (4,6) rectangle (241,106);
\node[rotate=90] at (11,56) {Tilt $\theta$ (deg)};
\node at (134,13) {Time (s)};''']
    best = max(NAMES,key=lambda k:cases[k]['passes'])
    worst = min(NAMES,key=lambda k:cases[k]['passes'])
    for x,key,rank in [(34,best,'Best'),(139,worst,'Worst')]:
        score=q.probability_cell([cases],key)
        parts.append(r'''\begin{scope}[xshift=%dbp,yshift=28bp]
\node[font=\scriptsize\bfseries,text=%s] at (48,71) {%s};
\node[text=%s] at (48,61) {\textbf{%s}\quad %s};
\foreach \t in {0,20,40,60}{
 \draw[black!14] ({1.6*\t},0)--++(0,54);
 \node[below,inner sep=1pt] at ({1.6*\t},0) {\t};}
\draw[black!55,densely dashed] (0,3)--++(96,0) (0,51)--++(96,0);
\draw[black!30] (0,27)--++(96,0);
\draw[black!25] (0,0) rectangle (96,54);'''%(x,key,NAMES[key],key,rank,score))
        if key==best:
            parts.append(r'\foreach \v in {-16,0,16}{\node[left,inner sep=1pt] at (0,{27+1.5*\v}) {$\v$};}')
        rgb=[int(COLORS[key][i:i+2],16)/255 for i in (0,2,4)]
        ink=' '.join('%.3f'%(0.48+0.52*v) for v in rgb)+' RG .36 w'
        bold=' '.join('%.3f'%v for v in rgb)+' RG .8 w'
        parts.extend(angle_dots(window[key]['paths'],96,27,1.5,ink,bold))
        parts.append(r'\end{scope}')
    return parts+[r'\end{scope}']


def draw_survival(cases,window):
    parts=[r'''\begin{tikzpicture}[x=1bp,y=1bp,font=\footnotesize,line join=round]
\foreach \t in {0,10,20,30,40,50,60}{
 \draw[black!15] ({6.2*\t},0)--++(0,160);
 \node[below] at ({6.2*\t},0) {\t};}
\foreach \y/\v in {0/0.40,40/0.55,80/0.70,120/0.85,160/1.00}{
 \draw[black!15] (0,\y)--++(372,0);
 \node[left] at (0,\y) {$\v$};}
\node[rotate=90] at (-39,80) {Fraction still inside cone};
\node at (186,-23) {Elapsed time (s)};''']
    for i,key in enumerate(NAMES):
        style = ('solid','densely dashed','dash dot','solid','densely dotted')[i]
        x,y = [(0,194),(142,194),(284,194),(66,177),(215,177)][i]
        parts.append(r'\definecolor{%s}{HTML}{%s}'%(key,COLORS[key]))
        parts.append(r'\draw[%s,%s,line width=1.35pt] (%d,%d)--++(17,0) node[right,text=black] {%s};'%
                     (key,style,x,y,NAMES[key]))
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
            path.append((x,160*(alive/case['trials']-.40)/.60))
        assert alive==case['passes'] and path[-1][1]>=0
        parts.append(curve(path,key+','+style+',line width=1.15pt'))
    parts.extend(angle_insets(window,cases))
    (OUT/'four_survival.tex').write_text('\n'.join(parts+[r'\end{tikzpicture}']))


def render(results):
    draw_actuator()
    population_paths({cell:results['window'][key] for cell,key in POOLED.items()},
                     'four_timing.tex',show_alpha=True)
    draw_paths(results,[('window',key,'(%s) %s'%(letter,name))
                        for letter,(key,name) in zip('abcde',NAMES.items())],'four_paths.tex')
    draw_survival(results['all'],results['window'])
    def macro(name,rows):
        print(r'\def\%s{%%'%name,file=f)
        for index,fields in enumerate(rows):
            if name=='pooledSizes' and index and fields[0]:
                print(r'\midrule',file=f)
            print(' & '.join(fields)+r'\\',file=f)
        print('}',file=f)
    with (OUT/'four_tables.tex').open('w') as f:
        first=results['all']
        macro('pooledSizes',[[sig(fc) if n==4 else '',str(n),sig(first[key]['spec'][0]),
                              sig(first[key]['spec'][1]),q.exponent_cell(first[key]['spec']),str(round(n*H*fc)),
                              format(first[key]['passes'],','),sig(first[key]['seconds']),
                              q.probability_cell([first],key)] for (fc,n),key in POOLED.items()])
        macro('fourTiming',[[name]+[str(results[s][key]['passes']) for s in ('window','mirror')]
                            for key,name in NAMES.items()])
        check=results['check']
        macro('fourScores',[[name,format(first[k]['passes'],','),sig(first[k]['seconds']),
                             q.probability_cell([first],k)] for k,name in NAMES.items()])
        print(r'\def\checkBaseline{%s}'%q.probability_cell([check],'two'),file=f)
        print(r'\def\checkQuant{%s}'%q.probability_cell([check],'four'),file=f)
        print(r'\def\checkPool{%s}'%q.probability_cell([check],'pool'),file=f)
        gap,se = q.estimate([check],'four','pool')
        print(r'\def\checkQuantOverPool{$%.3f\pm%.3f$}'%(gap,se),file=f)
        macro('fourMatch',[[label,q.probability_cell([check],x),q.probability_cell([check],y),
                            r'$%.3f\pm%.3f$'%q.estimate([check],y,x),
                            r'$%.3f\pm%.3f$'%q.estimate([check],y,'two')]
                           for label,x,y in [(r'$7.0^\circ$, quad.','pool','fourSeven'),
                                             (r'$8.0^\circ$, linear','poolEight','four')]])
        print(r'\def\originalGainScore{%s}'%q.probability_cell([first],'originalGain'),file=f)
        for name,series,x,y in [('twoOverFour',first,'two','four'),('twoOverOne',first,'two','one'),
                                ('fourOverPool',first,'four','pool'),
                                ('gainChange',first,'two','originalGain'),
                                ('sameGainGap',first,'originalGain','one'),
                                ('eightOverSeven',check,'four','fourSeven')]:
            print(r'\def\%s{$%.3f\pm%.3f$}'%((name,)+q.estimate([series],x,y)),file=f)


if __name__=='__main__':
    q.compile_worker()
    bits.compile_worker()
    render(simulate())
