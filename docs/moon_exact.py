"""Appendix D. Exact midpoint tilt, 100 ms latency and 200 ms force holds."""
from math import copysign, degrees, radians
from random import Random
from moon_bits import SELECTED
from moon_pd import H, KP, LIMIT, SPREAD, acceleration
from moon_population import OUT

# Reuse only the angle-to-force parameters (G, E, alpha, n) from Section 8.
MAPPINGS = {label: SELECTED[i][:4] for i,label in enumerate('ABC',1)}
TRIALS = 100
# Limits in seconds, rounding the mean of the 50th and 51st exits to 10 s.
DURATION = {'A':130, 'B':230, 'C':220}
assert H == .20


def request(theta, spec):
    """Section 8 target force at the exact midpoint angle, in radians."""
    g, edge, slope, power = spec
    edge = radians(edge)
    z = min(1., abs(theta)/edge)
    q = slope*z + (1-slope)*z**power
    return copysign(min(2*g, KP*edge*q), theta)


def quantize(value, g):
    # Exact zero would require the sender's coin toss. No run reaches it.
    assert value != 0
    return copysign(2*g if abs(value) >= 1.5*g else g, value)


def initial_states(trials):
    """Pair opposite pushes at each tilt. All grids start at the same +5° state."""
    assert trials >= 4 and trials%2 == 0
    rng = Random(2026)
    n = trials//2
    return [(SPREAD*(1-2*i/(n-1)),rng.uniform(-.005,.005)) for i in range(n)]


def evaluate(spec, trials, duration):
    """Simulate both signs of the startup push from each distinct state."""
    steps = round(duration/H)
    assert steps*H == duration
    g = spec[0]
    paths = []
    for i, (t0, w0) in enumerate(initial_states(trials)):
        for initial in (-g, g):
            t, w, force, residual = t0, w0, initial, 0.
            angle, applied = [degrees(t)], []
            for k in range(steps):
                applied.append(force)
                # The report's forward Euler plant interpolates tilt linearly
                # inside a window. The midpoint command drives the NEXT window.
                midpoint = t + (H/2)*w
                t, w = t+H*w, w+H*acceleration(t,w,force)
                angle.append(degrees(t))
                if abs(t)>LIMIT or k+1 == steps:
                    break
                value = request(midpoint,spec) + residual
                force = quantize(value,g)
                residual = value-force
                assert abs(residual) <= g+1.e-12
            paths.append(dict(start=i, angle=angle, force=applied,
                              exit=None if abs(t)<=LIMIT else len(applied)))
    assert len(paths)==trials
    return paths


def survivors(paths,step):
    return sum(p['exit'] is None or p['exit']>step for p in paths)


def draw_map():
    """Mapping A, including one example of a shifted threshold."""
    spec = MAPPINGS['A']
    g = spec[0]

    def crossing(target):
        lo, hi = -16., 16.
        assert request(radians(lo),spec) < target < request(radians(hi),spec)
        for _ in range(55):
            mid = (lo+hi)/2
            if request(radians(mid),spec) < target:
                lo = mid
            else:
                hi = mid
        return (lo+hi)/2

    def line(points,style):
        return r'\draw[%s] '%style+'--'.join('(%.3f,%.3f)'%(12*(t+16),86+12*f)
                                              for t,f in points)+';'

    parts = [r'''\begin{tikzpicture}[x=1bp,y=1bp,yscale=.84,font=\footnotesize]
\definecolor{ideal}{HTML}{315C9E}
\definecolor{actual}{HTML}{007973}
\definecolor{shifted}{HTML}{C14A12}
\node[font=\small\bfseries] at (192,209) {(a) Force selected from the midpoint tilt};
\draw[ideal,line width=1.2pt] (2,188)--++(18,0) node[right,text=black] {Request $u$};
\draw[actual,line width=1.6pt] (110,188)--++(18,0) node[right,text=black] {Force for $r_k=0$};
\draw[shifted,line width=1.4pt,dashed] (246,188)--++(18,0) node[right,text=black] {Force for $r_k=+1.0\,$N};
\foreach \t in {-16,-12,-8,-4,0,4,8,12,16}{
 \draw[black!13] ({12*(\t+16)},0)--++(0,172) node[below,pos=0,text=black] {$\t$};}
\foreach \f in {-6,-3,0,3,6}{
 \draw[black!13] (0,{86+12*\f})--++(384,0) node[left,pos=0,text=black] {$\f$};}
\draw[black!40] (0,0) rectangle (384,172);
\node[rotate=90] at (-27,86) {Force (N)};
\node at (192,-25) {Midpoint tilt (deg)};''']
    parts.append(line([(i/20,request(radians(i/20),spec)) for i in range(-320,321)],
                      'ideal,line width=1.2pt'))
    for offset,color in ((0.,'actual'),(1.,'shifted')):
        edges = [-16.]+[crossing(x-offset) for x in (-1.5*g,0.,1.5*g)]+[16.]
        for left,right in zip(edges,edges[1:]):
            f = quantize(request(radians((left+right)/2),spec)+offset,g)
            style = 'actual,line width=1.9pt' if not offset else 'shifted,dashed,line width=1.3pt'
            parts.append(line([(left,f),(right,f)],style))
        for edge in edges[1:-1]:
            lower = quantize(request(radians(edge-1.e-6),spec)+offset,g)
            upper = quantize(request(radians(edge+1.e-6),spec)+offset,g)
            parts.append(line([(edge,lower),(edge,upper)],color+',densely dotted,line width=.8pt'))
    parts.append(r'''\begin{scope}[yshift=-154bp]
\node[font=\small\bfseries] at (192,102) {(b) Sample, wait 100 ms, then hold for 200 ms};
\foreach \i/\label/\col in {0/{Initial push $F_0=\pm G$}/black,1/{Hold $F_1$}/actual,2/{Hold $F_2$}/ideal}{
 \filldraw[fill=\col!7,draw=\col!60] ({128*\i},13) rectangle ++(128,24);
 \node at ({128*\i+64},25) {\label};}
\foreach \t in {0,100,200,300,400,500,600}{
 \draw[black!50] ({.64*\t},13)--++(0,-4) node[below,text=black] {\t};}
\node at (192,-16) {Time (ms)};
\foreach \x/\col/\i in {64/actual/0,192/ideal/1,320/black/2}{
 \draw[\col,densely dotted] (\x,37)--++(0,27);
 \fill[\col] (\x,64) circle[radius=2pt];
 \node[above,text=\col] at (\x,67) {Sample $\theta^{\rm mid}_{\i}$};}
\foreach \x/\col in {64/actual,192/ideal}{
 \draw[\col,-latex,line width=1pt] (\x,64)--++(64,0)--++(0,-26);
 \node[font=\scriptsize,text=\col] at ({\x+32},54) {100 ms};}
\end{scope}
\end{tikzpicture}''')
    (OUT/'exact_map.tex').write_text('\n'.join(parts))


def time_axis(duration):
    """Always label the final time, including nonuniform last tick spacings."""
    spacing = 20 if duration<150 else 40
    return '\n'.join(
        r'\draw[black!13] (%.3f,0)--++(0,82) node[below,pos=0,text=black,inner sep=1pt] {%d};'
        %(390*t/duration,t) for t in [*range(0,duration,spacing),duration])


def draw_paths(results):
    """Use separate tilt time axes and a common survival time axis."""
    parts = [r'''\begin{tikzpicture}[x=1bp,y=1bp,yscale=.75,font=\footnotesize,line join=round]
\definecolor{other}{HTML}{B6CADF}
\definecolor{pospush}{HTML}{C14A12}
\definecolor{negpush}{HTML}{007973}
\definecolor{curveA}{HTML}{345B98}
\draw[other,line width=1.8pt] (8,480)--++(15,0) node[right,text=black] {Other starts};
\draw[pospush,line width=1.6pt] (117,480)--++(15,0) node[right,text=black] {$+5^\circ$, first push $+G$};
\draw[negpush,line width=1.6pt] (263,480)--++(15,0) node[right,text=black] {$+5^\circ$, first push $-G$};''']
    for j,(label,paths) in enumerate(results.items()):
        duration = DURATION[label]
        steps = round(duration/H)
        parts.append(r'''\begin{scope}[yshift=%dbp]
\node[anchor=west,font=\small\bfseries] at (0,95) {(%s) Mapping %s, $\alpha=%.2f$};
\node[anchor=east] at (390,95) {%d of %d survived to %d s};
%s
\foreach \v in {-16,0,16}{
 \draw[black!18] (0,{41+2.25*\v})--++(390,0) node[left,pos=0,text=black] {$\v$};}
\draw[black!35] (0,0) rectangle (390,82);
\draw[black!50,dashed] (0,5)--(390,5) (0,77)--(390,77);
\node[rotate=90] at (-30,41) {Tilt (deg)};'''%
                     (121*(3-j),'abc'[j],label,MAPPINGS[label][2],survivors(paths,steps),
                      len(paths),duration,time_axis(duration)))
        # Use the same subset in each tilt panel. All 100 enter the survival curve.
        shown = {round(i*(len(paths)//2-1)/19) for i in range(20)}
        for p in sorted((p for p in paths if p['start'] in shown),key=lambda p:p['start']==0):
            primary = p['start']==0
            color = ('pospush' if p['force'][0]>0 else 'negpush') if primary else 'other'
            pts = [(390*k/steps,41+2.25*t) for k,t in enumerate(p['angle'])]
            style = 'line width=1.15pt' if primary else 'line width=.43pt'
            parts.append(r'\draw[%s,%s] '%(color,style)+'--'.join('(%.3f,%.3f)'%v for v in pts)+';')
            if p['exit'] is not None:
                parts.append(r'\fill[%s] (%.3f,%.3f) circle[radius=1.45pt];'%
                             (color if primary else 'curveA',*pts[-1]))
        parts.append(r'\end{scope}')
    longest = max(DURATION.values())
    parts.append(time_axis(longest))
    parts.append(r'''\node[anchor=west,font=\small\bfseries] at (0,95) {(d) Fraction still inside the cone};
\foreach \p in {0.50,0.75,1.00}{
 \draw[black!16] (0,{5+144*(\p-.5)})--++(390,0) node[left,pos=0,text=black] {\p};}
\draw[black!35] (0,0) rectangle (390,82);
\node[rotate=90] at (-32,41) {Survival};
\node at (195,-25) {Elapsed time (s)};''')
    for j,(label,color,pattern) in enumerate((('A','curveA','solid'),('B','negpush','solid'),
                                               ('C','pospush','dashed'))):
        paths = results[label]
        pts = [(0.,77.)]
        for k in range(1,round(DURATION[label]/H)+1):
            y = 5+144*(survivors(paths,k)/len(paths)-.5)
            if y != pts[-1][1]:
                pts.extend([(390*k*H/longest,pts[-1][1]),(390*k*H/longest,y)])
        pts.append((390*DURATION[label]/longest,pts[-1][1]))
        style = color+','+pattern+',line width=1.25pt'
        parts.append(r'\draw[%s] '%style+'--'.join('(%.3f,%.3f)'%v for v in pts)+';')
        parts.append(r'\fill[%s] (%.3f,%.3f) circle[radius=1.8pt];'%(color,*pts[-1]))
        parts.append(r'\draw[%s] (14,%d)--++(18,0) node[right,text=black] {Mapping %s};'%
                     (style,56-19*j,label))
    parts.append(r'\end{tikzpicture}')
    (OUT/'exact_paths.tex').write_text('\n'.join(parts))


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    results = {label:evaluate(spec,TRIALS,DURATION[label]) for label,spec in MAPPINGS.items()}
    with (OUT/'exact_scores.tex').open('w') as f:
        print(r'\def\exactScores{%',file=f)
        for label,paths in results.items():
            duration = DURATION[label]
            passed = survivors(paths,round(duration/H))
            print(r'%s & %.1f & %d & %.2f & %d & %d & %d & %d & %.3f\\'%
                  (label,*MAPPINGS[label],duration,len(paths)-passed,passed,passed/len(paths)),file=f)
        print('}',file=f)
    draw_map()
    draw_paths(results)
