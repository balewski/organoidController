"""Population figures and tables shared by the spiking encoders."""
from math import ceil, degrees, floor, radians
from random import Random
from moon_pd import CAP
from moon_population import BINS, DT, GAP, H, OUT, probability, RATES, PAIRS, TRIALS, Encoder, study


def sig(x):
    """Two significant figures, including trailing zeros for small values."""
    if not x:
        return '0'
    return format(x, f'.{max(0, 1-int(format(x, ".1e").split("e")[1]))}f')


def tables(results,prefix='moon'):
    with (OUT/f'{prefix}_reconstruction.tex').open('w') as f, (OUT/f'{prefix}_rates.tex').open('w') as g:
        print(r'\def\reconstructionrows{%',file=f)
        print(r'\def\moonrows{%',file=g)
        for idx,r in enumerate(results):
            peak, pairs = r['peak'], r['pairs']
            if idx and pairs == PAIRS[0]:
                print(r'\midrule',file=f)
                print(r'\midrule',file=g)
            elif idx:
                print(r'\addlinespace[3pt]',file=f)
            for tilt,bias,mu,sd,avg,sem,sample_sd in r['rows']:
                fields = [sig(peak) if tilt==1 and pairs==PAIRS[0] else '',
                          str(2*pairs) if tilt==1 else '',sig(tilt),
                          sig(mu),('$'+sig(bias)+'$' if abs(bias)>1e-6 else '0'),sig(sd),r'$%s\pm %s$'%(sig(avg),sig(sem)),sig(sample_sd)]
                print(' & '.join(fields)+r'\\',file=f)
            fields = [sig(peak) if pairs==PAIRS[0] else '',str(2*pairs),sig(r['unit'])]
            fields.extend([sig(r['later']['duration']),f"{r['later']['survivors']:,}"])
            print(' & '.join(fields)+r'\\',file=g)
        for stream in (f,g):
            print('}',file=stream)


def cart_poses(emit,tilt):
    # Place each pose in the free space on its side of the tilt trace.
    for t,y,color in ((2.5,196,'bankA'),(10,216,'ink'),(17.5,204,'bankB')):
        emit(r'\begin{scope}[shift={(%g,%g)},line cap=round]'%(19*t,y))
        emit(r'\colorlet{body}{%s}\def\lean{%g}'%(color,tilt(t)))
        emit(r'''\draw[ink!60,line width=.55pt] (-12,0)--(12,0);
\foreach \x in {-4.6,4.6}{
  \fill[ink] (\x,2) circle[radius=2bp];
  \fill[white] (\x,2) circle[radius=.9bp];}
\filldraw[draw=ink,fill=body,line width=.6pt]
  (-7,3.5)--(-7,5.8)--(-5.7,7)--(5.7,7)--(7,5.8)--(7,3.5)--cycle;
\draw[white,line width=.45pt] (-5.5,5.6)--(5.5,5.6);
\draw[ink!60,dash pattern=on 1.3pt off 1.3pt,line width=.5pt] (0,7)--(0,29);
\coordinate (tip) at ({19*sin(\lean)},{7+19*cos(\lean)});
\draw[ink,line width=1.4pt] (0,7)--(tip);
\filldraw[draw=ink,fill=white,line width=.7pt] (0,7) circle[radius=1.2bp];
\filldraw[draw=ink,fill=orange!70!yellow,line width=.7pt] (tip) circle[radius=2.8bp];
\fill[white] ([shift={(-.8bp,.8bp)}]tip) circle[radius=.7bp];
\end{scope}''')


def timeline(enc,filename,*,one_sided=False,force=None):
    """Plot the common signed ramp and return the 100 decoded tilt samples (degrees)."""
    paired = isinstance(enc,Encoder)
    neurons = 4
    bins = round(20/DT)
    windows = bins//BINS
    assert windows==100

    def tilt(t):
        return max(-10.,min(10.,20-2*t))

    def rates(angle):
        if paired:
            return [p/(DT*(1+(GAP-1)*p)) for p in enc.probabilities(angle)]
        return [enc.rate(angle)]

    # Fixed streams per neuron make the raster examples reproducible.
    streams = [Random(3284+j) for j in range(neurons)]
    spikes = [[] for _ in streams]
    ready = [0]*neurons
    counts = [0]*windows
    for b in range(bins):
        theta = radians(tilt(b*DT))
        ps = enc.probabilities(theta) if paired else (probability(enc.rate(theta)),)
        for j,rng in enumerate(streams):
            group = j//2 if paired else 0
            if b>=ready[j] and rng.random()<ps[group]:
                spikes[j].append(b*DT)
                ready[j] = b+GAP
                counts[b//BINS] += -1 if group else 1

    # Only the carrier pools all four counts and subtracts the upright mean.
    scale = degrees(enc.step(neurons//2 if paired else neurons))
    zero = 0 if paired else enc.baseline(neurons)
    angles = [scale*(c-zero) for c in counts]
    decoded = force(angles) if force else angles
    with (OUT/filename).open('w') as f:
        def emit(s):
            print(s,file=f)
        def curve(points,style):
            emit(r'\draw[%s] '%style+'--'.join('(%.3f,%.3f)'%pt for pt in points)+';')
        emit(r'''\begin{tikzpicture}[x=1bp,y=1bp,font=\footnotesize,line join=round]
\definecolor{ink}{HTML}{20394A}
\definecolor{bankA}{HTML}{007C82}
\definecolor{bankB}{HTML}{BF4D13}
\definecolor{command}{HTML}{2858A0}
''')
        # Separate the four rows with white gutters and keep one time axis.
        emit(r'''\foreach \lo/\hi in {0/62,77/124,139/179,195/260}{
 \fill[bankA!5] (0,\lo) rectangle (95,\hi);
 \fill[ink!3] (95,\lo) rectangle (285,\hi);
 \fill[bankB!5] (285,\lo) rectangle (380,\hi);
 \foreach \t in {0,10,20}{
   \draw[black!18] ({19*\t},\lo)--({19*\t},\hi);}
 \foreach \t in {5,15}{
   \draw[black!45,dashed] ({19*\t},\lo)--({19*\t},\hi);}}
\node[font=\footnotesize\bfseries,text=bankA] at (47.5,253) {Hold $+10^\circ$};
\node[font=\footnotesize\bfseries,text=ink] at (190,253) {Linear ramp through upright};
\node[font=\footnotesize\bfseries,text=bankB] at (332.5,253) {Hold $-10^\circ$};
\foreach \letter/\y in {a/232,b/179}{
 \node[font=\small\bfseries,text=ink] at (-42,\y) {(\letter)};}
\node[align=center,text=ink] at (-42,211) {True tilt\\$\theta$ ($^\circ$)};
\node[align=center] at (-42,159) {Rate per\\cell (Hz)};

\foreach \y/\v in {195/-10,211/0,227/10,139/0,159/10,179/20}{
 \draw[black!14] (0,\y)--(380,\y);
 \node[left] at (0,\y) {$\v$};}
\draw[ink,line width=1.35pt] (0,227)--(95,227)--(285,195)--(380,195);''')
        if paired:
            emit(r'''\node[text=ink,fill=ink!3,inner sep=1.5pt] at (190,168)
  {$R(p)=\dfrac{p}{(1+3p)\Delta}$};''')
            args = ((r'p_{\rm on}(\theta_+)',r'p_{\rm on}(\theta_-)') if one_sided
                    else (r'p_0 e^{\lambda(\theta)}',r'p_0 e^{-\lambda(\theta)}'))
            for group,x,arg in zip('AB',(47.5,332.5),args):
                emit(r'\node[text=bank%s,font=\footnotesize\bfseries] at (%g,167) {Group %s};'
                     %(group,x,group))
                emit(r'\node[text=bank%s] at (%g,152) {$f_%s=R(%s)$};'
                     %(group,x,group,arg))
        else:
            # Full modulation. A single rate is shared by the entire pool.
            assert enc.fc==enc.span==10
            emit(r'''\node[text=bankA,fill=bankA!5,inner sep=1pt,font=\footnotesize\bfseries] at (60,167) {All four neurons};
\node[text=bankA,fill=bankA!5,inner sep=1pt] at (60,152) {$f(\theta)=%s[1+q_c(\theta)]\,\mathrm{Hz}$};
\node[text=ink,fill=bankB!5,inner sep=1pt] at (318,168) {$z=\min(|\theta|/%s^\circ,1)$};
\node[text=ink,fill=bankB!5,inner sep=1pt] at (318,154) {$q_c=\operatorname{sgn}(\theta)(%s z+%s z^{%d})$};'''
                 %(sig(enc.fc),sig(degrees(enc.edge)),sig(enc.slope),sig(1-enc.slope),enc.power))
        cart_poses(emit,tilt)
        rate_base,rate_scale = 139,2
        for group,color in enumerate(['bankA','bankB'] if paired else ['bankA']):
            curve([(19*t,rate_base+rate_scale*rates(radians(tilt(t)))[group])
                   for t in (k/10 for k in range(201))],color+',line width=1.2pt')
        for j,train in enumerate(spikes):
            y = 119-12*j
            color = 'bankB' if paired and j>=2 else 'bankA'
            label = ('A1','A2','B1','B2')[j] if paired else str(j+1)
            emit(r'\begin{scope}[color=%s,yshift=%dbp]'%(color,y))
            emit(r'\node[left] at (-32,0) {%s};'%label)
            emit(r'''\draw[thick] (-28,4)--(-22,0)--(-28,-4) (-22,0)--(-29,0)
(-19,0)--(-7,0)--(-4,3) (-7,0)--(-4,-3);
\filldraw[fill=white,thick] (-20,0) circle[radius=3.5bp];
\fill (-20,0) circle[radius=1.3bp];
\draw[opacity=.35] (0,0)--(380,0);''')
            for t in train:
                emit(r'\draw[line width=.62pt] (%.3f,-3.6)--++(0,7.2);'%(19*t))
            emit(r'\end{scope}')
        emit(r'''\foreach \t in {0,5,10,15,20}{\node[below] at ({19*\t},0) {\t};}
\node at (190,-21) {Time (s)};
\node[font=\small\bfseries,text=ink] at (-42,52) {(c)};''')
        label = r'force (N)' if force else r'$\hat{\theta}$ ($^\circ$)'
        emit(r'\node[align=center,text=command] at (-42,31) {Decoded\\%s};'%label)
        lo,hi = floor(round(min(decoded),10)),ceil(round(max(decoded),10))
        if force:
            lo,hi = -10,10
        def ordinate(v):
            return 62*(v-lo)/(hi-lo)
        # Avoid ticks outside the decoded range or too close to its ends.
        ticks = [-5,0,5] if force else [v for v in (-10,0,10) if 9<=ordinate(v)<=53]
        for v in (lo,*ticks,hi):
            y = ordinate(v)
            style = 'ink!75,dashed,line width=.75pt' if v==0 else 'black!18'
            emit(r'\draw[%s] (0,%.3f)--(380,%.3f);\node[left] at (0,%.3f) {$%d$};'
                 %(style,y,y,y,v))
        if not paired and not force:
            emit(r'\node[text=command,fill=bankB!5,inner sep=1.5pt] at (332.5,44) '
                 r'{$\hat\theta=%s^\circ(C/%d-1)$};'%(sig(degrees(enc.edge)),zero))
        # The first count is available at 0.20 s. Mark every readout,
        # including the final one, and hold it until the next update.
        curve([(19*j*H,ordinate(v)) for k,v in enumerate(decoded,1)
               for j in (k,min(k+1,windows))],'command,line width=.75pt')
        for k,v in enumerate(decoded,1):
            emit(r'\fill[command] (%.3f,%.3f) circle[radius=1.05bp];'
                 %(19*k*H,ordinate(v)))
        emit(r'\end{tikzpicture}')
    return angles


def grid(results,filename='moon_noise.tex'):
    assert [row['peak'] for row in results] == [rate for rate in RATES for _ in PAIRS]
    with (OUT/filename).open('w') as f:
        def emit(s):
            print(s,file=f)
        emit(r'\begin{tikzpicture}[x=1bp,y=1bp,font=\footnotesize]')
        for i,r in enumerate(results):
            row,col = divmod(i,len(PAIRS))
            paths = r['later']['paths']
            ref = paths[0]
            emit(r'\begin{scope}[xshift=%dbp,yshift=%dbp]'%(col*141,-132*row))
            if not row:
                title = r.get('title') or '%d neurons'%(2*r['pairs'])
                emit(r'\node[font=\small\bfseries] at (64,114) {%s};'%title)
            if not col and 'peak' in r:
                emit(r'\node[rotate=90,font=\small\bfseries] at (-30,51) {%s Hz};'%sig(r['peak']))
            for n in range(0,CAP+1,10):
                emit(r'\draw[black!12] (%f,0) -- ++(0,102);'%(n*128/CAP))
                emit(r'\node[below] at (%f,0) {%d};'%(n*128/CAP,n))
            for n in (-16,0,16):
                y = 51+2.45*n
                emit(r'\draw[%s] (0,%f) -- ++(128,0);'%('black!55,dashed' if n else 'black!28',y))
                if not col:
                    emit(r'\node[left] at (0,%f) {$%s$};'%(y,n))
            emit(r'\draw[black!45] (0,0) rectangle (128,102);')
            emit(r'\node[inner sep=0pt] at (0,0) {\pdfliteral{q 1 J 1 j')
            for path in paths[1:]+[ref]:
                emit('0.79 0.19 0.04 RG 0.50 w' if path is ref else '0.2 0.48 0.61 RG 0.36 w')
                for k,t in enumerate(path):
                    x,y = k*H*128/CAP,51+2.45*t
                    assert 0 < y < 102
                    emit('%.3f %.3f m %.3f %.3f l'%(x,y,x+.001,y))
                emit('S')
            emit(r'Q}};')
            survived = r['later']['survivors']
            if 'alpha' in r:
                emit(r'\node[anchor=west,inner sep=1pt,text=teal!70!black] at (2,96) '
                     + fr'{{$\alpha={sig(r["alpha"])}$}};')
                emit(r'\node[anchor=east,inner sep=1pt,font=\footnotesize\bfseries] at (126,96) '
                     + f'{{{survived:,}/{TRIALS:,} passed}};')
            else:
                emit(r'\node[fill=white,inner sep=1pt,font=\footnotesize\bfseries] at (64,96) '
                     + f'{{{survived:,} / {TRIALS:,} survived}};')
            emit(r'\end{scope}')
        emit(r'\node at (205,%d) {Elapsed time (s)};'%(-24-132*row))
        emit(r'\node[rotate=90] at (%d,%d) {Pole angle $\theta$ (deg)};'%(-47 if row else -33,51-66*row))
        emit(r'\end{tikzpicture}')


def population_paths(results,filename,column_titles=None,*,show_alpha=False):
    rows = []
    for rate in RATES:
        for n in (4,8,12):
            case = results[rate,n]
            paths = [path['angle'] for path in case['paths']]
            assert len(paths)==10 and len(case['times'])==TRIALS
            title = column_titles[n] if column_titles is not None else f'{n} neurons'
            rows.append(dict(peak=rate,title=title,
                             later=dict(paths=paths,survivors=case['passes'])))
            if show_alpha:
                rows[-1]['alpha'] = case['spec'][1]
    grid(rows,filename)


def render(results):
    timeline(Encoder(20),'moon_timeline.tex')
    tables(results)
    grid(results)


if __name__ == '__main__':
    render(study())
