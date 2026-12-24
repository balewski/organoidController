"""Design the lunar PD and P benchmarks and generate their TikZ figures."""
from math import cos, sin, radians, degrees, hypot, pi
from pathlib import Path
from random import Random
from statistics import median

MC, MP, L, G = 10., 1., 18, 1.6
M = MC + MP
H, LIMIT, CAP = .20, radians(16), 60
SPREAD = radians(5)
STEPS = round(CAP/H)
KP = 2*M*G   # Match the upright P loop to the small hanging swing.
FORCE_SCALE = 10.  # Cost normalization only.


def gains():
    """Iterate P = Q + A'PA - A'PB(R+B'PB)^(-1)B'PA for symmetric P."""
    d, e = H * M * G / (MC * L), H / (MC * L)
    a = b = c = 0.0  # P11, P12, P22
    for _ in range(500):
        # A = [[1,H],[d,1]], B = [0,-e]' so feedback has positive sign.
        u, v = e * (b + d*c), e * (H*b + c)
        r = FORCE_SCALE**-2 + e*e*c
        x = SPREAD**-2 + a + 2*d*b + d*d*c - u*u/r
        y = H*a + (1 + H*d)*b + d*c - u*v/r
        z = H*H*a + 2*H*b + c - v*v/r
        if hypot(x-a, y-b, z-c) < 1e-9:
            return u/r, v/r
        a, b, c = x, y, z
    raise ArithmeticError("Riccati iteration failed to converge")


def acceleration(t, w, f):
    a = (f + MP*L*w*w*sin(t))/M
    return (G*sin(t) - a*cos(t))/(L*(1 - MP*cos(t)**2/M))


def run(t, w, kp, kd, steps=STEPS):
    """Only the sampled angle and previous command enter the rate estimate."""
    result = []
    steps = min(steps, STEPS)
    for k in range(steps + 1):
        if k:
            prev_w = (t - prev_t)/H
            estimate = prev_w + H*acceleration(prev_t, prev_w, f)
            assert abs(estimate-w) < 1e-12
        else:
            estimate = 0
        f = kp*t + kd*estimate
        result.append((degrees(t), degrees(w), f))
        if abs(t) > LIMIT or k == steps:
            break
        prev_t = t
        t, w = t + H*w, w + H*acceleration(t, w, f)
    return result


def score(paths):
    """Mean finite-horizon cost, excluding the terminal sample."""
    if any(abs(t) > degrees(LIMIT) for path in paths for t, _, _ in path):
        return float("inf")
    return sum((t/degrees(SPREAD))**2 + (f/FORCE_SCALE)**2
               for path in paths for t, _, f in path[:-1]) / len(paths)


def success(path):
    return len(path) == STEPS+1 and abs(path[-1][0]) <= degrees(LIMIT)


def axes(emit, panel, title, xlabel, ylabel, xr, yr, xticks, yticks):
    """Return plot coordinates in PDF points, with an inset for end markers."""
    def x(v):
        return 4+180*(v-xr[0])/(xr[1]-xr[0])
    def y(v):
        return 4+132*(v-yr[0])/(yr[1]-yr[0])
    emit(r'\begin{scope}[xshift=%dbp]' % (235*panel))
    emit(r'\node[font=\small\bfseries] at (94,152) {%s};'%title)
    emit(r'\node at (94,-24) {%s};'%xlabel)
    emit(r'\node[rotate=90] at (-30,70) {%s};'%ylabel)
    for horizontal,ticks in ((True,xticks),(False,yticks)):
        for t in ticks:
            shade = 35 if t == 0 else 13
            label = f'{t:.1f}' if 0 < abs(t) < 10 else str(t)
            if horizontal:
                emit(r'\draw[black!%d] (%.3f,0)--(%.3f,140) node[black,below,pos=0] {$%s$};'%(shade,x(t),x(t),label))
            else:
                emit(r'\draw[black!%d] (0,%.3f)--(188,%.3f) node[black,left,pos=0] {$%s$};'%(shade,y(t),y(t),label))
    emit(r'\draw[black!50] (0,0) rectangle (188,140);')
    return x,y


def tilt_inset(path, name, last):
    """Use the low-gain trial and an exaggerated high-gain illustration."""
    out = Path(__file__).with_name('tmp') / (name+'_inset.tex')
    with out.open('w') as tex:
        def emit(line):
            print(line,file=tex)
        emit(r'\begin{scope}[shift={(22,134)},font=\scriptsize,inner sep=1pt]')
        for sec in range(0,last+1,10 if last==22 else 20):
            x = 2+84*sec/last
            unit = r'\,\mathrm{s}' if sec+10>last else ''
            emit(r'\draw[black!16] (%.2f,48)--(%.2f,0) node[below,text=cartink] {$%d%s$};'
                 %(x,x,sec,unit))
        for tilt in (-16,0,16):
            y = 24+1.3*tilt
            style = 'black!60,dash pattern=on 2pt off 1.4pt' if tilt else 'black!30'
            emit(r'\draw[%s] (88,%.2f)--(0,%.2f) node[left,text=cartink] {$%d$};'
                 %(style,y,y,tilt))
        emit(r'\node[rotate=90,text=cartink] at (-20,24) {$\theta$ ($^\circ$)};')
        emit(r'\draw[black!45] (0,0) rectangle (88,48);')
        emit(r'\node[inner sep=0pt] at (0,0) {\pdfliteral{q 1 J 1 j')
        angles = [pt[0] for pt in path]
        if name == 'moon_p':
            # Three schematic cycles. Only the cartoon reaches +16 deg at 60 s.
            start = abs(angles[0])
            limit = degrees(LIMIT)
            envelope = [start*(limit/start)**(k/STEPS) for k in range(STEPS+1)]
            angles = [a*cos(6*pi*k/STEPS) for k,a in enumerate(envelope)]
            angles[-1] = limit
            emit('q 0 0.40 0.43 RG 0.95 w [0.1 2.2] 0 d')
            for sign in (-1,1):
                for k,a in enumerate(envelope):
                    emit('%.3f %.3f %s'%(2+84*k/STEPS,24+sign*1.3*a,'l' if k else 'm'))
                emit('S')
            emit('Q')
        emit('0.77 0.23 0.04 RG 1 w')
        for k,angle in enumerate(angles):
            x,y = 2+84*k*H/last,24+1.3*angle
            emit('%.3f %.3f %s'%(x,y,'l' if k else 'm'))
        emit('S 0.1 G 0.7 w')
        emit('%.3f %.3f m %.3f %.3f l %.3f %.3f m %.3f %.3f l S'
             %(x-1.5,y,x+1.5,y,x,y-1.5,x,y+1.5))
        emit(r'Q}};\end{scope}')


def plot(paths,name):
    pd = name == 'moon_pd'
    low = name == 'moon_low'
    out = Path(__file__).with_name('tmp') / (name+'.tex')
    out.parent.mkdir(exist_ok=True)
    with out.open('w') as tex:
        def emit(line):
            print(line,file=tex)
        emit(r'\begin{tikzpicture}[x=1bp,y=1bp,font=\footnotesize]')
        emit(r'\definecolor{ensemble}{HTML}{51869A}\definecolor{focus}{HTML}{C33D0D}')
        for panel in (0,1):
            over_time = panel and not pd
            force = panel and pd
            title = '(a) Phase plane' if not panel else ('(b) Force versus angle' if pd else '(b) Tilt over time')
            xlabel = 'Elapsed time (s)' if over_time else r'Angle $\theta$ (deg)'
            ylabel = r'Angular velocity $\dot\theta$ (deg/s)' if not panel else (
                     r'Force $F$ (N)' if pd else r'Angle $\theta$ (deg)')
            if over_time:
                last = 22 if low else CAP
                tilt_inset(paths[-1],name,last)
                xr, xticks = (0,last), range(0,last+1,5 if low else 10)
            else:
                extent = 5.3 if pd else (17 if low else 10)
                tick = 2 if pd else (8 if low else 4)
                xr, xticks = (-extent,extent), range(-2*tick,2*tick+1,tick)
            if force:
                yr,yticks = (-11,11),range(-10,11,5)
            elif over_time:
                yr,yticks = (-17,17),range(-16,17,8)
            else:
                vmax = 2 if pd else (5 if low else 3)
                yr,yticks = (-vmax,vmax),range(-vmax+1,vmax,2) if low else range(-vmax,vmax+1)
            x,y = axes(emit,panel,title,xlabel,ylabel,xr,yr,xticks,yticks)
            for limit in (-16,16):
                if over_time:
                    emit(r'\draw[black!65,dashed] (0,%f)--(188,%f);'%(y(limit),y(limit)))
                elif low:
                    emit(r'\draw[black!65,dashed] (%f,0)--(%f,140);'%(x(limit),x(limit)))
            emit(r'\node[inner sep=0pt] at (0,0) {\pdfliteral{q 1 J 1 j')
            endpoints=[]
            for path in paths:
                pts=[]
                samples=[]
                for k,(angle,rate,f) in enumerate(path):
                    px = x(k*H if over_time else angle)
                    if force and k:
                        pts.append((px,y(path[k-1][2])))
                        if k==len(path)-1:
                            break
                    pt = px, y(angle if over_time else (f if force else rate))
                    pts.append(pt)
                    samples.append(pt)
                assert all(0 <= a <= 188 and 0 <= b <= 140 for a,b in pts)
                emit('0.77 0.23 0.04 RG 1.3 w' if path is paths[-1] else '0.34 0.57 0.66 RG 0.43 w')
                emit('%.3f %.3f m'%pts[0])
                for pt in pts[1:]:
                    emit('%.3f %.3f l'%pt)
                emit('S')
                endpoints.append((pts[0],pts[-1]))
            emit(r'Q}};')
            for pt in samples[:11]:
                emit(r'\filldraw[fill=focus,draw=white,line width=.35pt] (%.3f,%.3f) circle (1.35pt);'%pt)
            for start,end in endpoints:
                color = 'focus' if start==endpoints[-1][0] else 'ensemble'
                emit(r'\draw[%s,fill=white,line width=.75pt] (%.3f,%.3f) circle (1.7pt);'%(color,*start))
                emit(r'\draw[black,line width=.95pt,preaction={draw=white,line width=1.65pt}] (%.3f,%.3f) ++(-2.5pt,0) -- ++(5pt,0) ++(-2.5pt,-2.5pt) -- ++(0,5pt);'%end)
            if force:
                hold = (samples[2][0]+samples[3][0])/2,samples[2][1]
                emit(r'\draw[focus,latex-] (%.4f,%.4f) -- (86,29) node[right] {$0.20\,\mathrm{s}$ hold};'%hold)
            emit(r'\end{scope}')
        emit(r'\node at (211,-40) {$\circ$ start\qquad $+$ end};')
        emit(r'\end{tikzpicture}')


def sweep(starts):
    rows=[]
    for gain in range(101):
        paths=[run(t,w,gain,0) for t,w in starts]
        rows.append((gain,100*sum(map(success,paths))/len(paths),
                     sum(len(p)-1 for p in paths)*H/len(paths)))
    print('Perfect gains', [g for g,p,_ in rows if p==100])
    out=Path(__file__).with_name('tmp')/'moon_sweep.tex'
    with out.open('w') as tex:
        def emit(line):
            print(line,file=tex)
        emit(r'\begin{tikzpicture}[x=1bp,y=1bp,font=\footnotesize]')
        for panel in (0,1):
            title = '(b) Time inside the cone' if panel else '(a) Success at 60 s'
            label = 'Mean duration (s)' if panel else r'Success (\%)'
            ymax = CAP if panel else 100
            x,y=axes(emit,panel,title,r'Gain $K_P$ (N/rad)',label,(0,100),(0,ymax),
                     range(0,101,20),range(0,ymax+1,15 if panel else 25))
            emit(r'\draw[black!60,dashed] (%f,0)--(%f,140);'%(x(M*G),x(M*G)))
            emit(r'\draw[orange!90!black,thick] (%f,0)--(%f,140);'%(x(KP),x(KP)))
            for row in rows:
                emit(r'\fill[blue!40!teal] (%.3f,%.3f) circle (1.15pt);'%(x(row[0]),y(row[panel+1])))
            emit(r'\end{scope}')
        emit(r'\end{tikzpicture}')


def initial_states():
    """Figure 2--5 starts, with the highlighted trajectory last."""
    rng = Random(2026)
    angles = [SPREAD * (2*i - 19) / 19 for i in range(20)]
    starts = [(t, rng.uniform(-.005, .005)) for t in angles]
    starts.append(starts.pop(4))  # draw the highlighted trajectory last
    return starts


if __name__ == '__main__':
    kp,kd = gains()
    starts = initial_states()
    paths = [run(t, w, kp, kd) for t, w in starts]
    force = max(abs(p[2]) for path in paths for p in path)
    settled = max(i for path in paths for i,p in enumerate(path)
                  if abs(p[0]) > .10) + 1
    assert all(map(success,paths)) and settled <= STEPS
    print("PD gains, force, settling time, cost", kp,kd,force,settled*H,score(paths))
    plot(paths,"moon_pd")
    for gain,name in [(5.,'moon_low'),(KP,'moon_p')]:
        paths=[run(t,w,gain,0) for t,w in starts]
        times=[(len(p)-1)*H for p in paths]
        print(name,sum(map(success,paths)),min(times),median(times),max(times),score(paths))
        plot(paths,name)
    sweep(starts)
