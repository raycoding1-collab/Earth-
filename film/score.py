"""Original score + sound design, written to the picture. python score.py out.wav   (needs fluidsynth + MuseScore_General)"""
import sys,os,subprocess,numpy as np,mido
from concurrent.futures import ThreadPoolExecutor
from scipy import signal as sg
from scipy.io import wavfile
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import edit as E
SR=48000; TMP=os.environ.get('SCORETMP','/tmp/score'); os.makedirs(TMP,exist_ok=True); SF=[p for p in ('/usr/share/sounds/sf3/MuseScore_General_Full.sf3','/usr/share/sounds/sf3/MuseScore_General_Lite.sf3','/usr/share/sounds/sf2/FluidR3_GM.sf2') if os.path.exists(p)][0]
END=E.TOTAL; N=int(END*SR); rng=np.random.RandomState(77)
# cut points (middle of every transition); each scene is a whole number of bars
order=[c[0] for c in E.CUT]; MID=[0.]+[E.T0[E.CUT[i+1][0]]+E.CUT[i][2]*.5 for i in range(len(E.CUT)-1)]; BARS=[6,4,4,4,4,4,4,4,4,4,4,6]; SEC={s:i for i,s in enumerate(order)}; HOMEBAR=(E.T0['home']+21.9-MID[-1])/6
def at(s,bar,beat=0.):
    i=SEC[s]; L=HOMEBAR if s=='home' else (MID[i+1]-MID[i])/BARS[i]; return MID[i]+(bar+beat/4.)*L
NOTE=dict(C=0,D=2,E=4,F=5,G=7,A=9,B=11)
def P(n):
    k=NOTE[n[0]]; i=1
    while n[i] in '#b': k+=1 if n[i]=='#' else -1; i+=1
    return k+12*(int(n[i:])+1)
CH={'D5':('D',[2,9]),'D':('D',[2,6,9]),'D9':('D',[2,4,6,9]),'Bm':('B',[11,2,6]),'Bm9':('B',[11,1,2,6]),'G':('G',[7,11,2]),'Gm7':('G',[7,11,2,6]),'G9':('G',[7,9,11,2]),'Em':('E',[4,7,11]),'Em7':('E',[4,7,11,2]),'Em9':('E',[4,6,7,11]),'A':('A',[9,1,4]),'As':('A',[9,2,4]),'D/F#':('F#',[2,6,9]),'A/C#':('C#',[9,1,4]),'F#m':('F#',[6,9,1]),'F#s':('F#',[6,11,1]),'F#':('F#',[6,10,1])}
HARM=dict(dawn=['D5','D5','D9','Bm','G9','As'],everest=['Bm','G','D','A'],zhangjiajie=['Em9','G','Bm','A'],fuji=['G','A','F#m','Bm'],moraine=['G','D/F#','Em7','A'],borabora=['D','A/C#','Bm','G'],reef=['Bm9','Gm7','Em9','As'],canyon=['D','G','Bm','A'],dunes=['Em','Bm','G','F#s'],uyuni=['Gm7','D/F#','Em7','As'],lofoten=['Bm','G','D','A'],home=['D','A/C#','Bm','G','Em7','As'])
TR={}
def tr(name,prog,gain=1.,pan=0.,rev=.35,detune=0,delay=0.): TR[name]=dict(p=prog,g=gain,pan=pan,rev=rev,d=detune,dl=delay,n=[],cc=[]); return name
def note(tk,t,dur,p,v,hum=.012): TR[tk]['n'].append((max(0,t+rng.randn()*hum),dur,p if isinstance(p,int) else P(p),int(np.clip(v+rng.randn()*3,1,126))))
def swell(tk,pts): TR[tk]['cc']+=pts        # (time, 0..127) expression, interpolated
tr('vl1',48,.80,-.45); tr('vl2',49,.60,.35,.4,7); tr('va',48,.60,.15,.35,-6); tr('vc',48,.80,.35); tr('cb',43,.75,.25,.25); tr('cel',42,.85,.2,.4); tr('hn',60,.95,-.25,.45); tr('hn2',60,.6,-.45,.5,6,.012); tr('tb',57,.45,.3,.4); tr('ch',52,.60,-.1,.6); tr('oo',53,.60,.1,.7); tr('fl',73,.72,-.12,.55); tr('eh',69,.85,.1,.55); tr('koto',107,.52,.3,.45); tr('pn',0,.86,-.05,.42); tr('hp',46,.80,.4,.45); tr('cl',8,.55,.35,.6); tr('gl',9,.30,-.35,.6); tr('sp',45,.50,-.2,.35); tr('st',48,.42,-.3,.3); tr('tm',47,.9,.1,.4); tr('trm',44,.40,-.3,.5)
def voicing(pcs,lo,hi,n,prev=None):
    c=[p for p in range(lo,hi+1) if p%12 in pcs]
    if prev:
        o=[]
        for q in prev:
            b=min((x for x in c if x not in o),key=lambda x:(abs(x-q),x)); o.append(b)
        return sorted(o)
    m=(lo+hi)/2; o=[]
    for x in sorted(c,key=lambda x:abs(x-m)):
        if len(o)<n: o.append(x)
    return sorted(o)
# dynamics per scene (start,end) 0..1
DY=dict(dawn=[.10,.26,.42,.62,.66,.86],everest=[.95,.92,.95,.84],zhangjiajie=[.40,.46,.52,.52],fuji=[.52,.58,.64,.66],moraine=[.44,.52,.56,.62],borabora=[.74,.80,.86,.92],reef=[.34,.38,.46,.72],canyon=[1.,.98,1.,.88],dunes=[.44,.50,.52,.50],uyuni=[.24,.30,.36,.42],lofoten=[.46,.60,.74,.92],home=[1.,1.,.98,.84,.52,.34])
prev=None
for s in order:
    for b,h in enumerate(HARM[s]):
        root,pcs=CH[h]; d=DY[s][b]; t0,t1=at(s,b),at(s,b+1) if b+1<len(HARM[s]) or s=='home' else at(s,b)+(at(s,1)-at(s,0)); L=t1-t0; v=int(34+74*d)
        r=P(root+'2'); r=r-12 if r>P('A2') else r
        if s!='uyuni': note('cb',t0,L*1.02,r if r>=28 else r+12,v*.92); 
        note('vc',t0,L*1.02,r+12 if r<P('E2')+0 else r,v)
        if s in('everest','canyon','home','borabora','lofoten') and b<4: note('vc',t0,L*1.02,r+19 if (r+19)%12 in pcs else r+12,v*.85)
        prev=voicing(pcs,P('F#3'),P('D5'),4,prev); prev=[min(max(x,P('D3')),P('E5')) for x in prev]
        thin=s in('uyuni','reef','zhangjiajie')
        for i,x in enumerate(prev):
            if i<2: note('va',t0,L*1.03,x,v*(.8 if thin else .95))
            else: note('vl2',t0,L*1.03,x,v*(.72 if thin else .92))
        if d>.70:
            for x in prev[1:]: note('ch',t0,L*1.02,x,int(30+74*d))
            for x in (r+12,r+19): note('tb',t0,L*.97,x,int(20+66*d))
        if s in('reef','lofoten','uyuni','dawn') and d<=.75:
            for x in prev[1:4]: note('oo',t0,L*1.03,x,int(40+50*d))
def mel(tk,s,L,vel=1.,oct=0):
    """[(bar,beat,beats,note)]"""
    for b,bt,n,p in L: t=at(s,b,bt); d=DY[s][min(b,len(DY[s])-1)]; note(tk,t,(at(s,b,bt+n)-t)*1.03,P(p)+12*oct,int((44+66*d)*vel),.016)
THE=[(0,0,2,'A4'),(0,2,1,'D5'),(0,3,1,'E5'),(1,0,3,'F#5'),(1,3,1,'E5')]
mel('pn','dawn',[(1,0,2,'A4'),(1,2,2,'D5'),(2,0,2,'F#5'),(2,2,2,'E5'),(3,0,1.5,'D5'),(3,1.5,2.5,'F#5'),(4,0,2,'A5'),(4,2,2,'B5')],1.15); mel('pn','dawn',[(0,2,4,'D3'),(1,0,4,'D2'),(2,0,4,'D3'),(3,0,4,'B2'),(4,0,4,'G2')],.9)
mel('hn','dawn',[(3,0,2,'F#4'),(3,2,1,'B4'),(3,3,1,'C#5'),(4,0,3,'D5'),(4,3,1,'B4'),(5,0,2,'A4'),(5,2,2,'E5')],.80); mel('vl1','dawn',[(3,0,4,'F#5'),(4,0,4,'D5'),(4,0,4,'A5'),(5,0,4,'E5'),(5,0,4,'A5')],.8)
EV=[(0,0,2,'F#4'),(0,2,1,'B4'),(0,3,1,'C#5'),(1,0,3,'D5'),(1,3,1,'C#5'),(2,0,2,'A4'),(2,2,1,'D5'),(2,3,1,'E5'),(3,0,2.5,'E5'),(3,2.5,1.5,'C#5')]
mel('hn','everest',EV); mel('hn2','everest',EV,.9); mel('vl1','everest',[(0,0,4,'D6'),(1,0,4,'D6'),(1,0,4,'B5'),(2,0,4,'A5'),(2,0,4,'F#5'),(3,0,2.5,'E5'),(3,2.5,1.5,'C#5')],.86)
FL=[(0,.0,1.5,'B5'),(0,1.5,.5,'A5'),(0,2,2,'G5'),(1,0,1,'D5'),(1,1,1,'G5'),(1,2,2,'A5'),(2,0,1.5,'F#5'),(2,1.5,.5,'E5'),(2,2,2,'D5'),(3,0,3.2,'E5')]; mel('fl','zhangjiajie',FL,1.02)
FJ=[(0,0,2,'B4'),(0,2,2,'D5'),(1,0,3,'E5'),(1,3,1,'F#5'),(2,0,2,'A5'),(2,2,2,'F#5'),(3,0,2.5,'F#5'),(3,2.5,1.5,'E5')]; mel('vl1','fuji',FJ,.96); mel('fl','fuji',[(2,0,2,'C#6'),(2,2,2,'A5'),(3,0,3,'B5')],.62)
mel('cel','moraine',[(0,0,2,'B3'),(0,2,1,'D4'),(0,3,1,'E4'),(1,0,3,'F#4'),(1,3,1,'E4'),(2,0,2,'G4'),(2,2,1,'F#4'),(2,3,1,'E4'),(3,0,3,'E4'),(3,3,1,'C#4')],1.12); mel('vl1','moraine',[(2,0,4,'B5'),(3,0,4,'A5')],.55)
BB=[(0,0,2,'A4'),(0,2,1,'D5'),(0,3,1,'E5'),(1,0,2.5,'E5'),(1,2.5,1.5,'C#5'),(2,0,2,'D5'),(2,2,1,'F#5'),(2,3,1,'A5'),(3,0,2.5,'B5'),(3,2.5,1.,'A5')]; mel('vl1','borabora',BB); mel('vl1','borabora',BB,.7,1); mel('hn','borabora',BB,.62); mel('gl','borabora',BB,.55,1)
mel('oo','reef',[(0,0,4,'F#5'),(1,0,4,'D5'),(2,0,4,'G5'),(3,0,3,'E5')],.72); mel('cel','reef',[(1,0,2,'D4'),(1,2,2,'F#4'),(2,0,3,'G4'),(2,3,1,'F#4'),(3,0,4,'E4')],.8)
CA=THE+[(2,0,2,'D5'),(2,2,1,'F#5'),(2,3,1,'A5'),(3,0,2.5,'A5'),(3,2.5,1.5,'E5')]; mel('hn','canyon',CA,1.,-0); mel('hn2','canyon',CA,.95,-1); mel('vl1','canyon',CA,1.,0); mel('vl1','canyon',CA,.85,1)
mel('eh','dunes',[(0,0,1.5,'B4'),(0,1.5,.5,'C#5'),(0,2,2,'E5'),(1,0,1,'D5'),(1,1,.5,'E5'),(1,1.5,.5,'D5'),(1,2,2,'B4'),(2,0,1.5,'B4'),(2,1.5,.5,'A4'),(2,2,1,'G4'),(2,3,1,'A4'),(3,0,3.2,'F#4')],1.12)
mel('pn','uyuni',[(0,0,2,'F#5'),(0,2,2,'B4'),(1,0,2,'A5'),(1,2,2,'F#5'),(2,0,1.5,'G5'),(2,1.5,2.5,'D5'),(3,0,2,'E5'),(3,2,2,'A4')],1.25); mel('pn','uyuni',[(0,0,4,'G2'),(0,1,3,'D3'),(1,0,4,'F#2'),(1,1,3,'D3'),(2,0,4,'E2'),(2,1,3,'B2'),(3,0,4,'A2'),(3,1,3,'E3')],1.); mel('vl1','uyuni',[(0,0,4,'B5'),(1,0,4,'A5'),(2,0,4,'G5'),(3,0,4,'E5')],.55)
mel('vl1','lofoten',[(0,0,2,'F#5'),(0,2,2,'B5'),(1,0,3,'D6'),(1,3,1,'B5'),(2,0,2,'A5'),(2,2,2,'F#5'),(3,0,4,'E5')],.86); mel('hn','lofoten',[(2,0,2,'A4'),(2,2,1,'D5'),(2,3,1,'F#5'),(3,0,2,'E5'),(3,2,2,'C#5')],.8)
HM=[(0,0,2,'A4'),(0,2,1,'D5'),(0,3,1,'E5'),(1,0,2,'F#5'),(1,2,2,'E5'),(2,0,2,'D5'),(2,2,1,'F#5'),(2,3,1,'A5'),(3,0,3,'B5'),(3,3,1,'A5')]; mel('hn','home',HM); mel('hn2','home',HM,.9,-1); mel('vl1','home',HM,1.); mel('vl1','home',HM,.85,1); mel('vl1','home',[(4,0,2,'G5'),(4,2,1,'F#5'),(4,3,1,'E5'),(5,0,3,'E5')],.9)
mel('pn','home',[(4,0,2,'G5'),(4,2,1,'F#5'),(4,3,1,'E5'),(5,0,2,'E5'),(5,2,1,'D5'),(5,3,1,'C#5')],1.05)
F=at('home',6)
for p,dl,v in (('D2',0,60),('A2',.05,48),('F#3',.35,46),('D4',.7,50),('A4',1.05,48),('D5',1.4,54),('F#5',2.2,40),('D6',3.0,34)): note('pn',F+dl,8,p,v)
for tk,p,v in (('cb','D2',50),('vc','A2',52),('va','D3',50),('va','F#3',46),('vl2','A3',46),('vl1','D5',44),('vl1','F#5',36),('oo','A4',46),('oo','D5',44)): note(tk,F,END-F+1,p,v)
# moving parts
def arp(tk,s,bars,pat,div,oct=0,v=.6,lo=P('D4')):
    for b in bars:
        root,pcs=CH[HARM[s][b]]; c=[x for x in range(lo,lo+30) if x%12 in pcs]; n=int(4*div)
        for i in range(n): d=DY[s][b]; q=pat[i%len(pat)]; note(tk,at(s,b,i/div),(at(s,1)-at(s,0))/4/div*2.2,c[min(q,len(c)-1)]+12*oct,int((30+62*d)*v*(1.14 if i%int(div)==0 else .92)),.007)
arp('hp','zhangjiajie',range(4),[0,2,3,5,4,3,2,1],2,0,1.0,P('B3')); arp('sp','zhangjiajie',range(4),[0,3,1,4],1,-1,.9); arp('koto','fuji',range(4),[0,2,4,3,5,4,2,1],2,0,.95,P('F#4')); arp('hp','fuji',range(4),[0,1,2,3,4,3,2,1],2,0,.7,P('D3')); arp('pn','moraine',range(4),[0,1,2,3,4,3,2,1],2,0,.88,P('D3')); arp('hp','borabora',range(4),[0,1,2,3,4,5,4,3],4,0,.55,P('A3'))
for s,bars in (('everest',range(4)),('borabora',range(4)),('canyon',range(4)),('lofoten',(2,3)),('home',range(4))): arp('st',s,bars,[0,2,1,2],4,0,.85,P('D4')); arp('sp',s,bars,[0,1],2,-1,.85)
arp('cl','reef',range(4),[0,2,4,6,5,3],3,0,.95,P('F#5')); arp('hp','reef',range(4),[0,3,2,4],1,0,.8,P('B3')); arp('cl','uyuni',(1,2,3),[4,2,5,3],1,0,.62,P('D5')); arp('hp','lofoten',range(4),[0,1,2,3,4,5,4,3],3,0,.85,P('B3')); arp('cl','lofoten',(0,1),[0,3,5,2],2,0,.6,P('D5')); arp('hp','dawn',(3,4,5),[0,1,2,3,4,5,6,5],2,0,.75,P('B3'))
for s in('uyuni',): 
    for b in range(4): note('trm',at(s,b),(at(s,1)-at(s,0))*1.02,voicing(CH[HARM[s][b]][1],P('D5'),P('B5'),1)[0],34)
for s,bars in (('everest',(0,1,2,3)),('canyon',(0,1,2,3)),('home',(0,1,2,3)),('borabora',(0,2)),('lofoten',(2,3))):
    for b in bars:
        r=P(CH[HARM[s][b]][0]+'2'); note('tm',at(s,b),2.,r,int(62+44*DY[s][b])); 
        if DY[s][b]>.9: note('tm',at(s,b,3),.8,r,72); note('tm',at(s,b,3.5),.8,r,84)
for s in('dawn','reef','lofoten'):                      # timpani roll into the big arrivals
    b=len(HARM[s])-1; x=at(s,b,2); y=MID[SEC[s]+1]; n=int((y-x)*15)
    for i in range(n): note('tm',x+(y-x)*i/n,.3,'A2',int(20+76*(i/n)**1.6),.006)
def render(k):
    q=TR[k]; m=mido.MidiFile(ticks_per_beat=500); t=mido.MidiTrack(); m.tracks.append(t); ev=[(0,0,mido.MetaMessage('set_tempo',tempo=500000)),(0,0,mido.Message('program_change',program=q['p'])),(0,0,mido.Message('control_change',control=7,value=110)),(0,0,mido.Message('control_change',control=64,value=0)),(0,0,mido.Message('pitchwheel',pitch=int(q['d']*8192/200)))]
    for a,d,p,v in q['n']: a+=q['dl']; ev+= [(a,2,mido.Message('note_on',note=int(p),velocity=v)),(a+max(d,.05),1,mido.Message('note_off',note=int(p),velocity=40))]
    if k=='pn' or k=='hp':
        for s in order:
            for b in range(BARS[SEC[s]]): x=at(s,b); ev+=[(x-.01,0,mido.Message('control_change',control=64,value=0)),(x+.06,3,mido.Message('control_change',control=64,value=127))]
        ev+=[(F-.01,0,mido.Message('control_change',control=64,value=0)),(F+.05,3,mido.Message('control_change',control=64,value=127))]
    ev.sort(key=lambda e:(e[0],e[1])); l=0
    for a,_,g in ev: n=int(max(a,0)*1000); t.append(g.copy(time=max(0,n-l))); l=max(l,n)
    m.save(f'{TMP}/{k}.mid'); subprocess.run(['fluidsynth','-ni','-q','-r',str(SR),'-R','0','-C','0','-g','0.5','-o','synth.polyphony=512','-F',f'{TMP}/{k}.wav',SF,f'{TMP}/{k}.mid'],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    _,a=wavfile.read(f'{TMP}/{k}.wav'); a=a.astype('f4')/32768; a=np.pad(a,((0,max(0,N-len(a))),(0,0)))[:N]; x=a.mean(1)*.35; l_,r_=a[:,0]*.65+x,a[:,1]*.65+x; pn=q['pan']; o=np.stack([l_*np.sqrt((1-pn)/1.),r_*np.sqrt((1+pn)/1.)],1)*q['g']; return k,o
def lp(x,f,o=2): return sg.sosfilt(sg.butter(o,f,'low',fs=SR,output='sos'),x,axis=0)
def hp(x,f,o=2): return sg.sosfilt(sg.butter(o,f,'high',fs=SR,output='sos'),x,axis=0)
def bp(x,a,b,o=2): return sg.sosfilt(sg.butter(o,[a,b],'band',fs=SR,output='sos'),x,axis=0)
def ir(T,seed,bright=6500,pre=.022):
    r=np.random.RandomState(seed); n=int(T*1.35*SR); t=np.arange(n)/SR; x=r.randn(n,2); lo=lp(x,420)*np.exp(-t*6.9/(T*1.15))[:,None]*1.5; mi=bp(x,420,3000)*np.exp(-t*6.9/T)[:,None]; hi=bp(x,3000,bright)*np.exp(-t*6.9/(T*.52))[:,None]*.75; y=lo+mi+hi; y*=np.minimum(1,t/.018)[:,None]; y=np.pad(y,((int(pre*SR),0),(0,0))); return y/np.sqrt((y**2).sum(0))
def conv(x,h): return np.stack([sg.oaconvolve(x[:,c],h[:,c])[:N] for c in(0,1)],1)
def env(pts): t=np.arange(N)/SR; return np.interp(t,[p[0] for p in pts],[p[1] for p in pts])[:,None].astype('f4')
def noise(seed): return np.random.RandomState(seed).randn(N,2).astype('f4')
def slow(seed,f,lo=0.,hi=1.):
    r=np.random.RandomState(seed); n=int(END*f)+4; k=r.rand(n,2); t=np.arange(N)/SR*f; i=t.astype(int); u=t-i; u=u*u*(3-2*u); return (lo+(hi-lo)*(k[i]*(1-u)[:,None]+k[i+1]*u[:,None])).astype('f4')
def place(o,x,t,g=1.):
    i=int(t*SR); 
    if i<0: x=x[-i:]; i=0
    n=min(len(x),N-i); 
    if n>0: o[i:i+n]+=x[:n]*g
def hit(f0=95,f1=42,T=1.9,seed=0):
    t=np.arange(int(T*SR))/SR; f=f1+(f0-f1)*np.exp(-t*26); x=np.sin(2*np.pi*np.cumsum(f)/SR)*np.exp(-t*3.0); r=np.random.RandomState(seed); c=lp(r.randn(len(t)),1500)*np.exp(-t*55)*1.6; s=lp(r.randn(len(t)),260)*np.exp(-t*8)*1.5; y=np.tanh((x+c+s)*1.2); return np.stack([y,y],1).astype('f4')
def cym(T,seed,rev=True):
    n=int(T*SR); r=np.random.RandomState(seed); x=hp(r.randn(n,2),3200)*.6+bp(r.randn(n,2),900,3500)*.35; u=np.arange(n)/n; e=(u**3.2 if rev else np.exp(-u*5.5)); return (x*e[:,None]).astype('f4')
def pad():
    """warm detuned pad following the harmony, under everything"""
    o=np.zeros((N,2),'f4'); r=np.random.RandomState(5)
    for s in order:
        for b,h in enumerate(HARM[s]+(['D'] if s=='home' else [])):
            root,pcs=CH[h]; t0=at(s,b); L=(at(s,1)-at(s,0)) if not(s=='home' and b==6) else END-t0; d=(DY[s]+[.3])[b]; n=int((L+1.6)*SR); t=np.arange(n)/SR; e=np.minimum(1,t/1.1)*np.minimum(1,np.maximum(0,(L+1.6-t)/1.6)); q=P(root+'2'); q=q-12 if q>P('A2') else q; ns=[q]+voicing(pcs,P('A2'),P('A4'),4); x=np.zeros((n,2))
            for i,m in enumerate(ns):
                for c in(0,1):
                    for k in range(3): f=440*2**((m-69)/12+r.randn()*.0042); ph=2*np.pi*(f*t+r.rand()); x[:,c]+=(np.sin(ph)+.36*np.sin(2*ph+r.rand())+.15*np.sin(3*ph)+.06*np.sin(4*ph))*(.9 if i==0 else .42)
            place(o,(x*e[:,None]*(.35+.4*d)).astype('f4'),t0-.35)
    return lp(o,1500)*.030
def birds(o,t0,t1,n,seed,g):
    r=np.random.RandomState(seed)
    for _ in range(n):
        t=r.uniform(t0,t1); f=r.uniform(2300,4600); pan=r.uniform(-.8,.8)
        for k in range(r.randint(2,6)):
            d=r.uniform(.05,.14); m=int(d*SR); u=np.arange(m)/m; ff=f*(1+r.uniform(-.22,.22)*u+.05*np.sin(u*r.uniform(10,40))); x=np.sin(2*np.pi*np.cumsum(ff)/SR)*np.sin(np.pi*u)**1.4; place(o,np.stack([x*np.sqrt((1-pan)/2),x*np.sqrt((1+pan)/2)],1).astype('f4'),t,g*r.uniform(.3,1.)); t+=d+r.uniform(.03,.12)
def fx():
    c=dict(zip(order,MID)); e=dict(zip(order,MID[1:]+[END])); dry=np.zeros((N,2),'f4'); wet=np.zeros((N,2),'f4'); w=noise(1); g=slow(2,.45,.35,1.)
    S=lambda s,a=1.6,b=1.6: env([(c[s]-a,0),(c[s]+a*.4,1),(e[s]-b*.5,1),(e[s]+b*.6,0)]); wind=lp(hp(w,160),900)*slow(3,.6,.2,1.)+bp(w,480,760,1)*slow(4,.35,0,1.)**2*1.3
    dry+=wind*(S('everest')*.125+S('canyon')*.055+S('dunes')*.070+S('zhangjiajie')*.026+S('fuji')*.022+S('lofoten')*.038); dry+=lp(noise(5),75)*(S('dawn',.1,2.)*.16+S('home')*.13)*slow(6,.2,.6,1.)
    sea=noise(7); wv=(np.maximum(0,np.sin(2*np.pi*np.arange(N)/SR/5.6))**2.2)[:,None].astype('f4'); dry+=lp(hp(sea,240),2600)*(S('borabora')*.052+S('lofoten')*.040)*(.25+.75*wv); dry+=bp(noise(8),500,1900)*S('moraine')*.016*slow(9,2.2,.1,1.)
    u=noise(10); dry+=lp(u,190)*S('reef',.25,1.0)*.21*slow(11,.5,.5,1.); r=np.random.RandomState(12)
    birds(wet,c['zhangjiajie']+.8,e['zhangjiajie']-1,13,13,.016); birds(wet,c['fuji']+.3,e['fuji']-1,16,14,.018); birds(wet,c['moraine']+1.5,e['moraine']-2,5,15,.011)
    T=c['reef']; m=int(2.6*SR); t=np.arange(m)/SR; q=np.random.RandomState(16).randn(m,2); sp=hp(q,500)*np.exp(-t*7)[:,None]*.50+lp(q,420)*np.exp(-t*2.6)[:,None]*1.7; place(dry,sp.astype('f4'),T-.28,.36); place(dry,hit(70,30,1.8,3),T-.26,.42)
    for i in range(150):
        tt=T+abs(r.randn())*1.5+r.rand()*.3 if i<95 else r.uniform(T+1.5,e['reef']-1.); f=r.uniform(260,1000); d=r.uniform(.03,.10); m=int(d*SR); v=np.arange(m)/m; x=np.sin(2*np.pi*np.cumsum(f*(1+.9*v))/SR)*np.sin(np.pi*v)**.8*np.exp(-v*2); pn=r.uniform(-.8,.8); place(wet,np.stack([x*(1-pn),x*(1+pn)],1).astype('f4'),tt,.030 if i<95 else .013)
    for i in range(7): tt=r.uniform(c['uyuni']+1,e['uyuni']-2); f=r.uniform(900,1700); m=int(.16*SR); v=np.arange(m)/SR; x=np.sin(2*np.pi*f*(v+.9*v*v))*np.exp(-v*34); place(wet,np.stack([x,x],1).astype('f4'),tt,.028)
    for s,g_ in (('everest',.115),('zhangjiajie',.05),('fuji',.05),('moraine',.035),('borabora',.06),('reef',.07),('canyon',.12),('dunes',.06),('uyuni',.03),('lofoten',.05),('home',.12)):
        big=g_>.1; place(wet,cym(3.4 if big else 2.2,hash(s)%999 if False else sum(map(ord,s))),c[s]-(3.4 if big else 2.2),g_*.75); L=2.2; m=int(L*SR); v=np.arange(m)/m; x=np.random.RandomState(sum(map(ord,s))+1).randn(m,2); y=np.zeros_like(x)
        for k in range(12): a,b=int(k*m/12),int((k+1)*m/12); 
        wh=bp(x,180,1300)*(np.exp(-((v-.5)/.17)**2))[:,None]; place(dry,wh.astype('f4'),c[s]-L/2,g_*.62)
        if big: place(wet,cym(4.5,sum(map(ord,s))+9,False),c[s],g_*1.0); place(dry,hit(105,38,2.6,4),c[s],.62); place(wet,hit(105,38,2.6,5),c[s],.30)
    for s,bars in (('everest',(1,2,3)),('canyon',(1,2,3)),('home',(1,2,3)),('borabora',(0,1,2,3)),('lofoten',(2,3))):
        k=dict(borabora=.17,lofoten=.22).get(s,.36)
        for b in bars:
            for bt,a in ((0,1.),(1.5,.45),(2,.7),(3,.5),(3.5,.55)): place(dry,hit(120,52,1.1,int(b*7+bt*2)),at(s,b,bt),k*a); place(wet,hit(120,52,1.1,int(b*5+bt)),at(s,b,bt),k*a*.4)
    for b in range(4):
        for bt,a in ((0,1.),(1.5,.4),(2,.6),(2.75,.35),(3,.5)): place(wet,hit(170,88,.6,int(b*3+bt)),at('dunes',b,bt),.12*a); place(dry,hit(170,88,.6,int(b*3+bt)),at('dunes',b,bt),.13*a)
    return dry,wet
def main(out):
    with ThreadPoolExecutor(4) as X: R=dict(X.map(render,TR))
    dry=np.zeros((N,2),'f4'); send=np.zeros((N,2),'f4')
    for k,x in R.items():
        if k in('vl1','vl2','va','vc','ch','st'): x=lp(x,9000)
        dry+=x*(1-TR[k]['rev']*.45); send+=x*TR[k]['rev']
    p=pad(); dry+=p*.8; send+=p*.5; H=ir(3.3,21); wet=conv(send,H)
    # shimmer: an octave-up halo in the open, quiet scenes
    sh=sg.resample_poly(send,1,2,axis=0); m=len(sh); sm=np.zeros_like(send); g=int(.18*SR); win=np.hanning(g)[:,None]
    for i in range(0,N-g,g//2): j=int((i)%max(1,m-g)) if False else min(int(i/2)+0,m-g); a=sh[min(int(i//2),m-g):][:g] if False else send[i:i+g]; q=np.zeros((g,2)); s_=a[::2]; q[:len(s_)]=s_; q[len(s_):len(s_)*2]=s_[:g-len(s_)]; sm[i:i+g]+=(q*win).astype('f4')
    c=dict(zip(order,MID)); e_=env([(0,.5),(c['everest'],.25),(c['reef']-1,.2),(c['reef']+1,.75),(c['canyon']-1,.6),(c['canyon'],.15),(c['uyuni']-1,.2),(c['uyuni']+1,.85),(c['lofoten']+6,.7),(c['home'],.3),(c['home']+14,.4),(END,.8)]); shw=conv(hp(sm,700)*e_,ir(4.8,22,9000)); mus=dry+wet*1.15+shw*.32
    # under water the orchestra is heard through water
    U=env([(c['reef']-.10,0),(c['reef']+.12,1),(c['canyon']-3.2,1),(c['canyon']-.2,0)]); mus=mus*(1-U)+(lp(mus,900,2)*1.18+mus*.10)*U
    d,w=fx(); f=d+conv(w,ir(2.6,23))*1.1+w*.35; x=mus*1.0+f*.85; x=hp(x,26); x*=env([(0,0),(1.2,1),(END-3.2,1),(END-.15,0),(END,0)])**1.2
    r=np.sqrt(sg.lfilter([1-np.exp(-1/(SR*.25))],[1,-np.exp(-1/(SR*.25))],(x**2).mean(1))+1e-9); ref=np.percentile(r,72); gn=np.minimum(1.35,(np.maximum(r,ref*.05)/ref)**-.20); x=x*gn[:,None]
    x/=np.percentile(np.abs(x),99.97)/.80; pk=np.abs(x).max(1); from scipy.ndimage import maximum_filter1d,uniform_filter1d; n=int(.006*SR); q=np.minimum(1,.86/np.maximum(maximum_filter1d(pk,2*n+1),1e-6)); q=uniform_filter1d(q,n); x=np.clip(x*q[:,None],-.89,.89); wavfile.write(out,SR,(x*32767).astype('int16')); np.save(TMP+'/rms.npy',r); return R
if __name__=='__main__': main(sys.argv[1])
