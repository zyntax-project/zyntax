import subprocess,os,re,statistics as st,glob,resource,time
P='/tmp/p'; os.makedirs(P,exist_ok=True)
def w(n,s): open(f'{P}/{n}','w').write(s); return f'{P}/{n}'
progs={
 'zynml': {
  'empty': w('empty.zynml','def main() { }\n'),
  'prelude': w('prelude.zynml','import prelude\ndef main() { }\n'),
  'hello': w('hello.zynml','import prelude\ndef main() { let s = "abc"\n for c in s { println(c) }\n let xs: List<i64> = [1, 2]\n for x in xs { println(x) } }\n'),
 }, 'zylua': {'empty': w('empty.lua','')}, 'zypy': {'empty': w('empty.py','')}}
def cmd(v,b,f,prof=None):
    e=f'{v}/target/release/{b}'
    if b=='zynml': return [e,'run']+(['--profile',prof] if prof else [])+[f]
    if b=='zypy': return [e,'run',f]
    return [e,f]
def once(c):
    t=time.perf_counter(); p=subprocess.Popen(c,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
    _,status,ru=os.wait4(p.pid,0); d=(time.perf_counter()-t)*1000; p.returncode=os.waitstatus_to_exitcode(status)
    if p.returncode: print(c,p.returncode,p.stderr.read()[-500:])
    p.stderr.close()
    return d,ru.ru_maxrss/1024
def ab(name,cb,ca,n):
    r={'b':[],'a':[]}
    for i in range(n):
        for k,c in ((('b',cb),('a',ca)) if i%2 else (('a',ca),('b',cb))): r[k].append(once(c))
    f=lambda k,i: st.median(x[i] for x in r[k])
    print(f"{name:34} base {f('b',0):9.2f} ms {f('b',1):7.1f} MB  new {f('a',0):9.2f} ms {f('a',1):7.1f} MB  ratio {f('a',0)/f('b',0):.3f}",flush=True)
def instr(c):
    r=subprocess.run(['valgrind','--tool=cachegrind','--cache-sim=no','--cachegrind-out-file=/dev/null','--smc-check=all']+c,capture_output=True,text=True)
    m=re.search(r'I\s+refs:\s+([\d,]+)',r.stderr); return m[1] if m else r.stderr[-300:]
os.system('lscpu | grep "Model name"')
for b,ps in progs.items():
    for n,f in ps.items():
        for prof in (['classic','tiered-prod'] if b=='zynml' else [None]):
            print(b,n,prof,'instructions base',[instr(cmd('base',b,f,prof)) for _ in range(2)],'new',[instr(cmd('alt',b,f,prof)) for _ in range(2)],flush=True)
            ab(f'{b} {n} {prof or ""}',cmd('base',b,f,prof),cmd('alt',b,f,prof),150)
S='''import prelude
def main() {
    let mut s = "%s"
    for i in range(0, 16) { s = s + s }
    let mut t: i64 = 0
    for round in range(0, %d) { t = t + s.into_iter().filter(def(c): c != 'a').count() }
    println(t)
}
'''
for name,t in (('ascii','abcdefgh'),('mixed','aéb€cdef')):
    for n in (10,40): 
        f=w(f's{name}{n}.zynml',S%(t,n))
        for prof in ('classic','tiered-prod'):
            r=[once(cmd('alt','zynml',f,prof)) for _ in range(5)]
            print(f'steps {name} {n*8*65536} {prof}',min(x[0] for x in r),'ms',r[0][1],'MB',flush=True)
for k,mk in (('short','8'),('long','16')):
    for name,t in (('ascii','abcdefgh'),('mixed','aéb€cdef')):
        reps=40 if k=='long' else 40*256
        f=w('x.zynml',(S%(t,reps)).replace('range(0, 16)',f'range(0, {mk})'))
        r=[once(cmd('alt','zynml',f,'classic')) for _ in range(5)]
        print(f'same number of steps, {k} {name}',min(x[0] for x in r),'ms',flush=True)
for f in sorted(glob.glob('alt/crates/zyntax_lua/benchmarks/*.lua')): ab('lua '+os.path.basename(f),cmd('base','zylua',f),cmd('alt','zylua',f),15)
for f in sorted(glob.glob('alt/crates/zyntax_python/benchmarks/bench_*.py')): ab('py '+os.path.basename(f),cmd('base','zypy',f),cmd('alt','zypy',f),9)
