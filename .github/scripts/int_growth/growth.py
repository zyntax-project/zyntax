"""Which ints of a program can grow without bound, read from its syntax.

A graph of what flows into what. A cycle through a product, a power or a
shift grows by a factor, and a cycle two of whose arms meet in one sum does
too. Either, outside a size and outside a loop its own value ends, says the
program needs exact ints. FLAT=1 takes a container and what it holds as one.
"""
import ast, sys, collections, os
FLAT=os.environ.get('FLAT')=='1'
def elem(n): return n if FLAT else ('e',)+n
def lit(e):
    try: v=ast.literal_eval(e)
    except Exception: return None
    return v if isinstance(v,(int,float)) and not isinstance(v,bool) else None
class G:
    def __init__(s,t):
        s.edges=[]; s.flt=set(); s.op=0; s.funcs={}; s.meth=collections.defaultdict(list); s.guard=set(); s.shl=[]; s.mod=set(); s.cls={}
        s.glob=set(); s.ranges={}; s.size=set()
        for c in t.body:
            if isinstance(c,ast.ClassDef): s.cls[c.name]=c
        def reg(b,cls):
            for n in b:
                if isinstance(n,ast.ClassDef): reg(n.body,n.name)
                elif isinstance(n,ast.FunctionDef):
                    q=(cls+'.' if cls else '')+n.name; s.funcs[q]=n
                    if cls: s.meth[n.name].append(q)
        reg(t.body,None)
        for n in t.body:
            for x in ast.walk(n) if not isinstance(n,(ast.FunctionDef,ast.ClassDef)) else []:
                if isinstance(x,ast.Name) and isinstance(x.ctx,ast.Store): s.glob.add(x.id)
        s.fn='';s.locals=set(); s.outer=[]; s.block([n for n in t.body if not isinstance(n,(ast.FunctionDef,ast.ClassDef))])
        for q,f in list(s.funcs.items()):
            s.fn=q; decl={g for x in ast.walk(f) if isinstance(x,ast.Global) for g in x.names}
            s.locals={a.arg for a in f.args.args}|{x.id for x in ast.walk(f) if isinstance(x,ast.Name) and isinstance(x.ctx,ast.Store)}-decl
            off=len(f.args.args)-len(f.args.defaults)
            for a,d in zip(f.args.args[off:],f.args.defaults): s.flow(('v',q,a.arg),d)
            s.outer=[]; s.block(f.body)
    def var(s,n):
        if n in s.locals: return ('v',s.fn,n)
        for q,names in reversed(s.outer):
            if n in names: return ('v',q,n)
        return ('v','',n)
    def node(s,e):
        if isinstance(e,ast.Name): return s.var(e.id)
        if isinstance(e,ast.Attribute): return ('f',e.attr)
        if isinstance(e,ast.Subscript):
            b=s.node(e.value); return elem(b) if b else None
    def ev(s,e):
        """[(src,kind,op,line)], isfloat"""
        if e is None: return [],False
        v=lit(e)
        if v is not None: return [],isinstance(v,float)
        if isinstance(e,(ast.Name,ast.Attribute,ast.Subscript)):
            if isinstance(e,ast.Subscript): s.ev(e.slice)
            if isinstance(e,ast.Attribute) and e.attr in('pi','e'): return [],True
            n=s.node(e); return ([(n,'c',0,e.lineno)] if n else []),False
        if isinstance(e,ast.BinOp):
            l,lf=s.ev(e.left); r,rf=s.ev(e.right); o=e.op; s.op+=1; k=s.op; f=lf or rf
            def seq(x):
                if isinstance(x,ast.BinOp): return isinstance(x.op,ast.Add) and (seq(x.left) or seq(x.right))
                if isinstance(x,ast.Subscript): return isinstance(x.slice,ast.Slice)
                return isinstance(x,(ast.List,ast.Constant,ast.Tuple,ast.ListComp)) and lit(x) is None
            if seq(e.left) or seq(e.right):
                if isinstance(o,ast.Mult): s.size|={n for n,*_ in l+r}
                elif FLAT: return l+r,f
                return [],False
            if isinstance(o,ast.Div): return l+r,True
            if isinstance(o,(ast.Add,ast.Sub,ast.BitOr,ast.BitXor)):
                t='a' if isinstance(o,(ast.Add,ast.Sub)) else 'c'
                return [(n,q if q=='g' else t,(k,0),ln) for n,q,_,ln in l]+[(n,q if q=='g' else t,(k,1),ln) for n,q,_,ln in r],f
            if isinstance(o,ast.Mult):
                if lit(e.left) in(1,-1) or lit(e.right) in(1,-1): return l+r,f
                return [(n,'g',(k,i),e.lineno) for i,x in enumerate((l,r)) for n,_,_,_ in x],f
            if isinstance(o,(ast.LShift,ast.RShift)): s.size|={n for n,*_ in r}
            if isinstance(o,ast.LShift):
                if lit(e.right) is None: s.shl.append((e.lineno,ast.unparse(e)))
                return [(n,'g',(k,0),e.lineno) for n,*_ in l],False
            if isinstance(o,ast.Pow):
                if lit(e.right) is None and not f: s.shl.append((e.lineno,ast.unparse(e)))
                return [(n,'g',(k,0),e.lineno) for n,*_ in l],f
            if isinstance(o,ast.Mod):
                return ([] if lit(e.right) is not None else r),f
            if isinstance(o,ast.BitAnd):
                return ([] if (lit(e.right) is not None or lit(e.left) is not None) else l+r),False
            return l,f
        if isinstance(e,ast.UnaryOp): return s.ev(e.operand)
        if isinstance(e,ast.IfExp):
            a,x=s.ev(e.body); b,y=s.ev(e.orelse); s.ev(e.test); return a+b,x or y
        if isinstance(e,ast.Call):
            if getattr(e.func,'id',getattr(e.func,'attr',None))=='reduce' and e.args and isinstance(e.args[0],ast.Lambda):
                lam=e.args[0]; q='lambda%d'%e.lineno; keep=(s.fn,s.locals); s.outer.append(keep)
                s.fn=q; s.locals={a.arg for a in lam.args.args}
                body=s.ev(lam.body); acc=('v',q,lam.args.args[0].arg); s.add(acc,*body)
                s.fn,s.locals=keep; s.outer.pop()
            args=[s.ev(a) for a in e.args]
            nm=e.func.id if isinstance(e.func,ast.Name) else e.func.attr if isinstance(e.func,ast.Attribute) else None
            if nm in('min','max','abs','sum','sorted','list','tuple'): return sum((a for a,_ in args),[]),any(f for _,f in args)
            if nm in('range','xrange'):
                for a,_ in args: s.size|={n for n,*_ in a}
            if nm in('range','xrange'): return sum((a for a,_ in args),[]),False
            if nm in('zip','enumerate','reversed'): return sum((a for a,_ in args),[]),any(f for _,f in args)
            if nm in('sqrt','sin','cos','float','random','time','floor','log'): return [],True
            tg=[nm] if isinstance(e.func,ast.Name) and nm in s.funcs else s.meth.get(nm,[]) if isinstance(e.func,ast.Attribute) else []
            if nm in s.cls and nm+'.__init__' in s.funcs: tg=[nm+'.__init__']
            out=[]
            for q in tg:
                ps=[a.arg for a in s.funcs[q].args.args]
                if '.' in q: ps=ps[1:]
                for p,(a,f) in zip(ps,args): s.add(('v',q,p),a,f)
                s.op+=1; out.append((('r',q),'c','call',e.lineno))
            if nm in('append','add') and isinstance(e.func,ast.Attribute) and not tg and args:
                n=s.node(e.func.value)
                if n: s.add(elem(n),*args[0])
            return out,False
        if isinstance(e,(ast.Tuple,ast.List)): 
            r=[s.ev(x) for x in e.elts]; return sum((a for a,_ in r),[]),any(f for _,f in r)
        if isinstance(e,(ast.ListComp,ast.GeneratorExp,ast.SetComp)):
            for g in e.generators: s.iter(g.target,g.iter)
            return s.ev(e.elt)
        if isinstance(e,ast.Compare): s.cmp(e)
        for c in ast.iter_child_nodes(e):
            if isinstance(c,ast.expr): s.ev(c)
        return [],False
    def cmp(s,t):
        for x in ast.walk(t):
            if isinstance(x,ast.Compare) and isinstance(x.ops[0],(ast.Lt,ast.LtE)) and s.node(x.left): s.guard.add(s.node(x.left))
            if isinstance(x,ast.Compare) and isinstance(x.ops[0],(ast.Gt,ast.GtE)) and s.node(x.comparators[0]): s.guard.add(s.node(x.comparators[0]))
    def add(s,t,srcs,f):
        if t is None: return
        if f: s.flt.add(t)
        for n,k,o,l in srcs: s.edges.append((n,t,k,o,l))
    def flow(s,t,e): s.add(t,*s.ev(e))
    def iter(s,t,it):
        a,f=s.ev(it)
        isr=isinstance(it,ast.Call) and getattr(it.func,'id','') in('range','xrange')
        for x in ([t] if not isinstance(t,ast.Tuple) else t.elts):
            n=s.node(x)
            s.add(n,a if isr else [(elem(q),'c',0,l) for q,_,_,l in a],f)
    def assign(s,t,e):
        if isinstance(t,ast.Tuple):
            if isinstance(e,ast.Tuple) and len(e.elts)==len(t.elts):
                for a,b in zip(t.elts,e.elts): s.assign(a,b)
            else:
                r=s.ev(e)
                for a in t.elts: s.add(s.node(a),*r)
        else:
            n=s.node(t)
            if isinstance(e,(ast.List,ast.ListComp)) and n: n=elem(n)
            s.flow(n,e)
    def block(s,b):
        for x in b:
            if isinstance(x,ast.Assign):
                for t in x.targets: s.assign(t,x.value)
            elif isinstance(x,ast.AnnAssign) and x.value: s.assign(x.target,x.value)
            elif isinstance(x,ast.AugAssign):
                l=ast.parse(ast.unparse(x.target),mode='eval').body
                be=ast.BinOp(l,x.op,x.value); ast.copy_location(be,x)
                for q in ast.walk(l): q.lineno=x.lineno
                s.flow(s.node(x.target),be)
            elif isinstance(x,ast.Return): s.flow(('r',s.fn),x.value)
            elif isinstance(x,ast.For): s.iter(x.target,x.iter); s.block(x.body); s.block(x.orelse)
            elif isinstance(x,(ast.While,ast.If)): s.ev(x.test); s.block(x.body); s.block(x.orelse)
            elif isinstance(x,(ast.Try,)): s.block(x.body); [s.block(h.body) for h in x.handlers]; s.block(x.finalbody)
            elif isinstance(x,ast.With): s.block(x.body)
            elif isinstance(x,ast.Expr): s.ev(x.value)
            elif isinstance(x,ast.FunctionDef) and x.name not in s.funcs:
                s.funcs[x.name]=x; keep=(s.fn,s.locals); s.outer.append(keep)
                free={g for y in ast.walk(x) if isinstance(y,(ast.Global,ast.Nonlocal)) for g in y.names}
                s.locals={a.arg for a in x.args.args}|{y.id for y in ast.walk(x) if isinstance(y,ast.Name) and isinstance(y.ctx,ast.Store)}-free
                s.fn=x.name; s.block(x.body); s.fn,s.locals=keep; s.outer.pop()
    def report(s):
        # floats spread forward
        ch=True
        while ch:
            ch=False
            for a,b,*_ in s.edges:
                if a in s.flt and b not in s.flt: s.flt.add(b); ch=True
        adj=collections.defaultdict(set)
        for a,b,*_ in s.edges:
            if a not in s.flt and b not in s.flt: adj[a].add(b)
        sys.setrecursionlimit(20000); idx={};low={};st=[];on=set();comp={};cnt=[0]
        def go(v):
            idx[v]=low[v]=cnt[0]; cnt[0]+=1; st.append(v); on.add(v)
            for w in list(adj[v]):
                if w not in idx: go(w); low[v]=min(low[v],low[w])
                elif w in on: low[v]=min(low[v],idx[w])
            if low[v]==idx[v]:
                while True:
                    w=st.pop(); on.discard(w); comp[w]=v
                    if w==v: break
        for v in list(adj): 
            if v not in idx: go(v)
        geo=collections.defaultdict(set); pair=collections.defaultdict(lambda:collections.defaultdict(set))
        for a,b,k,o,l in s.edges:
            if a in comp and comp.get(a)==comp.get(b):
                if k=='g': geo[comp[a]].add(l)
                elif k=='a': pair[comp[a]][(o[0],l)].add((o[1],a))
        back=collections.defaultdict(set)
        for a,b,*_ in s.edges: back[b].add(a)
        w=list(s.size)
        while w:
            for a in back[w.pop()]:
                if a not in s.size: s.size.add(a); w.append(a)
        out=[]
        for c,ls in geo.items():
            m=[v for v in comp if comp[v]==c]; out.append((('size ' if any(v in s.size for v in m) else 'field ' if all(v[0]=='f' for v in m) else 'WIDE ')+('GUARDED' if any(v in s.guard for v in m) else 'GEO'),sorted(ls),m))
        for c,ops in pair.items():
            for (o,l),v in ops.items():
                if len({x for x,_ in v})==2 and c not in geo:
                    m=[z for z in comp if comp[z]==c]
                    out.append(('linear calls' if all(z[0]=='r' for z in m) else 'size PAIR' if any(z in s.size for z in m) else 'field PAIR' if any(z[0]=='f' for z in m) else 'WIDE PAIR',[l],m))
        return out

def decide(path):
    g=G(ast.parse(open(path).read())); r=g.report()
    hit=[x for x in r if x[0] in('WIDE GEO','WIDE PAIR','field GEO')]
    return hit,[x for x in r if x not in hit],g.shl
if __name__=='__main__':
    for p in sys.argv[1:]:
        h,o,sh=decide(p)
        print('%-26s %-5s'%(os.path.basename(p)[:-3],'WIDE' if h else '-'),[(k,l,'.'.join(m[0])) for k,l,m in h][:5],'| passed over',[(k,l) for k,l,m in o][:4],'| shifts',[l for l,_ in sh][:6])
