"""Runs a program in CPython with every int operation watched. Says whether
any result leaves 64 bits, apart from a product under % that the exact
remainder already covers."""
import ast,sys,io,contextlib,os,signal
LO,HI=-2**63,2**63-1
def run(path,argv=None):
    t=ast.parse(open(path).read()); lines=set(); big=[0]
    def w(v,l,w_=None):
        if type(v) is int and not LO<=v<=HI: lines.add(l)
        return v
    class T(ast.NodeTransformer):
        def visit_BinOp(s,n):
            l=n.lineno
            if isinstance(n.op,ast.Mod):   # (a*b)%m, (a*b+c)%m are exact already
                x=n.left
                if isinstance(x,ast.BinOp) and isinstance(x.op,ast.Mult): 
                    x.left=s.visit(x.left);x.right=s.visit(x.right); n.right=s.visit(n.right); return wrap(n,l)
                if isinstance(x,ast.BinOp) and isinstance(x.op,(ast.Add,ast.Sub)) and isinstance(x.left,ast.BinOp) and isinstance(x.left.op,ast.Mult):
                    x.left.left=s.visit(x.left.left);x.left.right=s.visit(x.left.right);x.right=s.visit(x.right); n.right=s.visit(n.right); return wrap(n,l)
            s.generic_visit(n); return wrap(n,l)
        def visit_UnaryOp(s,n): s.generic_visit(n); return wrap(n,n.lineno) if isinstance(n.op,ast.USub) else n
        def visit_Call(s,n): s.generic_visit(n); return wrap(n,n.lineno)
        def visit_AugAssign(s,n):
            s.generic_visit(n)
            import copy
            l=copy.deepcopy(n.target)
            for q in ast.walk(l):
                if hasattr(q,'ctx') and q is l: q.ctx=ast.Load()
            return [n,ast.copy_location(ast.Expr(wrap(l,n.lineno)),n)]
    def wrap(n,l): return ast.copy_location(ast.Call(ast.Name('__w__',ast.Load()),[n,ast.Constant(l)],[]),n)
    t=ast.fix_missing_locations(T().visit(t))
    g={'__name__':'__main__','__w__':w,'__file__':path}
    sys.argv=[path]+(argv or [])
    getattr(sys,'set_int_max_str_digits',lambda n:0)(0)
    with contextlib.redirect_stdout(io.StringIO()): exec(compile(t,path,'exec'),g)
    return sorted(lines)
if __name__=='__main__':
    for p in sys.argv[1:]: print(os.path.basename(p),run(p))
