class V:
    def __init__(self,x): self.x=x
    def __iadd__(self,o): self.x+=o; return self
    def __add__(self,o): return V(self.x+o)
    def __isub__(self,o): self.x-=o; return self
    def __imul__(self,o): self.x*=o; return self
v=V(1); w=v; v+=3; print(v is w, v.x, w.x)
v-=1; v*=5; print(v is w, w.x)
class U:
    def __init__(self,x): self.x=x
    def __add__(self,o): return U(self.x+o)
u=U(1); t=u; u+=3; print(u is t,u.x,t.x)
class N:
    def __iadd__(self,o): return NotImplemented
    def __add__(self,o): return ('add',o)
n=N(); n+=1; print(n)
class M:
    def __ifloordiv__(self,o): return 'ifd'
    def __itruediv__(self,o): return 'itd'
    def __imod__(self,o): return 'imod'
    def __ipow__(self,o): return 'ipow'
    def __iand__(self,o): return 'iand'
    def __ixor__(self,o): return 'ixor'
    def __ilshift__(self,o): return 'ils'
    def __irshift__(self,o): return 'irs'
    def __imatmul__(self,o): return 'imm'
m=M(); m//=1; print(m)
m=M(); m/=1; print(m)
m=M(); m%=1; print(m)
m=M(); m**=1; print(m)
m=M(); m&=1; print(m)
m=M(); m^=1; print(m)
m=M(); m<<=1; print(m)
m=M(); m>>=1; print(m)
m=M(); m@=1; print(m)
