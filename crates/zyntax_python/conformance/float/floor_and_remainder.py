inf=float('inf'); nan=float('nan')
vals=[0.0,-0.0,1.0,-1.0,7.0,-7.0,0.3,-0.3,1e300,-1e300,5.5,inf,-inf,nan,2.0**60,3.0]
divs=[0.1,-0.1,1.0,-1.0,7.0,-7.0,inf,-inf,nan,0.3,1e-300,3.0]
def t(a: float,b: float): return a//b, a%b
def d(a,b): return a//b, a%b, divmod(a,b)
for a in vals:
    for b in divs:
        print(a,b,t(a,b),d(a,b))
print(1.0//0.1, -1.0//0.1, 7//2.0, d(7,2.0), d(-7,2), d(True,2.5))
x=[a//b for a in vals for b in divs]; print(x)
x=5.5; x//=2; print(x); x%=0.5; print(x)
