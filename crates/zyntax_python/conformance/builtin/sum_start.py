# sum() adds in turn to what it starts from.
def s(x,*a):
    try: return sum(x,*a)
    except TypeError as e: return str(e)
print(sum([[1],[2]],[]), sum([(1,),(2,'a')],()), sum([1,2.5],3), sum([0.5,1],1), sum([True,2]), sum([],5), sum((1,2),10))
try: print(sum(['a'],''))
except TypeError as e: print(e)
try: print(sum(['a']))
except TypeError as e: print(e)
try: print(sum([1,'a',object]))
except TypeError as e: print(e)
print(sum(x for x in range(4)), sum((x*0.5 for x in range(4)), 1))
class V:
    def __init__(self, x): self.x = x
    def __add__(self, o): return V(self.x + o.x)
print(sum([V(1), V(2)], V(0)).x)
class W:
    def __init__(self, x): self.x = x
    def __add__(self, o): return W(self.x + o.x)
    def __radd__(self, o): return self if o == 0 else o.__add__(self)
print(sum([W(1), W(2)]).x)
