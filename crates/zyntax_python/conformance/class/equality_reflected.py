class E:
    def __init__(self,v): self.v=v
    def __eq__(self,o): return o is None or (isinstance(o,E) and o.v==self.v) or o==self.v
print(None==E(1), E(1)==None, None!=E(1), 1==E(1), E(1)==1, 2==E(1), 'a'==E('a'), [1]==E([1]), E(1)!=E(1))
def d(a,b): return a==b
print(d(None,E(1)), d(1,E(1)), d(E(1),1), d((1,),E((1,))), d(1.5,E(1.5)), d(True,E(True)))
print(E(1) in [1,2], 1 in [E(1)], [E(1)]==[1], (E(1),2)==(1,2))
