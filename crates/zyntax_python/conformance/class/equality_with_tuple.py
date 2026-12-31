class E:
    def __init__(self,v): self.v=v
    def __eq__(self,o):
        print('called', o, self.v)
        return o==self.v
def d(a,b): return a==b
print(d((1,),E((1,))))
print(d((1,2),E((1,2))))
print(d(E((1,2)),(1,2)))
print(d([1],E([1])))
print(d(1,E(1)))
