def t(f):
    try: print(f())
    except TypeError as e: print(e)
t(lambda: {[1]:2}); t(lambda: {[1],2}); t(lambda: {{1:2}}); t(lambda: {(1,[2]):3})
t(lambda: hash([1])); t(lambda: hash({1:2})); t(lambda: hash({1})); t(lambda: [1] in {1,2}); t(lambda: {1:1}.get([1])); t(lambda: [1] in {1:2})
def add(s,x): s.add(x); return s
def put(d,k): d[k]=1; return d
t(lambda: put({},[1])); t(lambda: put({},{1})); t(lambda: put({},(1,[2])))
t(lambda: {1:2}.pop([1],None)); t(lambda: {1,2}.discard([1])); t(lambda: {}.setdefault([1],2)); t(lambda: {}[[1]]); t(lambda: hash((1,{2})))
print({1} in {frozenset([1])}); print(hash(frozenset([1,2]))==hash(frozenset([2,1])))
