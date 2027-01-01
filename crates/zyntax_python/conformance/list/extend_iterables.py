xs = [1, None]
xs.extend((1.5, 2))
xs.extend({3: 1}); xs.extend("ab"); xs.extend(x for x in [7]); xs.extend({9}); xs.extend(range(2))
print(xs)
ys = [1]
ys.extend((2, 3)); ys.extend({4}); ys.extend({5: "a"}); ys.extend(iter([6]))
print(ys)
