import statistics
from statistics import mean, median, stdev
print(mean([1, 2, 3]), mean([1, 2]), mean([0.1, 0.2, 0.3]), statistics.fmean([1, 2, 4]))
print(median([3, 1, 2]), median([1, 2, 3, 4]), statistics.median_low([1, 2, 3, 4]), statistics.median_high([1, 2, 3, 4]))
print(statistics.mode([1, 2, 2, 3]), statistics.mode("aab"), statistics.multimode([1, 1, 2, 2, 3]))
xs = [2.5, 3.25, 5.5, 11.25, 11.3]
print(stdev(xs), statistics.pstdev(xs), statistics.variance(xs), statistics.pvariance(xs))
print(statistics.variance([1, 2, 3, 4]), statistics.pvariance([1, 2, 3, 4, 5]), stdev([1, 2, 3, 4]), stdev([5, 5]))
print(mean([1e16, 1.0, -1e16]), mean([1e-3] * 7), statistics.pstdev([1e6 + 0.1, 1e6 + 0.2, 1e6 + 0.3]))
print(statistics.quantiles([1, 2, 3, 4, 5, 6, 7]), statistics.quantiles([1, 2, 3, 4], n=3, method="inclusive"))
print(statistics.geometric_mean([54, 24, 36]))
for f in (mean, median, stdev):
    try: f([])
    except statistics.StatisticsError as e: print(type(e).__name__, e)
print(mean(x * 2 for x in range(5)))
