import datetime
from datetime import date, timedelta
from datetime import datetime as dt
print(datetime.date(2024, 2, 28) + datetime.timedelta(days=2))
d = date(2024, 12, 31)
print(d, repr(d), d.weekday(), d.isoweekday(), d.isocalendar()[1], d.toordinal(), d.strftime("%A %d %B %Y, %j %U %W"))
print(d - date(2024, 1, 1), (d - date(2024, 1, 1)).days, d - timedelta(weeks=1), d.replace(year=2023), date.fromisoformat("2020-02-29"))
print(d > date(2024, 1, 1), d == date(2024, 12, 31), sorted([d, date(2000, 1, 1)]), {d: 1}[date(2024, 12, 31)])
t = dt(2024, 3, 9, 14, 5, 6, 1200)
print(t, repr(t), t.isoformat(), t.date(), t.time(), t.strftime("%Y-%m-%d %H:%M:%S.%f %I %p %y %b %a"), t.hour)
print(t + timedelta(hours=10, minutes=55), t - timedelta(days=70), t - dt(2024, 3, 8), dt(2024, 1, 1))
print(dt.strptime("2021-07-04 08:09", "%Y-%m-%d %H:%M"), dt.strptime("4 Jul 2021 11 PM", "%d %b %Y %I %p"), dt.fromisoformat("2021-07-04T08:09:10"))
e = timedelta(days=1, hours=2, seconds=3.5)
print(e, repr(e), e.total_seconds(), e.days, e.seconds, e * 2, e / 2, e // timedelta(hours=1), -e, abs(-e), e > timedelta(1), timedelta(0), timedelta(minutes=90))
print(isinstance(t, date), isinstance(d, dt), f"{d:%d/%m/%Y}", f"{t}", str(datetime.time(7, 30)))
for bad in (lambda: date(2023, 2, 29), lambda: dt(2020, 13, 1), lambda: dt.strptime("x", "%Y")):
    try: bad()
    except ValueError as x: print(x)
n = dt.now(); print(n.year >= 2024, (dt.now() - n).total_seconds() >= 0, date.today() == n.date(), dt.fromtimestamp(n.timestamp()) == n)
cur = date(2024, 2, 27)
while cur <= date(2024, 3, 1):
    print(cur, end=" ")
    cur += timedelta(days=1)
print()
