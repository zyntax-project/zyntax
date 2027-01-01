import math
import time


def old():
    return time.never()


try:
    print(old())
except AttributeError as e:
    print(e)
try:
    print(math.nothing(1))
except AttributeError as e:
    print(e)
try:
    print(math.nothing)
except AttributeError as e:
    print(e)
