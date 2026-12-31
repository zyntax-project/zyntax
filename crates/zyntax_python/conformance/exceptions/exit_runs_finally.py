# leaving with sys.exit is an exception: handlers and finally clauses run
import sys

def main():
    try:
        print("in")
        sys.exit(4)
    except ValueError:
        print("no")
    finally:
        print("cleanup")
    print("not reached")

main()
