# Darkmatter prototype entry point (the fused kernel).
import argparse
import sys


def greet(name):
    return f"hello, {name}"


def main(argv=None):
    parser = argparse.ArgumentParser(prog="Darkmatter")
    parser.add_argument("--version", action="store_true")
    parser.add_argument("name", nargs="?")
    args = parser.parse_args(argv)
    if args.version:
        print("Darkmatter 0.1.0-proto")
    elif args.name:
        print(greet(args.name))
    else:
        print("Darkmatter: prototype ready")
    return 0


if __name__ == "__main__":
    sys.exit(main())
