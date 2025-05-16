# Darkmatter prototype entry point (the fused kernel).
import argparse
import sys


def greet(name):
    return f"hello, {name}"


def main(argv=None):
    parser = argparse.ArgumentParser(prog="Darkmatter")
    parser.add_argument("--version", action="store_true")
    parser.add_argument("name", nargs="?")