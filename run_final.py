#!/usr/bin/env python3
"""Run the final analysis from any working directory. See README.txt."""
from pathlib import Path
import argparse, os, sys
ROOT=Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.mplcache'))
os.environ.setdefault('LOKY_MAX_CPU_COUNT','2')
sys.path.insert(0,str(ROOT/'code'))
from pipeline import prepare,evaluate,verify

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=['all','prepare','evaluate','verify'],default='all')
    parser.add_argument('--output',default='final_results',help='Output directory, relative to the project root unless absolute.')
    args=parser.parse_args()
    out=Path(args.output)
    if not out.is_absolute():out=ROOT/out
    if args.stage in ['all','prepare']:prepare(ROOT,out)
    if args.stage in ['all','evaluate']:evaluate(ROOT,out)
    if args.stage=='verify':verify(ROOT,out)

if __name__=='__main__':main()
