"""Offline wall research on a verified, upright constant-rate MP4."""

import argparse
from pathlib import Path

from adfusion.motion import process
from playground.media import ALTO, MODEL

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    process(args.video, ALTO, args.out, "robust", MODEL, playground=True)
