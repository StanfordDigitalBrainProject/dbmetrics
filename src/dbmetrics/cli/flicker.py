"""Write experimental full-clip flash reports; never modify media or the website."""

import argparse
import json
from pathlib import Path

from dbmetrics.experimental.flicker import measure


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('clips', nargs='+', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--ffmpeg', default='ffmpeg')
    parser.add_argument('--ffprobe', default='ffprobe')
    args = parser.parse_args(argv)
    failures = 0
    with args.output.open('x') as output:
        for path in args.clips:
            report = measure(path, ffmpeg=args.ffmpeg, ffprobe=args.ffprobe)
            output.write(json.dumps(report, allow_nan=False) + '\n')
            output.flush()
            failures += report['status'] != 'ok'
    return int(bool(failures))


if __name__ == '__main__':
    raise SystemExit(main())
