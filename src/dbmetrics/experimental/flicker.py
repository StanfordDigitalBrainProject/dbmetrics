"""Experimental SDR flash screening, based on WCAG 2.0 (11 December 2008).

This whole-image approximation is neither clinical nor compliance certification.
See FLICKER.md for the frozen formulas, pairing policy and sampling limitations.
"""

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import shutil

import numpy as np

from .scene_continuity import file_sha256, file_signature, media_identity, run_bounded


METHOD = 'wcag2008-whole-image-screen-v1'
REFERENCE = 'https://www.w3.org/TR/2008/REC-WCAG20-20081211/#general-thresholddef'
FIELDS = ('flash_events', 'max_flashes_in_one_second', 'fraction_above_threshold',
          'max_area_fraction')


@dataclass(frozen=True)
class Config:
    width: int = 320
    height: int = 180
    area_fraction: float = .25
    max_frames: int = 1800
    timeout: float = 120

    def __post_init__(self):
        for name, upper in (('width', 1920), ('height', 1080), ('max_frames', 36000)):
            value = getattr(self, name)
            if type(value) is not int or not 1 <= value <= upper:
                raise ValueError(f'Invalid {name}')
        for name, upper in (('area_fraction', 1), ('timeout', 3600)):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or not 0 < value <= upper:
                raise ValueError(f'Invalid {name}')
        if self.width * self.height * 3 * (self.max_frames + 1) > 512 * 1024 * 1024:
            raise ValueError('Decoded RGB memory budget exceeds 512 MiB')


def _linear(frame):
    rgb = frame.astype(np.float64) / 255
    return np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)


class _Pairs:
    """Per-pixel extrema with hysteresis; each transition is used at most once.

    ``ok`` marks frames whose value satisfies the endpoint condition. A transition
    becomes valid once its start or running extremum is ok, and stays valid.
    """

    def __init__(self, values, ok, red=False):
        self.pivot = values.copy()
        self.pivot_ok = ok.copy()
        self.start_ok = np.zeros(values.shape, dtype=bool)
        self.valid = np.zeros(values.shape, dtype=bool)
        self.direction = np.zeros(values.shape, dtype=np.int8)
        self.pending = np.zeros(values.shape, dtype=bool)
        self.red = red

    def update(self, values, ok):
        delta = values - self.pivot
        sign = np.sign(delta).astype(np.int8)
        excursion = np.abs(delta)
        magnitude = excursion > 20 / 320 if self.red else excursion >= .1
        reversal = (sign != 0) & (sign != self.direction) & magnitude
        continuing = (sign == self.direction) & (sign != 0)
        move = reversal | continuing
        self.pending &= ~(reversal & ~self.valid)
        self.start_ok = np.where(reversal, self.pivot_ok, self.start_ok)
        self.valid &= ~reversal
        self.pivot = np.where(move, values, self.pivot)
        self.pivot_ok = np.where(move, ok, self.pivot_ok)
        self.direction = np.where(reversal, sign, self.direction)
        newly = move & ~self.valid & (self.start_ok | self.pivot_ok)
        completed = newly & self.pending
        self.pending ^= newly
        self.valid |= newly
        return completed


def _window_summary(events, duration, max_area):
    times = [event['timestamp_seconds'] for event in events]
    left = maximum = 0
    intervals = []
    for right, end in enumerate(times):
        # Half-open (end-1, end]; the tolerance, far below ffprobe's microsecond
        # timestamps, keeps float rounding from admitting exactly one-second gaps.
        while end - times[left] >= 1 - 1e-9:
            left += 1
        maximum = max(maximum, right - left + 1)
        if right - left + 1 > 3:
            intervals.append((end, min(duration, times[right - 3] + 1)))
    # Union of continuous-time trailing-window exceedances, clipped to the clip.
    total = 0.0
    boundary = 0.0
    for start, end in intervals:
        total += max(0.0, end - max(start, boundary))
        boundary = max(boundary, end)
    return dict(zip(FIELDS, (len(events), maximum, total / duration, max_area)))


def analyze_frames(frames, timestamps, duration, config=None):
    """Analyze consecutive RGB8 frames; times and duration are clip-relative seconds."""
    config = config or Config()
    frames = np.asarray(frames)
    times = np.asarray(timestamps, dtype=float)
    if (frames.dtype != np.uint8 or frames.ndim != 4 or frames.shape[-1] != 3
            or min(frames.shape) < 1 or times.shape != (len(frames),)
            or not np.isfinite(times).all() or times[0] != 0
            or np.any(np.diff(times) <= 0) or not math.isfinite(duration)
            or duration <= times[-1]):
        raise ValueError('Expected RGB8 frames, increasing times from zero and an end after the final frame')
    if len(frames) < 2:
        return _unknown('Fewer than two consecutive decoded frames')
    events = {'general': [], 'red': [], 'summary': []}
    maxima = dict.fromkeys(events, 0.0)
    states = {}
    trace = []
    for index, frame in enumerate(frames):
        rgb = _linear(frame)
        luminance = rgb @ np.array([.2126, .7152, .0722])
        red = np.maximum(0, rgb[..., 0] - rgb[..., 1] - rgb[..., 2])
        saturated = rgb[..., 0] >= .8 * rgb.sum(axis=-1)
        saturated &= rgb.sum(axis=-1) > 0
        if not index:
            states = {'general': _Pairs(luminance, luminance < .8),
                      'red': _Pairs(red, saturated, red=True)}
            continue
        masks = {'general': states['general'].update(luminance, luminance < .8),
                 'red': states['red'].update(red, saturated)}
        masks['summary'] = masks['general'] | masks['red']
        row = {'frame_index': index, 'timestamp_seconds': float(times[index])}
        for kind, mask in masks.items():
            area = float(mask.mean())
            maxima[kind] = max(maxima[kind], area)
            row[kind + '_area_fraction'] = area
            if area > config.area_fraction:
                events[kind].append({'frame_index': index, 'timestamp_seconds': float(times[index]),
                                     'area_fraction': area})
        trace.append(row)
    return {'status': 'ok', 'reason': None, 'area_fraction_used': config.area_fraction,
            **{kind: _window_summary(values, duration, maxima[kind]) for kind, values in events.items()},
            'events': events, 'trace': trace}


def _unknown(reason):
    return {'status': 'unknown', 'reason': reason, 'area_fraction_used': None,
            **{kind: dict.fromkeys(FIELDS) for kind in ('general', 'red', 'summary')},
            'events': None, 'trace': None}


def measure(path, config=None, ffmpeg='ffmpeg', ffprobe='ffprobe'):
    """Return a full-clip screening report; failed or incomplete inputs stay unknown."""
    config = config or Config()
    report = {'schema_version': 1, 'method': METHOD, 'reference': REFERENCE,
              'path': str(Path(path).resolve()), 'media': None, 'provenance': None, 'coverage': None}
    try:
        media = media_identity(path)
        report['media'] = media
        before = file_signature(media['path'])
        binaries = {name: shutil.which(str(value)) for name, value in
                    (('ffmpeg', ffmpeg), ('ffprobe', ffprobe))}
        if not all(binaries.values()):
            raise ValueError('FFmpeg and ffprobe executables are required')
        policy = {'config': asdict(config), 'numpy_version': np.__version__,
                  'implementation_sha256': file_sha256(__file__),
                  'decoder_helper_sha256': file_sha256(Path(__file__).with_name('scene_continuity.py')),
                  'color_assumption': 'SDR decoded RGB8 treated as sRGB; no HDR tone mapping'}
        for name, binary in binaries.items():
            raw, _ = run_bounded([binary, '-version'], config.timeout, 65536)
            policy[name + '_path'] = str(Path(binary).resolve())
            policy[name + '_version'] = raw.decode(errors='replace').splitlines()[0]
        report['provenance'] = policy
        raw, _ = run_bounded([binaries['ffprobe'], '-v', 'error', '-select_streams', 'v:0',
                              '-show_frames', '-show_streams', '-show_entries',
                              'stream=duration,start_time,color_transfer,color_primaries:frame=best_effort_timestamp_time,duration_time,pkt_duration_time',
                              '-of', 'json', media['path']], config.timeout, 16 * 1024 * 1024)
        probe = json.loads(raw)
        stream = probe['streams'][0]
        if (stream.get('color_transfer') in ('smpte2084', 'arib-std-b67') or
                stream.get('color_primaries') not in (None, 'unknown', 'bt709')):
            raise ValueError('Unsupported HDR or non-BT.709 primaries')
        records = probe['frames']
        count = len(records)
        if not 1 <= count <= config.max_frames:
            raise ValueError('No frames or full clip exceeds max_frames; no prefix score returned')
        timestamps = np.array([float(row['best_effort_timestamp_time']) for row in records])
        origin = float(timestamps[0])
        timestamps -= origin
        last_duration = records[-1].get('duration_time', records[-1].get('pkt_duration_time'))
        if last_duration is not None:
            duration = float(timestamps[-1]) + float(last_duration)
        else:
            duration = float(stream['duration']) + float(stream.get('start_time', origin)) - origin
        frame_bytes = config.width * config.height * 3
        raw, _ = run_bounded([binaries['ffmpeg'], '-v', 'error', '-nostdin', '-xerror',
                              '-err_detect', 'explode', '-threads', '1', '-filter_threads', '1',
                              '-protocol_whitelist', 'file,pipe', '-noautorotate', '-i', media['path'],
                              '-map', '0:v:0', '-an', '-sn', '-dn', '-vf',
                              f'scale={config.width}:{config.height}:flags=area',
                              '-fps_mode', 'passthrough', '-frames:v', str(config.max_frames + 1),
                              '-threads', '1', '-pix_fmt', 'rgb24', '-f', 'rawvideo', 'pipe:1'],
                             config.timeout, frame_bytes * (config.max_frames + 1))
        if len(raw) != count * frame_bytes:
            raise ValueError('Decoded frame count does not match probed presentation timeline')
        if file_signature(media['path']) != before or media_identity(media['path']) != media:
            raise ValueError('Media changed while decoding')
        frames = np.frombuffer(raw, dtype=np.uint8).reshape(count, config.height, config.width, 3)
        result = analyze_frames(frames, timestamps, duration, config)
        report['coverage'] = {'kind': 'full', 'frame_count': count, 'consecutive': True,
                              'stride': 1, 'duration_seconds': duration,
                              'timestamp_origin_seconds': origin,
                              'timestamp_basis': 'source presentation times relative to first frame',
                              'last_frame_duration_source': 'frame' if last_duration is not None else 'stream',
                              'analysis_size': [config.width, config.height]}
        return {**report, **result}
    except (OSError, ValueError, KeyError, IndexError, TypeError, TimeoutError) as error:
        return {**report, **_unknown(f'{type(error).__name__}: {error}')}
