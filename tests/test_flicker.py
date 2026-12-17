import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from dbmetrics.experimental.flicker import Config, analyze_frames, measure


class FlashTests(unittest.TestCase):
    def analyze(self, levels, times=None, duration=None):
        frames = np.broadcast_to(np.asarray(levels, dtype=np.uint8)[:, None, None, None],
                                 (len(levels), 8, 8, 3)).copy()
        times = np.arange(len(levels)) / 10 if times is None else times
        duration = float(times[-1] + .1) if duration is None else duration
        return analyze_frames(frames, times, duration, Config())

    def test_four_cycles_trigger_and_transitions_are_not_double_counted(self):
        result = self.analyze([0, 255] * 4 + [0])
        self.assertEqual(result['summary']['flash_events'], 4)
        self.assertEqual(result['general']['max_flashes_in_one_second'], 4)
        self.assertAlmostEqual(result['summary']['fraction_above_threshold'], 1 / 9)
        self.assertEqual(result['red']['flash_events'], 0)

    def test_nontriggers(self):
        for levels in ([0] * 20, [0] * 5 + [255] * 5,
                       [0, 255] * 3 + [0], [240, 255] * 8, [0, 30] * 8):
            with self.subTest(levels=levels):
                self.assertEqual(self.analyze(levels)['summary']['fraction_above_threshold'], 0)

    def test_gradual_ramps_accumulate(self):
        result = self.analyze(([0, 64, 128, 192, 255, 192, 128, 64] * 4) + [0])
        self.assertEqual(result['general']['flash_events'], 4)

    def test_flash_decaying_over_one_frame_counts_at_full_transition(self):
        # WCAG general flash: 1.0 -> .871 -> 0 is one falling transition whose darker
        # endpoint (0) is below .80, so each cycle completes a pair on the black frame.
        levels = [0, 255, 240, 0] * 4
        result = self.analyze(levels, np.arange(16) / 60, 16 / 60)
        self.assertEqual(result['general']['flash_events'], 4)
        self.assertEqual([event['frame_index'] for event in result['events']['general']],
                         [3, 7, 11, 15])
        self.assertEqual(result['general']['max_flashes_in_one_second'], 4)

    def test_red_rise_through_unsaturated_color_counts(self):
        # (120, 80, 0) has S > 20/320 but R/(R+G+B) < .80; the rise only becomes a
        # valid red transition when it reaches saturated red (255, 0, 0).
        frames = np.zeros((16, 8, 8, 3), dtype=np.uint8)
        frames[1::4] = (120, 80, 0)
        frames[2::4] = (255, 0, 0)
        result = analyze_frames(frames, np.arange(16) / 60, 16 / 60, Config())
        self.assertEqual(result['red']['flash_events'], 4)
        self.assertEqual([event['frame_index'] for event in result['events']['red']],
                         [3, 7, 11, 15])

    def test_red_can_trigger_without_general_flash(self):
        frames = np.zeros((9, 8, 8, 3), dtype=np.uint8)
        frames[1::2, :, :, 0] = 100
        result = analyze_frames(frames, np.arange(9) / 10, .9, Config())
        self.assertEqual(result['red']['flash_events'], 4)
        self.assertEqual(result['general']['flash_events'], 0)
        self.assertEqual(result['summary']['flash_events'], 4)
        frames[1::2, :, :, 0] = 255
        overlap = analyze_frames(frames, np.arange(9) / 10, .9, Config())
        self.assertEqual(overlap['general']['flash_events'], 4)
        self.assertEqual(overlap['red']['flash_events'], 4)
        self.assertEqual(overlap['summary']['flash_events'], 4)

    def test_same_pixel_area_and_strict_threshold(self):
        frames = np.zeros((9, 8, 8, 3), dtype=np.uint8)
        frames[1::2, :2] = 255
        result = analyze_frames(frames, np.arange(9) / 10, .9, Config())
        self.assertEqual(result['summary']['flash_events'], 0)
        self.assertEqual(result['summary']['max_area_fraction'], .25)
        frames[1::2, 2, 0] = 255
        self.assertEqual(analyze_frames(frames, np.arange(9) / 10, .9, Config())
                         ['summary']['flash_events'], 4)

    def test_variable_timing_half_open_window_and_short_clip(self):
        slow = self.analyze([0, 255] * 4 + [0], np.arange(9) * .3, 2.7)
        self.assertLess(slow['summary']['max_flashes_in_one_second'], 4)
        self.assertEqual(slow['summary']['fraction_above_threshold'], 0)
        short = self.analyze([0, 255, 0], [0, .01, .02], .03)
        self.assertEqual(short['summary']['flash_events'], 1)
        self.assertEqual(short['summary']['fraction_above_threshold'], 0)
        self.assertEqual(self.analyze([0])['status'], 'unknown')
        # Completion times are .1, .4, .7, 1.1: distance exactly 1 is excluded.
        exact = self.analyze([0, 255] * 4 + [0], [0, .05, .1, .2, .4, .5, .7, 1, 1.1], 1.2)
        self.assertEqual(exact['summary']['max_flashes_in_one_second'], 3)

    def test_regular_rates_at_60fps_microsecond_timestamps(self):
        # ffprobe reports microsecond times (e.g. 0.666667, 1.666667). A regular 3 Hz
        # flash has exactly three flashes in any half-open one-second window, which
        # WCAG 2.0 allows; 5 Hz has exactly five. Float rounding must not add one.
        for half_period, rate in ((10, 3), (6, 5)):
            with self.subTest(rate=rate):
                levels = [255 * ((index // half_period) % 2) for index in range(360)]
                times = np.round(np.arange(360) / 60, 6)
                result = self.analyze(levels, times, 6.0)
                self.assertEqual(result['general']['max_flashes_in_one_second'], rate)
                if rate == 3:
                    self.assertEqual(result['general']['fraction_above_threshold'], 0)

    def test_bad_timeline_and_parameters(self):
        for times in ([0, 0, 1], [0, float('nan'), 1], [0, 2, 1]):
            with self.assertRaises(ValueError):
                self.analyze([0, 255, 0], times, 3)
        for options in ({'area_fraction': 0}, {'width': True}, {'timeout': float('inf')}):
            with self.assertRaises(ValueError):
                Config(**options)

    def test_exceedance_fraction_includes_expiry_and_static_tail(self):
        levels = [0, 255] * 4 + [0] * 12
        result = self.analyze(levels, np.arange(20) / 10, 2)
        self.assertAlmostEqual(result['summary']['fraction_above_threshold'], .2)


FFMPEG = os.environ.get('DBP_TEST_FFMPEG', shutil.which('ffmpeg'))
FFPROBE = os.environ.get('DBP_TEST_FFPROBE') or (
    FFMPEG and shutil.which(str(Path(FFMPEG).with_name('ffprobe'))))


@unittest.skipUnless(FFMPEG and FFPROBE, 'Paired FFmpeg and ffprobe required')
class VideoTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def encode(self, name, levels, vf=None):
        path = self.root / name
        frames = np.broadcast_to(np.asarray(levels, dtype=np.uint8)[:, None, None, None],
                                 (len(levels), 32, 32, 3)).copy()
        command = [FFMPEG, '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                   '-s', '32x32', '-r', '10', '-i', 'pipe:0']
        if vf:
            command += ['-vf', vf]
        subprocess.run(command + ['-fps_mode', 'passthrough', '-c:v', 'ffv1', str(path)],
                       input=frames.tobytes(), capture_output=True, check=True, timeout=20)
        return path

    def test_encoded_positive_negative_and_short(self):
        for name, levels, count in [('flash', [0, 255] * 4 + [0], 4),
                                    ('static', [127] * 10, 0), ('step', [0] * 5 + [255] * 5, 0),
                                    ('short', [0, 255, 0], 1)]:
            result = measure(self.encode(name + '.mkv', levels), ffmpeg=FFMPEG, ffprobe=FFPROBE)
            self.assertEqual(result['status'], 'ok', result)
            self.assertEqual(result['summary']['flash_events'], count)
            self.assertIn('ffmpeg_version', result['provenance'])

    def test_vfr_and_missing_or_unreadable_are_unknown(self):
        path = self.encode('vfr.mkv', [0, 255] * 4 + [0],
                           'setpts=PTS+2/TB+if(gte(N\\,4)\\,1/TB\\,0)')
        result = measure(path, ffmpeg=FFMPEG, ffprobe=FFPROBE)
        self.assertEqual(result['status'], 'ok', result)
        self.assertEqual(result['summary']['flash_events'], 4)
        self.assertLess(result['summary']['max_flashes_in_one_second'], 4)
        self.assertAlmostEqual(result['coverage']['timestamp_origin_seconds'], 2)
        bad = self.root / 'bad.mp4'
        bad.write_bytes(b'not a movie')
        for path in (bad, self.root / 'missing.mp4'):
            result = measure(path, ffmpeg=FFMPEG, ffprobe=FFPROBE)
            self.assertEqual(result['status'], 'unknown')
            self.assertIsNone(result['summary']['flash_events'])

    def test_frame_limit_never_becomes_full_clip_zero(self):
        path = self.encode('limited.mkv', [0] * 10)
        result = measure(path, Config(max_frames=4), ffmpeg=FFMPEG, ffprobe=FFPROBE)
        self.assertEqual(result['status'], 'unknown')
        self.assertIsNone(result['summary']['flash_events'])

    def test_cli_records_unknown_and_refuses_overwrite(self):
        import json

        path = self.encode('static.mkv', [127] * 10)
        output = self.root / 'results.jsonl'
        command = [sys.executable, '-m', 'dbmetrics.cli.flicker', str(path),
                   str(self.root / 'missing.mp4'), '--output', str(output), '--ffmpeg', FFMPEG,
                   '--ffprobe', FFPROBE]
        first = subprocess.run(command, capture_output=True, timeout=20)
        self.assertNotEqual(first.returncode, 0)
        original = output.read_bytes()
        rows = [json.loads(line) for line in original.splitlines()]
        self.assertEqual([row['status'] for row in rows], ['ok', 'unknown'])
        second = subprocess.run(command, capture_output=True, timeout=20)
        self.assertNotEqual(second.returncode, 0)
        self.assertEqual(output.read_bytes(), original)


if __name__ == '__main__':
    unittest.main()
