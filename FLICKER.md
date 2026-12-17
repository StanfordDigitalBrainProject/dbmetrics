# Experimental flash screening

`dbmetrics.experimental.flicker.measure(path)` computes an offline SDR screening
measure. It is **not clinical advice, a safety guarantee, or compliance
certification**. It is not included in the established sixteen CPU metrics or
connected to the website. Install the `technical` extra and FFmpeg/ffprobe.

```python
from dbmetrics.experimental.flicker import measure
report = measure("example.mp4", ffmpeg="/path/to/ffmpeg", ffprobe="/path/to/ffprobe")
print(report["status"], report["summary"])
```

```sh
python -m dbmetrics.cli.flicker example.mp4 another.mp4 --output /private/results.jsonl
```

The CLI creates a new JSONL file, refuses to overwrite an existing file, writes
unknown reports for failures, and exits nonzero if any clip is unknown. Results
contain source SHA-256, method and implementation hashes, binary paths/versions,
NumPy version, parameters, coverage, per-frame area traces and event evidence.

## Frozen method: wcag2008-whole-image-screen-v1

Reference: Caldwell, Cooper, Reid and Vanderheiden (eds.), *Web Content
Accessibility Guidelines (WCAG) 2.0*, W3C Recommendation, 11 December 2008,
[general flash and red flash thresholds, including Note 3](https://www.w3.org/TR/2008/REC-WCAG20-20081211/#general-thresholddef)
and [relative luminance](https://www.w3.org/TR/2008/REC-WCAG20-20081211/#relativeluminancedef).
This explicitly uses the historical saturated-red formula, rather than the
different chromaticity definition in WCAG 2.2.

1. Decode **every frame**, first video stream, no temporal resampling, crop or
   autorotation. FFmpeg area-resizes to 320 × 180 RGB8 by default. Spatial
   stretching preserves the whole-image area denominator; fine detail may be
   lost. Read actual presentation timestamps with ffprobe; never substitute
   frame index divided by nominal frame rate. Align frame counts, normalize to
   the first frame, and use the last frame's declared duration, falling back to
   the video stream end when absent. Missing/invalid timing is unknown.
2. Treat decoded SDR RGB as sRGB. Linearize each channel `c` in [0,1] with
   `c/12.92` for `c <= .04045`, otherwise `((c+.055)/1.055)**2.4`. The cutoff
   corrects the old .03928 value; both give identical results for RGB8 samples.
   Relative luminance is `.2126 R + .7152 G + .0722 B`.
3. At each pixel, track extrema with hysteresis. A transition begins on the
   frame whose excursion from the previous extremum first reaches the threshold
   (general: luminance change **>= .10**) and extends while later frames keep
   moving in the same direction, so gradual ramps accumulate into one running
   extremum. A general transition is valid once the darker of its start and its
   running extremum is **< .80**. Validity is re-evaluated on every extending
   frame; a transition becomes valid on the first frame meeting the condition
   and stays valid. Pair successive valid opposing transitions, greedily from
   clip start, without reusing a transition: when a transition becomes valid
   while an opposing valid transition is pending, record a pixel flash on that
   frame; otherwise the transition becomes pending. A transition that ends (the
   next reversal begins) without ever becoming valid clears the pending
   transition. Hold the state through static frames. Incomplete cycles at clip
   edges are not counted.
4. Red transitions use `S = max(0, R-G-B)`. Each excursion must satisfy
   `abs(delta S) * 320 > 20`. A red transition is valid once its start or its
   running extremum satisfies `R/(R+G+B) >= .80` (black is not saturated). Use
   the same running validity and nonoverlapping opposing-transition pairing,
   independently from general flashes.
5. A frame is a flash event when completed pairs at the **same pixels** occupy
   **more than .25 of the entire resized image**. The configurable
   `area_fraction` is the denominator fraction, not a solid angle. Preserve
   general and red events separately. The summary uses the pixel union of both
   types, counting a frame once; this is a conservative combined screening
   statistic, not a separate WCAG rule.
6. Count events in trailing windows `(t-1, t]`, using seconds. Four or more
   area-qualified events exceed the rate threshold. Exact one-second-separated
   endpoints cannot belong to one window. The duration fraction is the union
   length of times during the clip for which a trailing window exceeds three,
   divided by full clip duration. Integrate at event/expiry times, rather than
   averaging frames. Windows at clip start contain only available events;
   windows at the end are clipped to the clip. No extrapolation beyond the clip.

## Outputs and limits

`general`, `red` and `summary` each contain:

| Field | Meaning / units |
| --- | --- |
| `flash_events` | Number of area-qualified pair-completion frames |
| `max_flashes_in_one_second` | Maximum count in a one-second window |
| `fraction_above_threshold` | Clip time fraction with more than three events in its trailing second |
| `max_area_fraction` | Largest observed completed-pair pixel fraction, including subthreshold events |

`area_fraction_used` reports the configured whole-image threshold (the CLI always
uses .25; Python callers may pass `Config(area_fraction=...)`). `events` contains
frame indices, source-relative seconds and actual areas. `trace` contains one row
per decoded frame after the first, with that frame's general, red and summary
completed-pair area fractions. A static clip yields measured zeros;
missing, unreadable, timing-invalid or incomplete clips yield `status=unknown`
and null measurements. One-frame clips are unknown. Two-frame and very short
clips use their available transitions and actual duration without an artificial
minimum one-second duration. Defaults bound analysis to 1,800 frames and each
decoder/probe call to 120 seconds; exceeding a bound is unknown, never a prefix
score. Configurations exceeding 512 MiB of decoded RGB are rejected.

The WCAG area condition concerns .006 steradians within any ten-degree visual
field, not 25% of an arbitrary video. Screen geometry and viewing distance are
unknown here. Our whole-image proxy can miss a small but visually large flashing
region. It does not implement the fine-pattern exception. Spatial downsampling,
camera movement, scene cuts, pixel phase differences and cycles straddling clip
edges can change counts. Pixel pairs completing on different frames do not
aggregate into one event, and per-pixel pairing begins independently at clip
start. The measure includes temporal image changes regardless of their physical
cause; it does not isolate flashing light sources or measure all forms of flicker.

FFmpeg performs YUV-to-RGB conversion using its decoder metadata/defaults. SDR
BT.709 output is treated as sRGB, an explicit approximation; undocumented color
metadata adds uncertainty. Tagged HDR and non-BT.709 primaries return unknown.
No HDR/display calibration, solid-angle analysis, occlusion tracking or clinical
interpretation is provided. Sampling cannot recover flashes absent from the
source frames. Binary versions are recorded because decoding is part of the
measurement.

## Validation status

Synthetic RGB arrays and lossless encoded videos establish implementation
behavior: static images, single steps, small/low-amplitude flashes, ramps,
flashes decaying over a frame, red rises through unsaturated colors, rapid
general/red cycles, variable timestamps, short clips and failed inputs.
They do **not** establish sensitivity or specificity for natural videos.

Follow `VALIDATION.md` before integration: inspect calculations and contrasting
examples, freeze parameters, then have independent reviewers label a separate
review set using predetermined criteria. Report sensitivity, specificity,
uncertainty, unsupported color/timing cases and coverage. The hand-picked pilot
is descriptive exploration, not a labeled validation set; no scientific
classification-performance claim follows from passing tests or processing it.
