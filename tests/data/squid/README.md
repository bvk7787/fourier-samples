# Squid Salmple fixtures

Each `<case>.json` describes one channel: its synthetic audio (a sine, noise, clicks or a list
of values, all under 0.2 s), the bank channel, and the settings, cue sets, markers and CV
assignments to apply, in the Squid's raw units. Cue positions are byte offsets into the 16-bit
audio. Each `<case>.wav` is the file SquidManager's metadata writer made for it.

The WAVs were written by SquidManager c2f742a's own metadata code (SquidChannelProperties,
SquidMetaDataReader and SquidMetaDataWriter, compiled unchanged), through a small command-line
harness the maintainer keeps outside this repo because it links JUCE. The harness builds a
channel the way SquidManager does for a sample it hasn't seen, applies the case, and writes it.
`tests/test_squid_meta.py` checks that `fourier.devices.squid_meta` writes the same bytes from
the case and reads back the case's values.

The harness also checks the other direction: SquidManager's reader on the files Fourier writes,
and on a hand-made layout 186 chunk (`layout_186_chunk` in the test).

To regenerate, from the harness's checkout with SquidManager built beside it:

```bash
python make_cases.py                       # writes cases/*.json
uv run --project <repo> --locked python ab.py --repo <repo> --install
```

`--install` copies the cases and SquidManager's WAVs here; without it, `ab.py` only compares.

`templates-0.2.0.yaml` is the package's bank set templates file as Fourier 0.2.0 shipped it.
`tests/test_squid_module_sim.py` renders a 0.2.0 stick with it, to check what a sync with
today's sets does to one.
