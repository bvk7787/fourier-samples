# Fourier Samples: third-party notices

Fourier Samples is Apache-2.0. It includes code ported from SquidManager, under SquidManager's
MIT license. It uses, but does not include, the rest of the following; each is installed or
downloaded separately and keeps its own license.

## SquidManager (ported code)

`src/fourier/devices/squid_meta.py` reads and writes the ALM Squid Salmple's `busy` metadata
chunk. It is a Python port of SquidManager's metadata code
(https://github.com/cpr2323/SquidManager, commit c2f742a10991d4b80b5b7fbbf229b9317e9c943c:
`Source/SquidSalmple/Metadata/` and `Source/SquidSalmple/SquidChannelProperties.cpp`). The WAVs
in `tests/data/squid/` were written by that code. SquidManager's license:

```
MIT License

SquidManager (c) Chris Roberts, 2023-2026.

Permission is hereby granted, free of charge, to any person obtaining a copy of this software
and associated documentation files (the "Software"), to deal in the Software without
restriction, including without limitation the rights to use, copy, modify, merge, publish,
distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the
Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or
substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING
BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
```

## CLAP model (the `[clap]` extra)

Fourier Samples' CLAP embeddings come from `laion/clap-htsat-unfused` on Hugging Face, pinned to
revision `8fa0f1c6d0433df6e97c127f64b2a1d6c0dcda8a` (`src/fourier/analysis/clap_features.py`)
and downloaded on first use. The model card lists the weights under the Apache-2.0 license
(https://huggingface.co/laion/clap-htsat-unfused).

The model was trained on LAION-Audio-630K, about 633,000 audio-text pairs gathered from
several sources. The dataset's README says the audio may be used for research purposes only
unless the owners of a source give permission for other uses
(https://github.com/LAION-AI/audio-dataset/blob/main/laion-audio-630k/README.md). The
dataset's terms are its own; Fourier Samples does not download or ship the dataset, its audio
or the model's weights.

## Rubber Band (the `[stretch]` extra)

Time-stretching can use `pyrubberband` (ISC license), which runs the `rubberband`
command-line program as a separate process (https://github.com/bmcfee/pyrubberband). The
Rubber Band Library is GPL-2.0-or-later, with a commercial license available from Breakfast
Quay (https://breakfastquay.com/rubberband/license.html). Fourier Samples doesn't link it and
falls back to librosa when it isn't installed.

## Device manuals

Device profiles (`config/devices/*.yaml`) name the manual they cite (title, version, its
maker's URL and the PDF's sha256) and quote short passages from it, each with its page, as
citations for the values they set. The manuals are their makers' copyright; Fourier Samples
neither downloads nor includes them.

## Libraries

Fourier Samples' Python dependencies (`pyproject.toml`, `uv.lock`) are installed from PyPI under
their own licenses, all permissive or weak copyleft, including: LGPL `soxr` and the libsndfile,
mpg123 and LAME libraries bundled in `soundfile`'s wheels; MPL-2.0 `certifi` and `tqdm`; and,
with the `[dev]` extra (the citation test), PDFium and its dependencies, bundled in `pypdfium2`
(itself Apache-2.0 / BSD-3-Clause) under BSD-style and other permissive terms. Anyone bundling
Fourier Samples with its dependencies (an app bundle, a container image) takes on those terms, and
on Linux, NVIDIA's for the CUDA libraries PyTorch pulls in.

## Trademarks

Elektron, Digitakt, Dirtywave, M8, ALM, Squid Salmple, Ableton, Live, Sononym and the other product and company
names in this repository, including instrument names used to label folders, are trademarks of
their owners. Fourier Samples is an independent project, not affiliated with or endorsed by any
of them.
