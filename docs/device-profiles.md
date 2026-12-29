# Device profiles

Fourier Samples renders for a device from its profile. A profile is only as good as its facts,
so **every value cites a page of the device's manual or says it's a convention or unverified**:
`{value: 127, cite: path-length}` points at a quote and page in the profile's `citations:`, and
`{value: 128, status: convention}` or `status: unverified` says nobody has cited it. The loader
refuses a value without one of these. `digitakt_2`, `m8_tracker`,
`squid_salmple` and `samples_ii` are cited.

The maintainer keeps the manuals and checks device facts in a separate tool, outside this
repository. When the manual PDFs are present, `FOURIER_MANUALS_DIR` lets
`tests/test_device_citations.py` check that every quote is on its cited page; without them it
skips that check.

## Where profiles come from

- The package's profiles load first (`fourier devices show <id>` prints each one's file, and
  they're [on GitHub](https://github.com/bvk7787/fourier-samples/tree/main/config/devices)),
  then each folder in `$FOURIER_DEVICES` (separated like `PATH`), then
  `~/.config/fourier/devices`. Your own survive an update.
  `FOURIER_DEVICES=none` turns them off, as the test suite does.
- A profile of your own with a package profile's id is skipped, and `fourier devices list` says
  so. With `override: true` at the top, it replaces that profile instead. Among your own
  folders, the first to define an id wins.
- `extends: <id>` starts a profile from another one and changes only what it sets. `paths`,
  `audio` and `citations` merge key by key:

```yaml
id: m8_tracker
override: true
extends: m8_tracker
paths:
  card_dir: {value: /Samples/My-Set, status: convention}
```

## What a render does with each value

| Key | A render |
|-----|----------|
| `audio.sample_rate`, `bit_depth`, `channels` | converts to them (8-bit: TPDF-dithered, unsigned in WAV, signed in AIFF) |
| `audio.formats` | writes WAV when the list has `wav`, else AIFF (`.aif`) |
| `audio.max_duration_s` | cuts a longer file there, with a 5 ms fade (never a single-cycle waveform); a loop keeps the most whole bars that fit |
| `audio.cue_sets` | gives breaks (`DRUMLOOPS`, `SLICE`) `cue ` markers on their beat grid, or at the slice points their files bring, at most this many cue sets |
| `audio.max_slices` | leaves out of the `SLICE` set the loops whose 16th-note grid needs more slices |
| `paths.card_dir`, `root` | puts the render there on the card (`fourier sync`); `root` is also the render's folder inside `<renders>/<device>` |
| `paths.folder_depth` | 2: `CATEGORY/family/file`; 1: `CATEGORY/family__file`. `root` counts as one level, so a profile with `root` needs 2 or more |
| `paths.files_per_folder` | continues a full folder in numbered siblings (`punchy`, `punchy-2`, ...); `null`: no limit |
| `paths.max_path_length` | the build sizes the master's names for it when the device is in `devices`; otherwise the render shortens what doesn't fit (below) |
| `paths.max_name_length` | cuts a longer file or folder name in the middle (a cut that makes two names equal adds `_2`) |
| `paths.roots` | the folders under `card_dir` Fourier owns, the first holding the categories. A sync lists, copies and deletes only inside them (and in the bank sets it made, with `bank_sets`) |
| `paths.shown_name_length` | warns when two names in one folder look alike in that many characters |
| `paths.takes` | `true`: the render holds a kit hit's recorded takes (manifest entries with `take_of`, from an MPC program kit); without it they're left out of the render and its path lock, and nothing else changes |
| `paths.kit_folders` | `true`: the Samples II's kits from your recipe (`samples_ii_kits.yaml`, packs/samples_ii.py) and the `settings.txt` for its stick are all the render holds; nothing of the master, and `render` takes no release |
| `paths.bank_sets` | the Squid Salmple's bank sets (the templates: yours in `~/.config/fourier/squid_templates.yaml`, else the package's `config/squid_templates.yaml`); a sync writes only into the set and bank folders it made, a bank as one unit |
| `sample_refs: copies` | the device copies samples into its memory: a release render locks no paths |
| `paths.ascii_names` | when set, names are NFC-normalized. `true` also makes them plain ASCII (accents dropped, `ß` as `ss`, anything else `_`) |
| `paths.pool_categories` | the master categories (and sets) the render keeps in the device's folder; unset, every one. On a profile with bank sets, a category the banks draw on is still rendered for them and left out once they're written |
| `paths.pool_family_max` | the most files a family folder keeps in the device's folder: `{default: 24, DRUMLOOPS: null}` caps every family at 24, but for breaks. A family keeps its locked files, then the ones rated Keep, then its packs' files in turn. Unset, no cap. On a profile with bank sets, the rest still feed the banks |
| `paths.pool_prepare` | sounds fitted to the device as they're rendered, by category. `tuned`: only the ones the build tuned to C. `note`: none over `audio.max_duration_s`, a known note tuned to C (a loop keeps its speed). `clip`: the longest stretch that fits and is at least half sound, with short fades. `loop`: a steady stretch crossfaded to loop, a known note tuned to C; one that decays too far stays out. `table`: each library folder's single cycles as one wavetable of 64 at C, a marker each (`WAVES` only). The master stays as it is. For a mono, 16-bit, 44.1 kHz device, and not for a category that self-filling bank sets draw on |
| `paths.lowercase_names` | `true` puts family folders and file names in lower case (category folders keep theirs), for a device that lists a folder in an order case could change |
| `storage_mb` | warns when a render is bigger; `size = "auto"` fits the master to it |

**A device not in `devices`.** A family folder holding a path over the limit gets one shorter
name, cut in the middle and sized from its longest path, and each file is then cut as much as it
still needs. `render --check` shows the same names, and both say how many were cut. A render
stops, writing nothing, if a path can't fit.

**Locked paths.** Once a release is rendered for a device, its paths are locked. A later change
to a name rule or the folder limit applies to new files only. A change to the audio format stops
the render until you restore the profile or start a new lock.
