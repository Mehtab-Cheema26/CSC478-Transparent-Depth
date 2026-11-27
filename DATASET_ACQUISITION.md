# Acquire the existing 152 TransCG frames

Use `code/12_acquire_transcg.py`, which needs only Python 3.10+ and its standard library.
Do not run `01_make_manifest.py`: the existing manifest defines the comparison subset.

The [official TransCG download page](https://graspnet.net/transcg) links to Google Drive ZIPs.
The current manifest needs only `transcg-data-5.zip` (scenes 41–50),
`transcg-data-10.zip` (scenes 91–100), and the metadata in `transcg-info.zip`.
The downloader uses those official file IDs and HTTP byte ranges to read ZIP indexes
and selected entries. No extra Python packages, full archive, surface normals,
object meshes, or other frames are needed. If Google reaches its download limit,
use the optional [public unofficial mirror](https://huggingface.co/datasets/fusinjay/transcg)
with `--source huggingface` as described below.

## Google download limit: resume from the mirror

The first lab download stopped after at least 64 saved files because Google returned
an HTML "Quota exceeded" page. This is Google's download limit, separate from the
lab's disk quota. The existing files remain available.

Transfer the updated `code/12_acquire_transcg.py` from local Windows using the SCP
command below, then run in the lab project root:

```bash
python3 -u code/12_acquire_transcg.py --download --source huggingface
python3 code/12_acquire_transcg.py --verify
sha256sum manifest.json
```

The mirror is pinned to revision `f667995c1d6dfc5438006f24bf05eae0e7d74ea9`.
All three archive sizes and all selected-file counts, extracted-byte totals and
compressed-byte totals were checked against our earlier official measurements.
The script enforces those measurements before saving files. This is not a full
cryptographic comparison of entire archives. Each output is still checked against
the ZIP entry CRC; existing downloaded files must match the mirror entry size and
CRC before reuse. Existing mismatches cause an error and are preserved.
The receipt records the chosen download host and mirror revision.

## Measured storage

On November 27, 2026, a local read of the official ZIP indexes confirmed all required entries:

| Source | Selected files | Extracted bytes | Compressed bytes |
| --- | ---: | ---: | ---: |
| Archive 5 | 272 PNGs | 135,423,591 | 121,625,966 |
| Archive 10 | 336 PNGs | 196,171,967 | 181,903,917 |
| Info archive | 1 metadata JSON | 1,607 | 523 |
| Total | 609 files | 331,597,165 | 303,530,406 |

The subset occupies approximately **0.332 GB** (decimal), with approximately **0.304 GB**
of compressed entry payload. Network transfer also includes ZIP indexes, local file
headers, and range read-ahead. Only one temporary extracted file is saved at a time;
the largest selected file is under 2 MB. The two full data ZIPs alone occupy
31,291,198,962 bytes, so keeping both does not fit a 30 GB project budget.

The subset fits within that budget if the account has at least **0.5 GB of remaining
quota**; allow additional room for the venv, model weights, caches, and experiment
outputs. The downloader limits the total subset to 2 GB by default and checks filesystem
free space, but cannot measure the university's per-user quota. `df` shows shared volume
capacity rather than personal quota.

## Coordinate before using the lab

No lab commands were run while preparing this script. Before transfer or acquisition,
agree with the user on the next remote step. In their existing lab terminal, these
read-only checks establish the machine, current home usage, and whether a prepared
package or data already exists:

```bash
hostname
du -sx --block-size=1 "$HOME"
du -sh "$HOME/CSC478-Transparent-Depth" "$HOME/.cache" "$HOME/.local/share/uv" 2>/dev/null
find "$HOME" -maxdepth 4 \( -name lab_package.zip -o -name lab_package -o -name transcg \) -print
command -v tmux
```

Compare usage with the 30 GB quota and obtain quota information from the lab if needed.
Home usage is a conservative proxy only if that is the quota's accounting scope.
If data or the teammate's `lab_package.zip` already exists, inspect it before downloading
anything. The two archive-specific output directories also match `common.py`'s search order.
Existing data in `transcg-data/` can be reused by the pipeline, but this downloader
checks/writes its own archive-specific locations; avoid an unnecessary second copy.

Once the remote step is agreed, copy from **local Windows PowerShell**:

```powershell
scp "C:\CSC478-Project\CSC478-Transparent-Depth\code\12_acquire_transcg.py" cheem133@dh2020pc03.utm.utoronto.ca:~/CSC478-Transparent-Depth/code/
```

In the **lab terminal**, inspect the plan first (network index reads, no dataset writes):

```bash
cd "$HOME/CSC478-Transparent-Depth"
sha256sum manifest.json
python3 code/12_acquire_transcg.py --plan
```

The expected existing manifest SHA-256 is:

```text
8687675134654ca5c203c0d8efea350b0d9e343acce75e0567fde66fbb162bcd
```

After reviewing remaining quota and the plan, download in a persistent terminal if
available. This job uses the network and CPU; it does not use the GPU. For example,
start `tmux new -s transcg-data`, then run:

```bash
cd "$HOME/CSC478-Transparent-Depth"
python3 -u code/12_acquire_transcg.py --download
python3 code/12_acquire_transcg.py --verify
sha256sum manifest.json
```

With tmux, detach with Ctrl-B then D and return with `tmux attach -t transcg-data`.
Only use tmux if the earlier availability check found it. The download is resumable
by repeating `--download` if the session ends. No runtime estimate has been measured
on the lab network.

## Outputs and recovery

For every manifest row, the script retains these original PNG bytes:

```text
transcg-data-5/transcg/scene<scene>/<idx>/rgb<cam>.png
transcg-data-5/transcg/scene<scene>/<idx>/depth<cam>.png
transcg-data-5/transcg/scene<scene>/<idx>/depth<cam>-gt.png
transcg-data-5/transcg/scene<scene>/<idx>/depth<cam>-gt-mask.png
```

Scenes 91–100 use `transcg-data-10/` instead. Metadata goes to
`transcg-info/transcg/metadata.json`. These locations are already supported by
`code/common.py` and `code/11_predict_masks.py`; the large data directories are
already ignored by Git. Depth stays in the original 16-bit PNG format.

`results/dataset_acquisition.json` records the manifest hash, official source IDs,
all 609 output paths, sizes, ZIP CRC32 checksums, and range bytes received.

- `--plan` validates coverage and prints sizes without saving dataset files.
- `--download` checks all indexes before extraction, validates file dimensions and
  ZIP CRC32 checksums, then atomically installs each PNG. Completed files are reused
  only after matching the current ZIP size and CRC. Existing mismatched files are
  preserved and cause an error; inspect and move them aside before retrying.
- `--verify` works offline and checks coverage, 1280×720 PNG headers, and metadata.
  It does not decode all pixel data or recheck ZIP CRCs; rerun `--download` for CRC checks.
- A server that returns a full archive instead of HTTP 206 is rejected before its
  body is read. Transient failures are retried up to four times. If Drive continues
  throttling downloads or requires login, the script stops;
  it never falls back to saving a full ZIP. For Google failures, switch explicitly
  to `--source huggingface`; alternatively use the teammate's package.
- Failed downloads remove the current temporary file; completed files remain.
  After an abrupt process kill, a `*.download.png` or `*.download.json` may remain.
  Confirm no downloader is running, then move that temporary file aside before retrying.

Local validation includes offline integration tests for selection, resume,
manifest preservation, budget enforcement, missing entries, unsupported Range,
transient retry, truncated responses, CRC failure cleanup, mirror size enforcement,
and source-switch resume. Sixteen real PNGs
(all four file types, both cameras, one viewpoint in each archive) passed ZIP CRC
and dimension checks. Their depth files were 16-bit; metadata passed CRC validation
and confirmed all 13 manifest scenes belong to the official test split. The full
608-PNG download has not been run. Run the offline tests with:

```bash
python3 -m unittest discover -s code -p test_acquire_transcg.py -v
```

TransCG is by Hongjie Fang, Hao-Shu Fang, Sheng Xu, and Cewu Lu. Retain its
[original attribution and noncommercial share-alike license](https://graspnet.net/transcg)
when sharing data.
