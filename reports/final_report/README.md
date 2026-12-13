# Current report source

Updated sources include the corrected TransCG L515 results, ClearGrasp,
Depth Pro under the simple methods, exploratory background analysis, corrected
timing and four included scientific figures. All models remain pretrained/frozen.

Copy `main.tex`, `refs.bib`, `sections/` and `figures/` into a copy of the
existing LaTeX project. Retain its original `ieeeconf.cls` and `preamble.tex`.
Required packages: graphicx, booktabs, amsmath, amssymb and url. Avoid duplicate
package loading. Disable graphics draft mode and recompile at least twice.

`python code/49_verify_report_sources.py` from the repository root checks
source environments, labels, citations and assets. It is not a TeX compilation.
The rebuilt PDF still requires visual review of floats, captions, references
and any applicable page limit. Superseded report PDF/Word exports have been
removed from the current tree; earlier versions remain in Git history.

Evidence: [background analysis](../../results/background_analysis_v1/README.md),
[Depth Pro](../../results/depthpro/README.md),
[corrected timing](../../results/pipeline_timing_corrected_v1/README.md),
[corrected L515](../../results/transcg_metric_l515_v1/README.md), and
[calibrated illustrations](../../results/qualitative_corrected_v1/README.md).

The additional 39 TransCG scenes assess segmentation only. Background labels
are exploratory appearance coding, not verified optical materials; textured
support and clutter coincide. No verified transparent-background benchmark,
new network training, independent background-accuracy evaluation or robot
grasp-success experiment is claimed.
