# Full-pipeline timing: anchord

Four fixed diagnostic frames, three repetitions, one separate nonempty warmup.
No cached masks or DA3 priors used for timed inference. No accuracy conclusion is drawn.
Startup from script entry: 21.126 s. Warmup: 69.862 s.

| Stage | Mean (s) | Median (s) | Min (s) | Max (s) |
|---|---:|---:|---:|---:|
| read_s | 0.030 | 0.030 | 0.026 | 0.033 |
| mask_s | 0.153 | 0.152 | 0.132 | 0.174 |
| da3_s | 0.147 | 0.146 | 0.145 | 0.154 |
| grounding_s | 16.049 | 15.895 | 10.025 | 22.117 |
| pipeline_s | 16.379 | 16.243 | 10.331 | 22.464 |

CUDA work is synchronized; AnchorD output is materialized before its timer stops.
Timing excludes scoring/reference-depth loading and disk output. Startup excludes interpreter launch and network cold downloads.
The selected empty/nonempty examples are not a representative runtime sample.
Changed mask pixels across measured calls: 0.
