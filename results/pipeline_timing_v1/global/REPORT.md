# Full-pipeline timing: global

Four fixed diagnostic frames, three repetitions, one separate nonempty warmup.
No cached masks or DA3 priors used for timed inference. No accuracy conclusion is drawn.
Startup from script entry: 16.781 s. Warmup: 0.886 s.

| Stage | Mean (s) | Median (s) | Min (s) | Max (s) |
|---|---:|---:|---:|---:|
| read_s | 0.030 | 0.030 | 0.027 | 0.033 |
| mask_s | 0.163 | 0.161 | 0.139 | 0.197 |
| da3_s | 0.149 | 0.150 | 0.144 | 0.160 |
| grounding_s | 0.024 | 0.023 | 0.012 | 0.036 |
| pipeline_s | 0.366 | 0.364 | 0.324 | 0.400 |

CUDA work is synchronized; AnchorD output is materialized before its timer stops.
Timing excludes scoring/reference-depth loading and disk output. Startup excludes interpreter launch and network cold downloads.
The selected empty/nonempty examples are not a representative runtime sample.
Changed mask pixels across measured calls: 0.
