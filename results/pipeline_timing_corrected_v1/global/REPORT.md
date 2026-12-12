# Corrected full-pipeline timing: global

Sensor units: D435 /1000; L515 /4000, in metres. Historical timing outputs preserved.
Four fixed diagnostic frames, three repetitions, one separate nonempty warmup.
No cached masks or DA3 priors used for timed inference. No accuracy conclusion is drawn.
Startup from script entry: 18.946 s. Warmup: 0.861 s.

| Stage | Mean (s) | Median (s) | Min (s) | Max (s) |
|---|---:|---:|---:|---:|
| read_s | 0.030 | 0.030 | 0.027 | 0.034 |
| mask_s | 0.165 | 0.161 | 0.139 | 0.193 |
| da3_s | 0.151 | 0.152 | 0.144 | 0.167 |
| grounding_s | 0.018 | 0.017 | 0.012 | 0.026 |
| pipeline_s | 0.365 | 0.366 | 0.323 | 0.399 |

CUDA work is synchronized; AnchorD output is materialized before its timer stops.
Timing excludes scoring/reference-depth loading and disk output. Startup excludes interpreter launch and network cold downloads.
The selected empty/nonempty examples are not a representative runtime sample.
Changed mask pixels across measured calls: 0.
