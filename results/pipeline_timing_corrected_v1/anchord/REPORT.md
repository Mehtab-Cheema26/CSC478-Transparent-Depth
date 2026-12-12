# Corrected full-pipeline timing: anchord

Sensor units: D435 /1000; L515 /4000, in metres. Historical timing outputs preserved.
Four fixed diagnostic frames, three repetitions, one separate nonempty warmup.
No cached masks or DA3 priors used for timed inference. No accuracy conclusion is drawn.
Startup from script entry: 17.664 s. Warmup: 68.889 s.

| Stage | Mean (s) | Median (s) | Min (s) | Max (s) |
|---|---:|---:|---:|---:|
| read_s | 0.030 | 0.030 | 0.026 | 0.034 |
| mask_s | 0.155 | 0.154 | 0.133 | 0.178 |
| da3_s | 0.147 | 0.146 | 0.145 | 0.151 |
| grounding_s | 17.327 | 19.111 | 9.893 | 21.173 |
| pipeline_s | 17.660 | 19.447 | 10.205 | 21.524 |

CUDA work is synchronized; AnchorD output is materialized before its timer stops.
Timing excludes scoring/reference-depth loading and disk output. Startup excludes interpreter launch and network cold downloads.
The selected empty/nonempty examples are not a representative runtime sample.
Changed mask pixels across measured calls: 0.
