"""Depth Pro against DA3 Mono: tables and paired comparisons from results/depthpro/{cleargrasp,transcg}.csv.
Usage: python 45_analyze_depthpro.py
Writes results/depthpro/README.md, summary.csv and paired.csv.
Checks first that the DA3 rows reproduce earlier results (ClearGrasp method D per frame, corrected L515 means).
Paired intervals resample clusters (TransCG scenes; ClearGrasp has no scene labels, so single frames) and average the
frame-level differences inside the resampled clusters. Deterministic (bootstrap seed 0).
Scoring: dataset glass pixels with valid reference depth. Predicted masks = the frozen radius-3 masks, ref = dataset masks."""
import os
import numpy as np, pandas as pd
from common import ROOT

OUT = os.path.join(ROOT, "results", "depthpro")
METHODS = ["prior_raw", "prior_aligned", "C", "C2", "D", "E"]
L515_EARLIER = {"C": 5.155, "C2": 3.939, "D": 3.817}      # results/transcg_metric_l515_v1/README.md, cm


def load():
    d = pd.concat([pd.read_csv(os.path.join(OUT, f"{n}.csv")) for n in ("cleargrasp", "transcg")], ignore_index=True)
    d["mae_cm"] = d.mae * 100
    return d


def check(d):
    cg = d[(d.dataset == "cleargrasp") & (d.prior == "DA3") & (d["mask"] == "pred") & (d.method == "D")].set_index("key")
    old = pd.read_csv(os.path.join(ROOT, "results", "cleargrasp_simple", "cleargrasp_glass_dilate3.csv"))
    old = old[old.method == "D"].set_index("frame_key")
    if len(cg) != 286 or not np.allclose(cg.mae.reindex(old.index), old.mae, atol=1e-9):
        raise SystemExit("DA3 method D on ClearGrasp differs from the published ClearGrasp results")
    l5 = d[(d.dataset == "transcg") & (d.prior == "DA3") & (d["mask"] == "pred") & (d.group == "L515")]
    for m, v in L515_EARLIER.items():
        got = l5[l5.method == m].mae_cm.mean()
        if abs(got - v) > 0.002:
            raise SystemExit(f"DA3 {m} on L515 is {got:.3f} cm, the corrected pilot reports {v}")
    for n in ("cleargrasp", "transcg"):
        q = d[(d.dataset == n) & (d.method != "sensor")]
        counts = q.groupby(["prior", "mask", "method"]).key.nunique()
        if counts.min() != q.key.nunique():
            raise SystemExit(f"{n}: some method is missing frames")


def boot(x, clusters, rng, n=10000):
    x = np.asarray(x, float)
    groups = pd.Series(x).groupby(np.asarray(clusters)).agg(["sum", "count"])
    s, c = groups["sum"].to_numpy(), groups["count"].to_numpy()
    idx = rng.integers(0, len(s), (n, len(s)))
    b = s[idx].sum(1) / c[idx].sum(1)
    return x.mean(), *np.percentile(b, [2.5, 97.5])


def md(df):
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(f"{v:.2f}" if isinstance(v, (float, np.floating)) else str(v) for v in r) + " |")
    return "\n".join(out)


def main():
    d = load()
    check(d)
    rng = np.random.default_rng(0)
    groups = [("ClearGrasp D415 test", "cleargrasp", "real-test/d415"), ("ClearGrasp D435 test", "cleargrasp", "real-test/d435"),
              ("ClearGrasp D435 val", "cleargrasp", "real-val/d435"), ("TransCG D435", "transcg", "D435"),
              ("TransCG L515", "transcg", "L515")]
    summary, paired = [], []
    for name, ds, g in groups:
        q = d[(d.dataset == ds) & (d.group == g)]
        frames = q.key.nunique()
        for mask in ("pred", "ref"):
            for method in METHODS[1:]:
                row = dict(Group=name, Frames=frames, Mask=mask, Method=method)
                for prior in ("DA3", "DepthPro"):
                    row[prior] = q[(q.prior == prior) & (q["mask"] == mask) & (q.method == method)].mae_cm.mean()
                summary.append(row)
                a = q[(q.prior == "DepthPro") & (q["mask"] == mask) & (q.method == method)].set_index("key")
                b = q[(q.prior == "DA3") & (q["mask"] == mask) & (q.method == method)].set_index("key")
                diff = a.mae_cm - b.mae_cm.reindex(a.index)
                m, lo, hi = boot(diff.to_numpy(), a.cluster.reindex(diff.index).to_numpy(), rng)
                paired.append(dict(Group=name, Mask=mask, Method=method, Diff_cm=m, CI_low=lo, CI_high=hi,
                                   Share_DepthPro_better=float((diff < 0).mean())))
        summary.append(dict(Group=name, Frames=frames, Mask="none", Method="prior_raw", DA3=np.nan,
                            DepthPro=q[(q.prior == "DepthPro") & (q.method == "prior_raw")].mae_cm.mean()))
        sensor = q[q.method == "sensor"].mae_cm.mean()
        summary.append(dict(Group=name, Frames=frames, Mask="none", Method="sensor", DA3=sensor, DepthPro=sensor))
    summary, paired = pd.DataFrame(summary), pd.DataFrame(paired)
    summary.to_csv(os.path.join(OUT, "summary.csv"), index=False)
    paired.to_csv(os.path.join(OUT, "paired.csv"), index=False)

    pred = summary[summary.Mask == "pred"]
    show = pd.DataFrame([dict(Group=g[0], Frames=int(pred[pred.Group == g[0]].Frames.iloc[0]),
                              **{f"{m} {p}": pred[(pred.Group == g[0]) & (pred.Method == m)][p].iloc[0]
                                 for m in ("C", "D", "E", "prior_aligned") for p in ("DA3", "DepthPro")}) for g in groups])
    raw = summary[summary.Method == "prior_raw"].set_index("Group").DepthPro
    sens = summary[summary.Method == "sensor"].set_index("Group").DA3
    raw_tab = pd.DataFrame({"Group": [g[0] for g in groups], "Raw sensor (where it reads)": [sens[g[0]] for g in groups],
                            "Depth Pro alone": [raw[g[0]] for g in groups]})
    p = paired[(paired.Mask == "pred") & paired.Method.isin(["C", "D", "E", "prior_aligned"])].copy()
    p["Difference (cm)"] = [f"{v:+.2f}" for v in p.Diff_cm]
    p["95% interval"] = [f"[{a:+.2f}, {b:+.2f}]" for a, b in zip(p.CI_low, p.CI_high)]
    p["Depth Pro better on"] = [f"{v:.0%} of frames" for v in p.Share_DepthPro_better]
    p = p[["Group", "Method", "Difference (cm)", "95% interval", "Depth Pro better on"]]
    ref = summary[(summary.Mask == "ref") & (summary.Method == "D")][["Group", "DA3", "DepthPro"]].rename(
        columns={"DA3": "D, ref. masks, DA3", "DepthPro": "D, ref. masks, Depth Pro"})
    text = f"""# Depth Pro against DA3 Mono

Glass MAE in cm, same frames, masks, fitting code and scoring for both models. Depth Pro (`apple/DepthPro-hf`, Hugging Face
`transformers`, revision `de816c8c`) predicts metres and estimates its own focal length. No intrinsics are given, no setting was
tuned, and the model runs once per frame on the unmodified RGB image. TransCG depth uses the corrected camera-specific units.
Made by `code/44_depthpro.py` (predictions and scoring, RTX 4080) and `code/45_analyze_depthpro.py` (this page).
Mask-aware methods use the frozen radius-3 predicted masks unless stated. ClearGrasp: 286 frames; TransCG: the 152-frame
pilot (76 D435, 76 L515). This is the simple-method comparison only. AnchorD was not run with Depth Pro.

## Mean glass MAE (cm), predicted masks

{md(show)}

C uses all sensor pixels to fit, D leaves the masked pixels out of the fit and the output, E is the patch-wise version,
"prior_aligned" is the model fitted to the sensor and used everywhere without copying any sensor value.

## Without any grounding

{md(raw_tab)}

Depth Pro's own metres are far from the reference on these close-range scenes. On four ClearGrasp frames checked by hand, its estimated focal lengths were within
about 20% of the camera's, so the focal estimate alone does not explain this. TransCG intrinsics were not checked. The conversion to metres follows the
published model (inverse depth scaled by width over focal length). The raw sensor row is scored only where it gives a reading.

## Depth Pro minus DA3 (negative means Depth Pro is better)

{md(p)}

## Reference masks

{md(ref)}

## Notes

- DA3 results here reproduce the published ones: ClearGrasp method D matches per frame, and corrected L515 C, C2 and D match
  the corrected pilot's means (5.155, 3.939, 3.817 cm).
- Intervals resample TransCG scenes. ClearGrasp has no scene labels, so its intervals resample single frames and are probably
  too narrow. The TransCG frames are the development scenes, including those used to choose the mask settings.
- Predictions are float32 at full image size; the per-frame record of model revision, library versions and file hashes is in
  `cleargrasp.identity.json` and `transcg.identity.json`.
"""
    with open(os.path.join(OUT, "README.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
