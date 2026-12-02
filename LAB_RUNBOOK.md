# Lab execution runbook

**Historical workflow.** The commands below predate AnchorD seed control. Use [REPRODUCING.md](REPRODUCING.md) and [ANCHORD_CONTROLS.md](ANCHORD_CONTROLS.md) for current verification and F/G inference. Preserve these instructions as context for original A–E results; their F/G outputs are uncontrolled and cannot support masking comparisons.

The project tests whether ignoring sensor depth inside a transparent-object mask improves training-free depth grounding with Depth Anything 3 Mono and AnchorD. The lab package contains 152 TransCG test frames from both cameras, reference depth and masks, the pipeline in `code/`, and `setup_lab.sh`.

Run the commands below in the lab machine's SSH terminal from the project directory. Check the current experiment scope in `README.md` before starting a new batch. Use the existing method code and retain the original results.

1. Inspect the GPU and CUDA driver with `nvidia-smi`. Reuse the existing verified environment. A fresh Python 3.12 environment can use `bash setup_lab.sh NEW_VENV_DIRECTORY`, which pins the recorded CUDA 12.6 wheel/source versions and refuses existing destinations. Check CUDA JAX and PyTorch access, then repeat the current control checks before new F/G experiments.
2. Run a two-frame smoke test from `code/`:

   ```bash
   python 05_run_all_da3.py --device cuda --limit 2 --out smoke
   ```

   Check timing and confirm `results/smoke.csv` contains methods A, B, C, C2, D, E0, E, F and G.
3. Once the smoke test and experiment scope are verified, start the resumable full oracle run from `code/`:

   ```bash
   nohup python 05_run_all_da3.py --device cuda --out all_oracle > run.log 2>&1 &
   ```

   Check `tail run.log` periodically. Inspect frame errors rather than silently skipping them. If GPU memory is insufficient, record the change and use `--scale 0.5 --out all_oracle_half` as a separate condition.
4. Generate the breakdown tables:

   ```bash
   python 04_breakdowns.py ../results/all_oracle.csv
   ```

5. Record the overall table, per-camera table, paired win rates, especially G versus F, and mean seconds per frame. Package the CSV, JSONL, Markdown and PNG results for transfer.

Method labels are A for raw sensor, B for inpainting, C/C2/D for global alignment variants, E0/E for patchwise alignment, F for published AnchorD, and G for AnchorD with sensor depths set to NaN inside the oracle mask. Metrics use the reference transparent-object pixels.
