# Depth checks in this lab account

The user's TransCG data is present at `$HOME/CSC478-Expansion/data_expansion_52/transcg`, with the original pilot also under `$HOME/CSC478-Transparent-Depth/transcg-data-5/transcg` and the corresponding second archive. Reuse these files. The full home-directory search found the mask environment but no `DA3MONO-LARGE` cache or pilot prediction file. Home usage was 18 GB before depth setup.

There is no dependency on another account's paths for timing. `code/setup_depth_checks.sh` creates `venv-depth-checks` in this checkout, using the existing Python 3.12 interpreter. It adds the mask environment's site-packages to the end of the new interpreter's search path. This reuses the large working PyTorch installation and installs depth dependencies into the new environment, with exact torch/torchvision/transformers constraints. The new environment is tied to the original venv's location and is not a portable copy. The original environment's installed-version list is compared before and after setup.

The script uses the recorded AnchorD and DA3 source revisions and avoids pip's download cache to reduce quota usage. It checks PyTorch CUDA, JAX GPU, versions and dependency consistency before claiming readiness. A fresh environment is not automatically numerically identical to the teammate's old environment; these checks support a new diagnostic/timing run, not reproduction of the old F/G results.

```bash
cd "$HOME/CSC478-ClearGrasp"
git pull --ff-only
bash code/setup_depth_checks.sh
```

Do not install directly into or replace the successful mask venv. Existing data, masks and original depth results remain unchanged. Stop and inspect the actual error if the setup fails.

The missing original DA3 cache is distinct from publicly available model weights. A fresh, separately named pilot prediction cache can support a new standalone geometry diagnostic. Its checkpoint and software identity must be recorded before scoring, and its hashes compared with the saved original identities. Such a diagnostic must not be labelled a reproduction unless the predictions actually match. The original-cache checker remains available if that cache is recovered later.
