# PMR-code

Code repository for photo moire removal experiments and demo development.

Project documents and research notes remain outside this repository. Large
datasets, model weights, checkpoints, and generated outputs are not tracked by
Git.

## Baseline

The first baseline is UHDM/ESDNet under `baselines/UHDM`. Its inference path is
being migrated to modern PyTorch while preserving the upstream network and
checkpoint structure.
