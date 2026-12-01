# training

Scaffold only. The plan is [`docs/TRAINING.md`](../docs/TRAINING.md). There is no trainer, no dataset, and no checkpoint in this directory.

`uv` is the toolchain, inside WSL2 on a Windows machine with a single 32 GB NVIDIA GPU. From this directory:

```sh
uv sync
```

The default torch wheel may be CPU-only. Install the CUDA build that matches the driver `nvidia-smi` shows in WSL before a real run. Anything the run writes goes in `out/`, which is gitignored, along with `*.gguf` and the rest of the weight formats.

The first code this pipeline needs is the host assembler in the kernel tree, not a training script.
