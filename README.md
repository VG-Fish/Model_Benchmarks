# Model_Benchmarks

The GB10 Pareto sweep is documented in [sweep/README.md](sweep/README.md), including staged
execution, training workflows, stress tests, and the inputs still needed for real benchmarks.

## Environment

Everything runs inside an Apptainer container (Ubuntu 24.04, CUDA 13.0 toolkit,
Python 3.12) through the `./ctr` wrapper. Rowdy's own OS (Rocky 9) is too old for
TensorRT, so don't use `.venv` directly from the host.

Building is incremental (`./ctr build` and `./build.py` are the same thing). Each
target rebuilds only when its inputs changed since its last build:

| target  | output                           | rebuilt when                                   |
|---------|----------------------------------|------------------------------------------------|
| `image` | `container/model-benchmarks.sif` | the `.def` file or a build argument changes    |
| `venv`  | `.venv`                          | the image, `pyproject.toml`, `uv.lock` or `.python-version` changes |
| `check` | (none; always runs)              | imports torch/transformers/vllm/tensorrt, shows the GPU |

```sh
./ctr build                   # bring everything up to date (first time: ~10 min)
./ctr build status            # what is stale, and why
./ctr build -n                # dry run
./ctr build check             # build, then smoke-test the environment
./ctr build -B image          # force a rebuild
./ctr build --arg PYTHON_VERSION=3.12.15   # override a %arguments default
./ctr build touch             # adopt an existing image/.venv as up to date
./ctr build clean [venv|image]
```

Input hashes live in `.build/` (git-ignored); the image build log is
`container/build.log`. A failed image build leaves the previous image in place.

Day to day:

```sh
./ctr add onnx polygraphy     # add packages (pyproject.toml + uv.lock + .venv)
./ctr remove onnx             # remove packages
./ctr sync                    # reinstall .venv exactly from uv.lock
./ctr python script.py        # run anything on the login node (no GPU)
./ctr shell                   # interactive shell, .venv already active

./ctr gpu python bench.py     # same, but on a GPU node via srun
./ctr gpu                     # interactive shell on a GPU node
```

`./ctr gpu` defaults to `-A mithuna -p rowdy-nodes`, 1 GPU, 1 hour. Override with
environment variables, e.g. `CTR_TIME=4:00:00 CTR_GPUS=2 ./ctr gpu python bench.py`,
and pass any other srun flags with `CTR_SRUN_ARGS` (e.g. `CTR_SRUN_ARGS="-w a000"`
for a GH200 node, `-w c000` for a GB10).

In an sbatch script, just call `./ctr python bench.py`; `--nv` GPU passthrough is
turned on automatically when the node has a GPU.

Reproducing the environment elsewhere needs only this repo: `./ctr build` recreates
the image from the definition file and the exact package set from `uv.lock`. The
`.sif` image and `.venv` are not committed.

## Logging GPU usage
You can use:
```bash
nvmon
```
to see an interactive display for GPU usage in your terminal.
