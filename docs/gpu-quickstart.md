# Running from a Mac using a hosted GPU

A Mac can edit the repository and run the CPU tests, but cannot execute NVIDIA CUDA kernels locally. Use a Linux cloud GPU or Colab GPU runtime. Colab availability and GPU model are not guaranteed.

1. Create a notebook in Google Colab, then Runtime > Change runtime type > GPU. Check `!nvidia-smi`.
2. Upload `InferOpt.zip` into the notebook's session files (usually `/content/InferOpt.zip`).
3. Execute these cells one at a time:

```python
!unzip -q /content/InferOpt.zip -d /content
%cd /content/InferOpt
!python -c 'import torch; print(torch.__version__, torch.cuda.is_available())'
!python -m pip install -e '.[llm,quant,plot,dev]'
```

If imports were already loaded before installing, restart the runtime session if necessary and change directory back to the repository. Avoid overwriting the managed GPU runtime's PyTorch build unless required.

```python
!python -m pytest -q
!inferopt bench --variants fp16 no-cache static --warmup 2 --repeats 5 --out results/baseline.json
!inferopt kernel --rows 128 --hidden 896 --out results/kernel.json
!inferopt bench --variants fp16 static compiled int8 triton-norm --warmup 3 --repeats 10 --out results/optimized.json
!inferopt report --input results/optimized.json --out results/optimized
!inferopt graph --length 32 --out results/graph
```

Check worker logs if a variant fails. A T4 can be used for FP16 and suitable bitsandbytes experiments, but not native FP8 or BF16. The ModelOpt and TensorRT-LLM workflows need a separately compatible environment, preferably a supported container.

```python
!inferopt select --input results/optimized.json --memory-gib 8 --max-ppl-increase 0.05
!zip -qr /content/inferopt-results.zip results
from google.colab import files
files.download('/content/inferopt-results.zip')
```

Save your results before disconnecting. Downloaded model weights and temporary compilation caches do not need to be published.

## CPU-only test

```bash
python -m pip install -e '.[dev]'
python -m pytest -q -m 'not gpu and not hf'
```

With Transformers installed and internet access for the model download, a slow CPU functional run is possible:

```bash
inferopt bench --device cpu --variants fp32 --prompt-tokens 16 --new-tokens 4 --repeats 2 --out results/cpu.json
```

CPU results are not evidence of NVIDIA GPU performance; the GPU memory constraint cannot rank CPU results.

A ready-to-run notebook is also included in `examples/gpu_experiments.ipynb`. For Docker on a Linux host with the NVIDIA Container Toolkit, the optional Dockerfile can be used as follows (the image and driver combination has not been validated locally):

```bash
docker build -t inferopt .
mkdir -p results
docker run --rm --gpus all -v "$PWD/results:/workspace/InferOpt/results" inferopt bench --variants fp16 static --out results/docker.json
```

Override `BASE_IMAGE` with a compatible CUDA-enabled PyTorch development image if the default tag does not fit your driver or is unavailable. Model weights are downloaded inside the container unless a Hugging Face cache volume is mounted.
