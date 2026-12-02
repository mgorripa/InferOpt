# Initial validation record

Local environment: Python 3.13.5, PyTorch 2.10.0+cpu. CUDA was unavailable, and neither Transformers nor Triton was installed. The repository's CPU test suite was executed without downloading any model weights.

```text
$ PYTHONPATH=src python -m pytest -q --disable-warnings
.............sssssss                                                     [100%]
13 passed, 7 skipped
```

The six Triton CUDA parameter combinations and the one optional Hugging Face integration test were skipped. The tests that ran cover actual CPU computations and graph export, not GPU throughput. The optional ModelOpt and TensorRT-LLM scripts were not executed. Run the GPU quickstart to collect and publish real performance measurements. No benchmark results are pre-filled.
