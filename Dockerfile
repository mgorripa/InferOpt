# Override BASE_IMAGE with a CUDA/PyTorch development image matching your driver.
# The devel image includes compiler tools needed for some torch.compile paths.
ARG BASE_IMAGE=pytorch/pytorch:2.7.1-cuda12.6-cudnn9-devel
FROM ${BASE_IMAGE}
WORKDIR /workspace/InferOpt
COPY . .
RUN python -m pip install --no-cache-dir -e '.[llm,quant,plot,dev]'
ENTRYPOINT ["inferopt"]
CMD ["--help"]
