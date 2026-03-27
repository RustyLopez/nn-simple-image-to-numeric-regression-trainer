FROM pytorch/pytorch

RUN pip install torchvision torchaudio timm webdataset tensorboard pillow safetensors

# mount yoru datsets here
RUN mkdir /datasets

COPY train.py /datasets/train.py

COPY infer.py /datasets/infer.py

ENTRYPOINT ["/bin/bash"]