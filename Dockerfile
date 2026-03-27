FROM pytorch/pytorch

RUN pip install torchvision torchaudio timm webdataset tensorboard pillow safetensors

# mount yoru datsets here
RUN mkdir /datasets

COPY train.py /datasets/train.py

ENTRYPOINT ["/bin/bash"]