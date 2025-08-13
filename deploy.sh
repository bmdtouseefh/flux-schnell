cd /opt/dlami/nvme/
mkdir /opt/dlami/nvme/flux
cd flux/
uv init .
export HF_HOME="/opt/dlami/nvme/hf"
source .venv/bin/activate 
uv add diffusers transformers accelerate protobuf  sentencepiece
python3 main.py