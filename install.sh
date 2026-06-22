sudo apt update && sudo apt install -y gcc python3-dev pipx pkg-config libcairo2-dev
pipx ensurepath

python3 -m venv .venv
source .venv/bin/activate
pip install uv
uv pip install -r requirements.txt

pipx install maigret ghunt

#if fails reopen terminal (cause of pipx ensurepath)