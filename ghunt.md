## install:
pip3 install pipx
pipx ensurepath
pipx install ghunt

Use ghunt to find the google account information of the target.
https://github.com/mxrch/ghunt_companion
Install companion on firefox. Then login with non personal account.
use `ghunt login` into terminal. Select companion option.

## GHunt produces an ERROR (container error because google changed some structure stuff)

fixed in github repo:
```bash
pipx uninstall ghunt
pipx install git+https://github.com/mxrch/ghunt
```