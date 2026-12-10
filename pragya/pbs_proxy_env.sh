#!/usr/bin/env bash
# Source inside a PBS job when WANDB_MODE=online (sets http(s)_proxy only).
# Proxy *auth* is tied to the node IP that logged into proxy.cgi — compute
# nodes usually are NOT covered by a login-node `iitd-proxy on` session.
# Prefer: train with WANDB_MODE=offline, then `bash pragya/wandb_sync.sh`.

if [[ -x "$HOME/bin/iitd-proxy" ]]; then
  eval "$("$HOME/bin/iitd-proxy" env)"
elif [[ -x "$HOME/iitd_proxy/iitd-proxy" ]]; then
  eval "$("$HOME/iitd_proxy/iitd-proxy" env)"
else
  export http_proxy=http://proxy61.iitd.ernet.in:3128
  export https_proxy=http://proxy61.iitd.ernet.in:3128
  export HTTP_PROXY="$http_proxy"
  export HTTPS_PROXY="$https_proxy"
  export no_proxy=localhost,127.0.0.1,.iitd.ac.in,.iitd.ernet.in
  export NO_PROXY="$no_proxy"
fi
