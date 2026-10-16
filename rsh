#!/usr/bin/env bash
# Run a command on rowdy over one shared, multiplexed SSH connection (avoids opening a new
# connection per call, which the login node may throttle).   ./rsh 'squeue -u gopal21'
exec ssh -o BatchMode=yes -o LogLevel=ERROR -o ConnectTimeout=20 -o ServerAliveInterval=30 \
  -o ControlMaster=auto -o ControlPath="$HOME/.ssh/cm-%r@%h:%p" -o ControlPersist=15m rowdy "$@"
