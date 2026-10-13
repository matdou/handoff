#!/bin/bash
# Interactive 1-GPU shell for debugging (2h). Run on the login node from the repo root.
source infra/env.sh
exec srun --gres=gpu:A6000:1 -c 8 --mem=64G -t 02:00:00 --pty bash -l
