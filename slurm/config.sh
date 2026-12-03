#!/bin/bash
# Site settings for the Gate 2 Slurm scripts. Override any of them in the environment before submitting.
#   CGB_BASE        repository checkout on the cluster (code and logs)
#   CGB_SCRATCH     large working storage (data, model caches, run roots)
#   CGB_SIF         Apptainer or Singularity image with the Python environment (see environment/Containerfile)
#   SL_PARTITION    Slurm partition for every job
#   GPU_CONSTRAINT  Slurm constraint that selects GPUs with at least 80 GB of memory (required by submit_gate2.sh)

export CGB_BASE="${CGB_BASE:-$(pwd)}"
export CGB_GROUP_ROOT="${CGB_GROUP_ROOT:-$CGB_BASE}"
export CGB_SCRATCH="${CGB_SCRATCH:-$CGB_BASE/scratch}"
export CGB_DATA="${CGB_DATA:-$CGB_SCRATCH/data}"
export CGB_SIF="${CGB_SIF:-$CGB_BASE/containers/cellgemma-brain.sif}"
export CGB_HF_HOME="${CGB_HF_HOME:-$CGB_SCRATCH/cache/huggingface}"
export SL_PARTITION="${SL_PARTITION:-gpu}"
