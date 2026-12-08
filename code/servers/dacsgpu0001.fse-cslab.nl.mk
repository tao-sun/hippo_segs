# servers/dacsgpu0001.fse-cslab.nl.mk - ssh host dacsgpu0001.fse-cslab.nl
REMOTE   = /home/p70101128/hippo_segs
MODE     = slurm
SBATCH   = --partition=gpu_h100 --gpus=1 --time=04:00:00
