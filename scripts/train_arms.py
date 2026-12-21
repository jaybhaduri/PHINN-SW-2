"""Train arms A1-A7 for one seed on training material only. Usage: train_arms.py SEED [STEPS] [THREADS]
Writes outputs/models/{arm}_seed{SEED}.pkl and outputs/models/train_seed{SEED}.json."""
import json
import pickle
import sys
import time

import numpy as np
import torch

from phinn2 import arms, physics

seed = int(sys.argv[1]); steps = int(sys.argv[2]) if len(sys.argv) > 2 else arms.STEPS
torch.set_num_threads(int(sys.argv[3]) if len(sys.argv) > 3 else 2)
mat = arms.Material()
omni = physics.load_omni()
out = {}
import pathlib
pathlib.Path("outputs/models").mkdir(parents=True, exist_ok=True)
for key in arms.ARMS:
    t = time.time()
    print(f"[seed {seed}] {key}", flush=True)
    f = arms.train(key, seed, mat, steps=steps, omni=omni, log=lambda m: print(f"[seed {seed} {key}] {m}", flush=True))
    pickle.dump(f, open(f"outputs/models/{key}_seed{seed}.pkl", "wb"))
    out[key] = dict(seconds=time.time() - t, final_loss=float(np.mean(f.losses[-200:])), steps=steps,
                    n_dropped_no_drivers=getattr(f, "n_dropped_no_drivers", 0))
    json.dump(out, open(f"outputs/models/train_seed{seed}.json", "w"), indent=1)
print("done", flush=True)
