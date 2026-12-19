import json
from glob import glob
from munch import Munch
from trainer.trainer_tf import main

configs = sorted(glob("configs/synthetic_train_configs/*.json"))

for config in configs:
    print(f"\n===== STARTING {config} =====", flush=True)
    with open(config) as f:
        params = json.load(f)
    main(Munch(params))
    print(f"===== COMPLETED {config} =====", flush=True)
