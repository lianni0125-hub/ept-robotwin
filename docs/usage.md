# Running the cup agent

## Offline checks

Use Python 3.12 from this directory. In a fresh environment run

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python -m cup.evaluate --help
```

## Simulation

Use a separate Linux environment with RoboTwin 2.0, its assets, rendering support and scripts/eval_policy_xpolicylab.py installed. Keep its compatible OpenCV build. The offline requirements describe local checks only. Use one process per policy. The output directory must be new.

```sh
python -m cup.evaluate --robotwin /path/to/RoboTwin --environment demo_clean --policy clean --seeds seeds/clean.json --out outputs/clean
python -m cup.evaluate --robotwin /path/to/RoboTwin --environment demo_randomized --policy randomized --seeds seeds/randomized.json --out outputs/randomized
```

To evaluate the clean controller under disturbances, change only the policy to clean and use a new output directory. The two seed lists contain evaluation IDs only. Never use them to train or select parameters. Only complete runs with one result for every requested ID are comparable. An unexpected execution error records a failed episode and stops the run. Inspect the error before continuing.

## Scope

The frozen data are sufficient for policy construction. cup.training provides paired candidate selection, condition learning and visual search with caller-supplied feedback. cup.solver uses optional BoTorch dependencies from requirements-training.txt. This snapshot does not reconstruct the complete historical training sequence from demonstrations.

The historical clean result followed iterative evaluation on the same instances. The disturbance extension followed a separate diagnostic pass. The two policies have distinct evaluation histories. The current source repairs initial-pose handling for direct grasps. Historical scores belong to the archived builds. Simulation parity of this distribution remains unverified.
