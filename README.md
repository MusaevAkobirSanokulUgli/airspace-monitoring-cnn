# Airspace Monitoring with a Lightweight CNN

A fixed camera watches simulated airspace, a compact CNN separates aircraft, cooperative drones and birds, and a decision gate determines whether a helper drone may be sent.

[![Demo](media/demo.gif)](https://cdn.jsdelivr.net/gh/MusaevAkobirSanokulUgli/airspace-monitoring-cnn@main/18_Airspace_Monitoring_Assistance/videos/airspace_monitor.mp4)

**[Watch the full video](https://cdn.jsdelivr.net/gh/MusaevAkobirSanokulUgli/airspace-monitoring-cnn@main/18_Airspace_Monitoring_Assistance/videos/airspace_monitor.mp4)**

![Isaac Sim](https://img.shields.io/badge/Isaac_Sim-4.5-76B900) ![Python](https://img.shields.io/badge/Python-3-3776AB) ![Validation](https://img.shields.io/badge/validation-simulation-555)

## The problem

A classifier alone is not a monitoring system. Alerts should survive single-frame noise, detector misses must be counted, and any physical response needs permission. All three are part of this pipeline.

## How it works

```mermaid
flowchart LR
    S0["Isaac render"] --> S1
    S1["Background subtraction"] --> S2
    S2["Silhouette crop"] --> S3
    S3["CNN classifier"] --> S4
    S4["Temporal confirmation"] --> S5
    S5["Assistance gate"]
```

## Engineering highlights

- **Synthetic data pipeline.** Training images are rendered from procedural shapes and split into train, validation and held-out sets.
- **Compact model.** Two convolution layers and a 64-unit dense layer.
- **End-to-end accounting.** Objects the detector misses count as errors, not just misclassified crops.
- **Safety gate.** Assistance requires a confirmed track, operator approval, cooperative consent and a target speed of at most 2 m/s.

## Results

| Metric | Result |
|---|---|
| End-to-end, held-out | 241 / 270 (89.3%) |
| Classifier on detected crops | 241 / 262 (92.0%) |
| Held-out detector misses | 8 |
| First alert, 20 and 50 m/s traffic | 0.2 s |
| False alert frames, bird / empty scene | 0 / 0 |
| Cooperative assistance demo | 1 / 1 |

All figures come from the logs in the `results` folder.

## Scope and limitations

Shapes are synthetic, the background is static, and held-out samples use new poses of the same shape families. Fast traffic is kinematic, with no aerodynamic model. No real aircraft or bird imagery was used, and the system does not pursue fast aircraft.

## Running it

Requires Ubuntu 22.04, an NVIDIA RTX GPU, Isaac Sim 4.5 standalone, the matching NVIDIA 4.5 asset pack and FFmpeg. Isaac Lab 2.0.2 is fetched and pinned by the setup script. Developed on an RTX A6000.

```bash
export ISAAC_SIM_ROOT=/path/to/isaac-sim-standalone-4.5.0-linux-x86_64
export ISAAC_ASSETS=/path/to/Assets/Isaac/4.5

bash tools/check_environment.sh
bash tools/setup_runtime.sh
python3 tools/prepare_models.py
python3 tools/relocate_scenes.py --asset-root "$ISAAC_ASSETS"

cd 18_Airspace_Monitoring_Assistance
bash RUN_DEMO.sh      # recorded demo
bash EVALUATE.sh      # evaluation run
bash TRAIN_PIPELINE.sh  # rebuild data and retrain
```

Runs overwrite the files in `results/` and `videos/`, so work on a copy if you want to keep the published evidence.

## Repository guide

| Path | Contents |
|---|---|
| `18_Airspace_Monitoring_Assistance/code/src/airspace.py` | Scene, detection, alerts, assistance gate |
| `18_Airspace_Monitoring_Assistance/code/src/perception.py` | CNN and inference |
| `18_Airspace_Monitoring_Assistance/code/src/evaluate_cnn.py` | Frozen-model evaluation |
| `18_Airspace_Monitoring_Assistance/models/silhouette_cnn.pt` | Trained classifier |
| `18_Airspace_Monitoring_Assistance/results/` | Metrics and confusion matrices |

## Third-party components

NVIDIA robot assets are not redistributed; they load from your own Isaac Sim asset pack.

## Author

**Akobir Musaev**, Physical AI and robotics developer. [More projects on GitHub](https://github.com/MusaevAkobirSanokulUgli)
