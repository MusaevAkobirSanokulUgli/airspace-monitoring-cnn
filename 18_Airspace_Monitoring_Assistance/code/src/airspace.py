"""Rendered airspace warning benchmark with learned crop classification.

Targets are declared kinematic synthetic traffic, not aerodynamic flight models.
No pursuit/interception. Assistance needs consent and a reachable speed envelope.
"""

from pathlib import Path
import argparse, json, os, sys, time

ROOT = Path(__file__).resolve().parents[2]
p = argparse.ArgumentParser()
p.add_argument("--record", action="store_true")
p.add_argument("--mode", choices=["train", "replay"], default="replay")
p.add_argument("--seed", type=int, default=1815)
a = p.parse_args()
sys.argv = [sys.argv[0]]
from isaacsim import SimulationApp

app = SimulationApp(
    {
        "headless": True,
        "width": 960,
        "height": 600,
        "anti_aliasing": 0,
        "extra_args": ["--/app/asyncRendering=false"],
    }
)
import numpy as np, cv2, torch
from pxr import UsdGeom, UsdLux, Gf
from isaacsim.core.api import World
from isaacsim.sensors.camera import Camera
from vision import look_at
from media import panel, Recorder
import omni.usd, carb

ASSETS = os.environ.get("ISAAC_ASSETS", "/opt/isaacsim_assets/Assets/Isaac/4.5")
for key in ["default", "cloud"]:
    carb.settings.get_settings().set("/persistent/isaac/asset_root/" + key, ASSETS)

torch.set_num_threads(4)
torch.manual_seed(a.seed)
LABELS = ["aircraft", "cooperative_drone", "bird"]


from perception import Classifier, detect, assistance


def run():
    rng = np.random.default_rng(a.seed)
    world = World(physics_dt=0.02, rendering_dt=0.02)
    stage = world.stage
    world.scene.add_default_ground_plane()
    light = UsdLux.DomeLight.Define(stage, "/World/Daylight")
    light.CreateIntensityAttr(1600.0)

    def box(path, pos, scale, color):
        g = UsdGeom.Cube.Define(stage, path)
        g.CreateSizeAttr(1.0)
        x = UsdGeom.Xformable(g)
        x.AddTranslateOp().Set(Gf.Vec3d(*pos))
        x.AddScaleOp().Set(Gf.Vec3f(*scale))
        g.CreateDisplayColorAttr([Gf.Vec3f(*color)])
        return g

    box("/World/Runway", [0, 0, 0.01], [100, 8, 0.02], [0.15, 0.17, 0.19])
    for x in range(-40, 41, 10):
        box(
            "/World/Stripe" + str(x).replace("-", "m"),
            [x, 0, 0.025],
            [4, 0.3, 0.02],
            [0.8, 0.8, 0.8],
        )
    roots = []
    for i, label in enumerate(LABELS):
        path = "/World/" + label
        root = UsdGeom.Xform.Define(stage, path)
        xf = UsdGeom.Xformable(root)
        pos = xf.AddTranslateOp()
        rot = xf.AddRotateXYZOp()
        scale = xf.AddScaleOp()
        roots.append((root, pos, rot, scale))
        c = [0.3, 0.36, 0.43]
        if i == 0:
            box(path + "/Fuselage", [0, 0, 0], [5, 0.6, 0.6], c)
            box(path + "/Wing", [0, 0, 0], [1.1, 5.5, 0.12], c)
            box(path + "/Tail", [-2, 0, 0.2], [0.7, 2, 0.12], c)
            box(path + "/Fin", [-2, 0, 0.65], [0.8, 0.12, 1.1], c)
        elif i == 1:
            box(path + "/Body", [0, 0, 0], [1.1, 0.8, 0.35], c)
            for j, (x, y) in enumerate([(-1, -1), (-1, 1), (1, -1), (1, 1)]):
                arm = box(
                    path + "/Arm" + str(j), [x * 0.5, y * 0.5, 0], [1.45, 0.12, 0.12], c
                )
                UsdGeom.Xformable(arm).AddRotateZOp().Set(
                    float(np.degrees(np.arctan2(y, x)))
                )
                g = UsdGeom.Cylinder.Define(stage, path + "/Rotor" + str(j))
                g.CreateRadiusAttr(0.55)
                g.CreateHeightAttr(0.06)
                UsdGeom.Xformable(g).AddTranslateOp().Set(Gf.Vec3d(x, y, 0.1))
                g.CreateDisplayColorAttr([Gf.Vec3f(*c)])
        else:
            box(path + "/Body", [0, 0, 0], [0.9, 0.3, 0.3], c)
            for j, y in enumerate([-0.8, 0.8]):
                g = box(path + "/Wing" + str(j), [0, y, 0.1], [0.5, 1.4, 0.08], c)
                UsdGeom.Xformable(g).AddRotateXOp().Set(15 if y > 0 else -15)
        root.MakeInvisible()
    cam = Camera("/World/Monitor", resolution=(640, 480), frequency=50)
    look_at(cam, [0, -55, 25], [0, 0, 20])
    world.reset()
    cam.initialize()
    cam.set_focal_length(22)
    cam.set_horizontal_aperture(20.955)

    def render(n=3):
        for _ in range(n):
            world.step(render=True)
        image = cam.get_rgba()
        if image.ndim != 3:
            raise RuntimeError("Camera did not produce an RGB frame")
        return image[:, :, :3].copy()

    render(12)
    background = render(6)
    cv2.imwrite(
        str(ROOT / "data/background.png"), cv2.cvtColor(background, cv2.COLOR_RGB2BGR)
    )
    if a.mode == "train":
        samples = []
        labels = []
        splits = []
        misses = []
        for split, count in [("train", 240), ("validation", 60), ("heldout", 90)]:
            for cls, (root, pos, rot, scale) in enumerate(roots):
                root.MakeVisible()
                for k in range(count):
                    pos.Set(
                        Gf.Vec3d(
                            float(rng.uniform(-13, 13)),
                            float(rng.uniform(-4, 12)),
                            float(rng.uniform(16, 30)),
                        )
                    )
                    rot.Set(
                        Gf.Vec3f(
                            float(rng.uniform(-12, 12)),
                            float(rng.uniform(-8, 8)),
                            float(rng.uniform(-65, 65)),
                        )
                    )
                    v = float(rng.uniform(0.8, 1.4))
                    scale.Set(Gf.Vec3f(v, v, v))
                    rgb = render()
                    d = detect(rgb, background)
                    if d is None:
                        misses.append({"split": split, "class": cls, "sample": k})
                        continue
                    samples.append(d[1])
                    labels.append(cls)
                    splits.append(split)
                    if k == 0:
                        cv2.imwrite(
                            str(
                                ROOT
                                / "documentation/images"
                                / f"{split}_{LABELS[cls]}.png"
                            ),
                            cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                        )
                root.MakeInvisible()
                render()
            print("DATASET", split, len(samples), flush=True)
        X = np.asarray(samples)
        Y = np.asarray(labels)
        S = np.asarray(splits)
        np.savez_compressed(
            ROOT / "data/rendered_crops.npz", images=X, labels=Y, split=S
        )
        net = Classifier()
        optimizer = torch.optim.Adam(net.parameters(), lr=0.001)
        xt = torch.tensor(X[S == "train"])[:, None]
        yt = torch.tensor(Y[S == "train"])
        history = []
        for epoch in range(35):
            order = torch.randperm(len(xt))
            losses = []
            for idx in order.split(32):
                optimizer.zero_grad()
                loss = torch.nn.functional.cross_entropy(net(xt[idx]), yt[idx])
                loss.backward()
                optimizer.step()
                losses.append(float(loss))
            history.append(float(np.mean(losses)))
        net.eval()
        torch.save(net.state_dict(), ROOT / "models/silhouette_cnn.pt")
        metrics = {}
        with torch.no_grad():
            for split in ["train", "validation", "heldout"]:
                pred = net(torch.tensor(X[S == split])[:, None]).argmax(1).numpy()
                truth = Y[S == split]
                conf = np.zeros((3, 3), int)
                for x, y in zip(truth, pred):
                    conf[x, y] += 1
                metrics[split] = {
                    "count": len(truth),
                    "accuracy": float((pred == truth).mean()),
                    "confusion": conf.tolist(),
                }
        (ROOT / "results/dataset_metrics.json").write_text(
            json.dumps(
                {
                    "dataset": metrics,
                    "render_detection_misses": misses,
                    "loss": history,
                    "seed": a.seed,
                },
                indent=2,
            )
            + "\n"
        )
    else:
        prior = json.loads((ROOT / "results/dataset_metrics.json").read_text())
        metrics = prior["dataset"]
        misses = prior["render_detection_misses"]
        history = prior["loss"]
        net = Classifier()
        net.load_state_dict(
            torch.load(
                ROOT / "models/silhouette_cnn.pt", map_location="cpu", weights_only=True
            )
        )
        net.eval()
    writer = Recorder(ROOT / "videos/airspace_monitor.mp4", 10) if a.record else None
    scenarios = []
    for cls, speed, approved, consent in [
        (0, 20, False, False),
        (0, 50, True, True),
        (1, 1.2, True, True),
        (2, 8, False, False),
        (-1, 0, False, False),
    ]:
        for r, _, _, _ in roots:
            r.MakeInvisible()
        if cls >= 0:
            root, pos, rot, scale = roots[cls]
            root.MakeVisible()
            rot.Set(Gf.Vec3f(0, 0, 0))
            scale.Set(Gf.Vec3f(1, 1, 1))
        frames = []
        confirmed = 0
        candidate_label = None
        last_center = None
        velocity = np.zeros(2)
        start_time = world.current_time
        for i in range(100):
            t = i * 0.1
            if cls >= 0:
                x = -20 + speed * t if speed >= 8 else -4 + speed * t
                pos.Set(Gf.Vec3d(float(x), 0, 22))
            rgb = render(5)
            d = detect(rgb, background)
            alert = False
            label = "no target"
            confidence = 0.0
            if d:
                with torch.no_grad():
                    prob = torch.softmax(net(torch.tensor(d[1])[None, None]), 1)[
                        0
                    ].numpy()
                label = LABELS[int(prob.argmax())]
                confidence = float(prob.max())
                confirmed = (
                    (confirmed + 1 if label == candidate_label else 1)
                    if confidence > 0.65
                    else 0
                )
                candidate_label = label
                if last_center is not None:
                    velocity = 0.7 * velocity + 0.3 * (d[2] - last_center) / 0.1
                last_center = d[2]
                alert = confirmed >= 3 and label != "bird"
                x, y, w, h = d[0]
                cv2.rectangle(rgb, (x, y), (x + w, y + h), (20, 220, 100), 2)
            else:
                confirmed = 0
                candidate_label = None
                last_center = None
            eligible, reason = assistance(approved, consent, speed, alert)
            row = {
                "time_s": t,
                "detected": d is not None,
                "class": label,
                "confidence": confidence,
                "alert": alert,
                "image_velocity_px_s": velocity.tolist(),
                "assistance_eligible": eligible,
                "assistance_reason": reason,
            }
            frames.append(row)
            if writer:
                writer.write(
                    panel(
                        rgb,
                        None,
                        "18 / AIRSPACE WARNING + ASSISTANCE GATE",
                        [
                            f"Traffic: {'empty' if cls < 0 else LABELS[cls]}",
                            f"Scripted speed: {speed} m/s",
                            f"CV class: {label}",
                            f"Confidence: {confidence:.2f}",
                            f"Confirmed alert: {alert}",
                            f"Assistance eligible: {eligible}",
                            "Targets: kinematic test traffic",
                            "No aerodynamic speed claim",
                        ],
                        t,
                        caption=reason,
                    )
                )
        scenarios.append(
            {
                "target": None if cls < 0 else LABELS[cls],
                "scripted_speed_m_s": speed,
                "operator_approved": approved,
                "cooperative_consent": consent,
                "first_alert_s": next(
                    (r["time_s"] for r in frames if r["alert"]), None
                ),
                "alert_frames": sum(r["alert"] for r in frames),
                "trace": frames,
            }
        )
    if writer:
        writer.close()
    result = {
        "seed": a.seed,
        "dataset": metrics,
        "render_detection_misses": misses,
        "loss": history,
        "classes": LABELS,
        "scenarios": scenarios,
        "limitations": [
            "procedural shapes, fixed background, simulated camera only",
            "split uses new poses of same CAD families, not novel real objects",
            "speed is exogenous target trajectory; no fixed-wing dynamics",
            "assistance gate demonstrates authorization and envelope checks, not high-speed pursuit",
        ],
    }
    (ROOT / "results/airspace.json").write_text(json.dumps(result, indent=2) + "\n")
    stage.GetRootLayer().Export(str(ROOT / "isaac_sim/scenes/scene.usda"))
    cam.pause()
    print("AIRSPACE_RESULT", metrics, flush=True)


try:
    run()
except BaseException:
    import traceback

    traceback.print_exc()
    raise
finally:
    (ROOT / "results/exit_status.json").write_text(
        json.dumps({"exit_code": 1 if sys.exc_info()[0] else 0})
    )
    app.close()
