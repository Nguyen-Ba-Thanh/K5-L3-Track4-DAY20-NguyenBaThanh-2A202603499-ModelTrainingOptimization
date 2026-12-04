"""Day20 controlled training experiments for the Day18 court-quality classifier."""
import argparse
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import platform
import time
from zoneinfo import ZoneInfo

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from badminton.geometry import CORNERS, LINES, POINTS, WIDTH, LENGTH, WORLD, calibrate, project

SHAPE = (360, 640, 3)
GROUPS = {"train": range(101, 121), "val": range(201, 209), "test": range(301, 309)}
COUNTS = {"train": 48, "val": 36, "test": 36}
SEEDS = (0, 1, 2)
TECHNIQUES = {
    "base": "LR cố định 0,12, gradient descent và L2 = 0,015",
    "cosine": "Lịch LR cosine, giảm đến 10% LR ban đầu",
    "momentum": "Momentum 0,85",
    "l2": "Hệ số L2 tăng từ 0,015 lên 0,10",
}
THRESHOLDS = np.linspace(.05, .95, 91)
EPOCHS = 301


def write(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)+"\n", encoding="utf-8")


def generate(split):
    """Create independent camera groups followed by noisy observations within each group."""
    rows = []
    for group in GROUPS[split]:
        rng = np.random.default_rng(group)
        center, yaw = rng.uniform(275, 365), rng.uniform(-70, 70)
        near, far = rng.uniform(180, 263), rng.uniform(74, 146)
        for index in range(COUNTS[split]):
            corners = np.float32([[center+yaw-far, 63], [center+yaw+far, 73],
                                  [center+near, 322], [center-near, 305]])
            corners += rng.normal(0, 8, (4, 2)).astype(np.float32)
            truth = cv2.getPerspectiveTransform(CORNERS, corners)
            ids = rng.choice(len(WORLD), int(rng.integers(5, 31)), replace=False)
            pixels = project(truth, WORLD[ids])
            observed = pixels + rng.normal(0, rng.uniform(.1, 3.1), pixels.shape)
            observed[:, 0] += rng.uniform(0, 14 if index % 2 else 4)*((WORLD[ids, 1]-6.7)/6.7+.4)
            if index % 3 == 0:
                observed[-1] += rng.normal(0, 28, 2)
            row = dict(group=group, sample=index, observed=observed, truth=truth,
                       fit=None, x=None, label=0, error_m=None)
            try:
                fit = calibrate(WORLD[ids], observed, SHAPE, "synthetic")
            except (ValueError, cv2.error, np.linalg.LinAlgError):
                rows.append(row)
                continue
            points = np.float32([POINTS[name] for name, point in fit.observations.items() if point["inlier"]])
            area = cv2.contourArea(cv2.convexHull(points))
            error = project(fit.to_world, project(truth, WORLD))-WORLD
            rms = float(np.sqrt(np.mean(np.sum(error**2, axis=1))))
            row.update(fit=fit.to_image, error_m=rms, label=int(rms <= .20),
                       x=np.array([fit.error_px/np.hypot(*SHAPE[:2])*1000, len(points)/30,
                                   area/(WIDTH*LENGTH), len(points)/len(fit.observations)]))
            rows.append(row)
    return rows


def sigmoid(logits):
    return 1/(1+np.exp(-np.clip(logits, -50, 50)))


def metrics(labels, scores, threshold):
    actual = np.asarray(labels, bool)
    predicted = np.asarray(scores) >= threshold
    tp = int(np.sum(predicted & actual))
    fp = int(np.sum(predicted & ~actual))
    fn = int(np.sum(~predicted & actual))
    tn = len(labels)-tp-fp-fn
    return dict(f1=2*tp/max(1, 2*tp+fp+fn), precision=tp/max(1,tp+fp),
                recall=tp/max(1,tp+fn), accuracy=(tp+tn)/len(labels),
                tp=tp, fp=fp, fn=fn, tn=tn, samples=len(labels))


def predict(model, rows):
    return np.array([0.0 if row["x"] is None else float(sigmoid(
        ((row["x"]-model["mean"])/model["scale"])@model["weights"]+model["bias"])) for row in rows])


def train(kind, seed, train_rows, val_rows, runs):
    start = time.perf_counter()
    name = f"{kind}_s{seed}"
    out = runs/name
    out.mkdir()
    fit = [r for r in train_rows if r["x"] is not None]
    valid = [r for r in val_rows if r["x"] is not None]
    train_x = np.array([r["x"] for r in fit])
    mean, scale = train_x.mean(axis=0), train_x.std(axis=0)+1e-8
    x, y = (train_x-mean)/scale, np.array([r["label"] for r in fit])
    vx = (np.array([r["x"] for r in valid])-mean)/scale
    vy = np.array([r["label"] for r in valid])
    weights = np.random.default_rng(seed).normal(0, .10, x.shape[1])
    bias, velocity_bias = 0., 0.
    velocity = np.zeros_like(weights)
    beta = .85 if kind == "momentum" else 0.
    l2 = .10 if kind == "l2" else .015
    history = []
    for epoch in range(EPOCHS):
        lr = .12 if kind != "cosine" else .12*(.10+.90*(1+np.cos(np.pi*epoch/(EPOCHS-1)))/2)
        residual = sigmoid(x@weights+bias)-y
        velocity = beta*velocity+(1-beta)*(x.T@residual/len(y)+l2*weights)
        velocity_bias = beta*velocity_bias+(1-beta)*residual.mean()
        weights -= lr*velocity
        bias -= lr*velocity_bias
        logits, val_logits = x@weights+bias, vx@weights+bias
        train_loss = float(np.mean(np.logaddexp(0, logits)-y*logits))
        val_loss = float(np.mean(np.logaddexp(0, val_logits)-vy*val_logits))
        history.append((epoch+1, float(lr), train_loss, val_loss))
    model = dict(mean=mean.tolist(), scale=scale.tolist(), weights=weights.tolist(), bias=float(bias))
    scores = predict(model, val_rows)
    labels = [r["label"] for r in val_rows]
    curve = [dict(conf=float(t), **metrics(labels, scores, t)) for t in THRESHOLDS]
    # Precision breaks F1 ties because wrongly trusting a bad fit costs users more.
    chosen = max(curve, key=lambda m: (m["f1"], m["precision"], m["conf"]))
    selected = dict(chosen, split="val")
    model["threshold"] = chosen["conf"]
    write(out/"court_quality.json", model)
    write(out/"threshold.json", dict(chosen=chosen, default=dict(conf=.5, **metrics(labels,scores,.5)),
                                     split="val", rule="max F1, then precision, then confidence"))
    write(out/"eval_val.json", selected)
    with (out/"results.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("epoch", "lr", "train_bce", "val_bce"))
        writer.writerows(history)
    elapsed = time.perf_counter()-start
    write(out/"run.json", dict(args=dict(seed=seed, technique=kind, epochs=EPOCHS,
                                        initial_lr=.12, final_lr=history[-1][1], l2=l2, momentum=beta),
                              elapsed_s=elapsed, device="CPU"))
    return dict(name=name, seed=seed, kind=kind, elapsed_s=elapsed, **selected), history, scores, curve


def error_plot(rows, scores, cutoff, path):
    wrong = [(row, score) for row, score in zip(rows, scores) if (score >= cutoff) != bool(row["label"])]
    if not wrong:
        return 0
    fig, axes = plt.subplots(1, min(3,len(wrong)), figsize=(12,3), squeeze=False)
    for ax, (row, score) in zip(axes[0], wrong):
        for matrix, color in [(row["truth"], "seagreen"), (row["fit"], "goldenrod")]:
            if matrix is not None:
                for line in LINES:
                    points = project(matrix, line)
                    ax.plot(points[:,0], points[:,1], color=color, linewidth=.8)
        observed = row["observed"]
        ax.scatter(observed[:,0], observed[:,1], s=8, color="firebrick")
        ax.set(xlim=(0,640), ylim=(360,0), title=f'Group {row["group"]}/{row["sample"]} · y={row["label"]} · p={score:.3f}')
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return len(wrong)


def evaluate_suite(root):
    runs, figures = root/"runs", root/"figures"
    if runs.exists():
        raise SystemExit(f"{runs} already exists. Use a fresh directory for a new training run.")
    runs.mkdir(parents=True)
    figures.mkdir()
    training, validation = (generate(split) for split in ("train", "val"))
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for kind in TECHNIQUES:
        for seed in SEEDS:
            run, history, scores, curve = train(kind, seed, training, validation, runs)
            rows.append(run)
            print(f'{run["name"]}: F1={run["f1"]:.4f} P={run["precision"]:.4f}', flush=True)
            if seed == SEEDS[0]:
                epoch, lr, tloss, vloss = np.array(history).T
                axes[0].plot(epoch, vloss, label=kind)
                axes[1].plot(epoch, lr, label=kind)
                if kind == "base":
                    axes[0].plot(epoch, tloss, "--", label="base train")
                    error_plot(validation,scores,run["conf"],figures/"baseline_val_errors.png")
    axes[0].set(xlabel="Epoch", ylabel="Binary cross-entropy", title="Train and validation loss")
    axes[1].set(xlabel="Epoch", ylabel="Learning rate", title="Actual learning rate")
    for ax in axes:
        ax.legend()
    fig.tight_layout()
    fig.savefig(figures/"training_curves.png", dpi=140)
    plt.close(fig)

    # Compare every technique on the same three paired seeds, then pick on validation only.
    def mean_key(kind):
        subset = [r for r in rows if r["kind"] == kind]
        return tuple(float(np.mean([r[m] for r in subset])) for m in ("f1", "precision"))
    winner = max((kind for kind in TECHNIQUES if kind != "base"), key=mean_key)
    pick = max((r for r in rows if r["kind"] == winner), key=lambda r: (r["f1"],r["precision"],-r["seed"]))
    comparisons = {}
    for metric in ("f1", "precision"):
        baseline = {r["seed"]: r[metric] for r in rows if r["kind"] == "base"}
        technique = {r["seed"]: r[metric] for r in rows if r["kind"] == winner}
        differences = [technique[s]-baseline[s] for s in SEEDS]
        comparison = dict(metric=metric, seeds=list(SEEDS), diff=differences,
                          mean=float(np.mean(differences)), min_max=[min(differences),max(differences)])
        comparisons[metric] = comparison
        write(runs/f"compare_base_vs_{winner}_val_{metric}.json", comparison)
    model = json.loads((runs/pick["name"]/"court_quality.json").read_text(encoding="utf-8"))
    scores = predict(model, validation)
    labels = [r["label"] for r in validation]
    measured = [metrics(labels,scores,t) for t in THRESHOLDS]
    fig, ax = plt.subplots(figsize=(7, 4))
    for field in ("f1", "precision", "recall"):
        ax.plot(THRESHOLDS, [m[field] for m in measured], label=field)
    ax.axvline(pick["conf"], color="black", linestyle="--", label="selected on validation")
    ax.set(xlabel="Score threshold", ylabel="Metric", ylim=(0,1.03))
    ax.legend()
    fig.tight_layout()
    fig.savefig(runs/pick["name"]/"threshold.png", dpi=140)
    plt.close(fig)
    write(root/"summary_val.json", dict(runs=rows, comparisons=comparisons,
          optimum=pick, techniques=TECHNIQUES, camera_groups={s:list(g) for s,g in GROUPS.items()},
          split_counts={s:len(GROUPS[s])*COUNTS[s] for s in GROUPS},
          train_valid_fits=sum(r["x"] is not None for r in training),
          val_valid_fits=sum(r["x"] is not None for r in validation),
          versions=dict(python=platform.python_version(),numpy=np.__version__,opencv=cv2.__version__)))
    checksum = hashlib.sha256((runs/pick["name"]/"court_quality.json").read_bytes()).hexdigest()
    write(root/"selection.json", dict(run=pick["name"], threshold=pick["conf"], sha256=checksum))
    print(f'Chốt trên val: {pick["name"]}, threshold={pick["conf"]:.2f}')


def final_test(root):
    runs = root/"runs"
    selection = json.loads((root/"selection.json").read_text(encoding="utf-8"))
    out = runs/selection["run"]
    path = out/"court_quality.json"
    if hashlib.sha256(path.read_bytes()).hexdigest() != selection["sha256"]:
        raise SystemExit("Selected model changed after validation.")
    model = json.loads(path.read_text(encoding="utf-8"))
    threshold = selection["threshold"]
    if model["threshold"] != threshold:
        raise SystemExit("Selected threshold changed after validation.")
    log = runs/"TEST_LOG.txt"
    if log.exists() and (out/"eval_test.json").exists():
        print("Test already completed. Reusing recorded result.")
        return
    with log.open("x", encoding="utf-8") as stream:
        now = datetime.now(ZoneInfo("Asia/Ho_Chi_Minh")).strftime("%Y-%m-%d %H:%M:%S")
        stream.write(f'{now}\t{out.name}\tthreshold={threshold!r}\n')
    rows = generate("test")
    scores = predict(model, rows)
    labels = [r["label"] for r in rows]
    result = dict(run=out.name, split="test", threshold=threshold, **metrics(labels,scores,threshold))
    result["errors"] = error_plot(rows,scores,threshold,root/"figures"/"final_test_errors.png")
    write(out/"eval_test.json", result)
    with (out/"test_predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("group","sample","label","score","prediction","rms_error_m"))
        writer.writerows((r["group"],r["sample"],r["label"],float(s),int(s>=threshold),r["error_m"])
                         for r,s in zip(rows,scores))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("val", "test"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.stage == "val":
        evaluate_suite(args.output)
    else:
        final_test(args.output)
