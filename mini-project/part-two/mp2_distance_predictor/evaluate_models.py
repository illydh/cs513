"""Evaluate the saved lane and distance models without CARLA or YOLO."""

import argparse
import ast
from pathlib import Path

import numpy as np
import pandas as pd
from keras.models import load_model


MODEL_DIR = Path(__file__).resolve().parent
VALIDATION_SPLIT = 0.3


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path,
        default=MODEL_DIR.parent / "dataset" / "annotations.csv",
        help="Labeled CSV (default: dataset/annotations.csv).",
    )
    parser.add_argument(
        "--lane-model", type=Path, default=MODEL_DIR / "in_lane_model.h5",
        help="Saved lane model (default: mp2_distance_predictor/in_lane_model.h5).",
    )
    parser.add_argument(
        "--distance-model", type=Path, default=MODEL_DIR / "distance_model.h5",
        help="Saved distance model (default: mp2_distance_predictor/distance_model.h5).",
    )
    parser.add_argument(
        "--all-data", action="store_true",
        help="Evaluate all eligible rows, including training rows, instead of the last 30%%.",
    )
    return parser.parse_args()


def evaluation_rows(X, y, all_data=False):
    # Keras takes validation rows from the end, before shuffling training rows.
    start = 0 if all_data else int(len(X) * (1.0 - VALIDATION_SPLIT))
    if len(X) == start:
        raise ValueError("No eligible rows to evaluate.")
    return X[start:], y[start:]


def predict(model_path, X):
    # Use plain load_model, as the simulator does, to also check load compatibility.
    values = np.asarray(load_model(model_path).predict(X, verbose=0)).reshape(-1)
    if len(values) != len(X) or not np.isfinite(values).all():
        raise ValueError(f"{model_path} must produce one finite value per bounding box.")
    return values


def percentage(numerator, denominator):
    return f"{100 * numerator / denominator:.2f}%" if denominator else "n/a"


def report_lane(y_true, probabilities):
    # Match InLanePredictor: exactly 0.5 is classified as out of lane.
    y_pred = probabilities > 0.5
    print(f"\nLane classifier: {len(y_true)} boxes (in-lane score > 0.5)")
    print(f"{'Class':<14} {'Precision':>10} {'Recall':>10} {'Actual count':>14}")
    for value, label in [(True, "In lane"), (False, "Out of lane")]:
        actual = y_true == value
        predicted = y_pred == value
        correct = np.count_nonzero(actual & predicted)
        precision = percentage(correct, np.count_nonzero(predicted))
        recall = percentage(correct, np.count_nonzero(actual))
        print(f"{label:<14} {precision:>10} {recall:>10} {np.count_nonzero(actual):>14}")
    print(f"Accuracy: {percentage(np.count_nonzero(y_true == y_pred), len(y_true))}")
    print(f"Missed in-lane cars: {np.count_nonzero(y_true & ~y_pred)}")
    print(f"Out-of-lane cars called in-lane: {np.count_nonzero(~y_true & y_pred)}")
    print("n/a means the metric has a zero denominator.")


def report_distance(y_true, y_pred, label):
    print(f"\n{label}: {len(y_true)} boxes")
    if len(y_true) == 0:
        print("No examples in this range.")
        return
    error = y_pred - y_true
    absolute_error = np.abs(error)
    print(f"MAE (mean absolute error): {absolute_error.mean():.3f} m")
    print(f"RMSE (root mean squared error): {np.sqrt(np.mean(error ** 2)):.3f} m")
    print(f"95th-percentile absolute error: {np.percentile(absolute_error, 95):.3f} m")
    print(f"Maximum absolute error: {absolute_error.max():.3f} m")
    print(f"Largest overestimate: {max(0.0, error.max()):.3f} m")


def main():
    args = parse_args()
    # Match the training scripts' filtering and preserve the original row order.
    df = pd.read_csv(args.data).dropna()
    X = np.array([ast.literal_eval(bbox)[0] for bbox in df["bbox"]], dtype=np.float32)
    distances = df["distance"].to_numpy(dtype=np.float64)
    in_lane = np.isfinite(distances)

    lane_X, lane_y = evaluation_rows(X, in_lane, args.all_data)
    # The distance script filters out-of-lane rows BEFORE taking its validation split.
    distance_X, distance_y = evaluation_rows(X[in_lane], distances[in_lane], args.all_data)

    if args.all_data:
        print("Evaluating all eligible rows, including any training rows.")
    else:
        print("Evaluating the last 30% of eligible rows for each model.")
        print("Matches the current training validation splits; not an independent test set.")
    print("Missing detections are excluded. Distance errors use ground-truth in-lane rows.")

    report_lane(lane_y, predict(args.lane_model, lane_X))
    distance_pred = predict(args.distance_model, distance_X)
    report_distance(distance_y, distance_pred, "Distance regressor (all in-lane distances)")
    close = distance_y < 10
    report_distance(distance_y[close], distance_pred[close], "Distance regressor (true distance < 10 m)")


if __name__ == "__main__":
    main()
