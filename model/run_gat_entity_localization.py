"""Train and evaluate LineRCA from a generated pandapower CSV.

The pipeline builds temporal windows, estimates the DyNOTEARS graph, trains
CPE/RCE/AEF, localizes cause entities, and computes ranking metrics.
"""
from __future__ import annotations

import argparse
import copy
import json
import logging
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from data.dataprocess import CAUSES
from metrics.ranking import localization_metrics
from model.data import load_data
from model.dynotears import fit_dynotears
from model.gat import LineRCA
from model.localization import (
    build_candidate_schema,
    combine_type_and_entity_scores,
    encode_entity_labels,
    extract_true_entities,
    fit_entity_localizers,
)
from model.preprocessing import build_localization_features


ROOT = Path(__file__).resolve().parents[1]
DATA_FILES = {
    "technical": "technical_line_loss.csv",
    "non_technical": "non_technical_line_loss.csv",
    "mixed": "mixed_line_loss.csv",
}
ARCHITECTURE = "{layers}GAT+DyNOTEARS+CPE+{rce}-RCE+AEF"


def parse_args() -> argparse.Namespace:
    """Define command-line arguments; defaults match the reported setup."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATA_FILES, default="mixed")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=ROOT / "data" / "simulated_pandapower_v2",
    )
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--min-epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--window", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument(
        "--rce-method", "--icd-method", dest="rce_method",
        choices=("dm_bocd", "bocd", "mad"), default="dm_bocd",
        help="RCE detector: robust DM-BOCD (default), standard BOCPD, or MAD.",
    )
    parser.add_argument(
        "--ablation",
        choices=("full", "no_dynotears", "no_gat", "no_rce", "no_icd", "no_aef", "no_ceaf"),
        default="full",
        help="Single-component ablation; legacy no_icd/no_ceaf aliases remain supported.",
    )
    parser.add_argument("--dynotears-steps", type=int, default=120)
    parser.add_argument(
        "--dynotears-quantile", type=float, default=0.85,
        help="DyNOTEARS edge-strength quantile used to sparsify the learned graph",
    )
    parser.add_argument(
        "--rce-run-length", "--icd-run-length", dest="rce_run_length", type=float, default=50.0,
        help="Expected Dm-BOCD run length; the constant hazard is its reciprocal",
    )
    parser.add_argument("--entity-trees", type=int, default=400)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def causes_for(dataset: str) -> list[str]:
    """Select six technical, six non-technical, or all twelve causes."""
    if dataset == "technical":
        return CAUSES[:6]
    if dataset == "non_technical":
        return CAUSES[6:]
    return CAUSES


def make_logger(path: Path) -> logging.Logger:
    """Write epoch-level messages to both the log file and console."""
    path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("line_rca_gat")
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    for handler in (logging.FileHandler(path, encoding="utf-8"), logging.StreamHandler()):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


@torch.no_grad()
def predict(model, loader, adjacency, device, ablation="full"):
    """Return cause scores, two branch weights, and dataset row indices."""
    model.eval()
    score_batches, weight_batches, row_batches = [], [], []
    for node_features, consistency, _, row_indices in loader:
        output = model(
            node_features.to(device), consistency.to(device), adjacency, ablation
        )
        score_batches.append(torch.sigmoid(output["logits"]).cpu().numpy())
        weight_batches.append(output["weights"].cpu().numpy())
        row_batches.append(row_indices.numpy())
    return (
        np.concatenate(score_batches),
        np.concatenate(weight_batches),
        np.concatenate(row_batches),
    )


def train_type_model(model, bundle, adjacency, active_indices, args, device, logger):
    """Train cause-type scoring with validation-loss early stopping.

    The objective is fused-output BCE plus branch-level auxiliary BCE terms.
    """
    # Compute class weights from training labels only.
    positives = torch.zeros(len(active_indices))
    sample_count = 0
    for _, _, labels, _ in bundle.loaders["train"]:
        positives += labels[:, active_indices].sum(axis=0)
        sample_count += len(labels)
    positive_weight = ((sample_count - positives) / positives.clamp_min(1)).clamp_max(20)
    loss_function = torch.nn.BCEWithLogitsLoss(pos_weight=positive_weight.to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    stale_epochs = 0
    final_epoch = 0
    for epoch in range(1, args.epochs + 1):
        final_epoch = epoch
        model.train()
        total_loss = 0.0
        for node_features, consistency, labels, _ in bundle.loaders["train"]:
            node_features = node_features.to(device)
            consistency = consistency.to(device)
            labels = labels[:, active_indices].to(device)
            optimizer.zero_grad()
            output = model(node_features, consistency, adjacency, args.ablation)
            loss = loss_function(output["logits"], labels)
            auxiliary_branches = [] if args.ablation == "no_gat" else ["cpe"]
            if args.ablation not in {"no_rce", "no_icd"}:
                auxiliary_branches.append("rce")
            loss += 0.2 * sum(
                loss_function(output[branch], labels) for branch in auxiliary_branches
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total_loss += loss.item() * len(labels)

        # Validation evaluates fused logits without gradient updates.
        model.eval()
        validation_loss = 0.0
        validation_count = 0
        with torch.no_grad():
            for node_features, consistency, labels, _ in bundle.loaders["validation"]:
                labels = labels[:, active_indices].to(device)
                logits = model(
                    node_features.to(device), consistency.to(device), adjacency,
                    args.ablation,
                )["logits"]
                validation_loss += loss_function(logits, labels).item() * len(labels)
                validation_count += len(labels)
        validation_loss /= validation_count
        if validation_loss < best_loss - 1e-4:
            best_loss = validation_loss
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            stale_epochs = 0
        else:
            stale_epochs += 1
        dm_omega = float(model.rce.omega.detach()) if hasattr(model.rce, "omega") else float("nan")
        logger.info(
            "MODEL/EPOCH %d/%d | train_loss=%.6f | val_loss=%.6f | best_val_loss=%.6f | gamma=%.6f | dm_omega=%.6f",
            epoch,
            args.epochs,
            total_loss / sample_count,
            validation_loss,
            best_loss,
            float(torch.sigmoid(model.fusion.gamma_logit).detach()),
            dm_omega,
        )
        # Apply patience-based stopping only after the minimum epoch count.
        if epoch >= args.min_epochs and stale_epochs >= args.patience:
            break

    if best_state is None:
        raise RuntimeError("training did not produce a valid checkpoint")
    model.load_state_dict(best_state)
    return final_epoch, best_epoch


def main() -> None:
    """Run training, localization, evaluation, and artifact export."""
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    causes = causes_for(args.dataset)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    result_dir = ROOT / "results" / "gat_entity_localization" / f"{timestamp}_{args.dataset}"
    result_dir.mkdir(parents=True, exist_ok=True)
    logger = make_logger(ROOT / "logs" / f"gat_entity_localization_{args.dataset}_{timestamp}.log")
    logger.info(
        "RUN/START | dataset=%s | architecture=%s | seed=%d | device=%s",
        args.dataset,
        ARCHITECTURE.format(layers=args.layers, rce=args.rce_method.upper()),
        args.seed,
        device,
    )
    logger.info("RUN/PARAMS | %s", json.dumps(vars(args), default=str))
    start_time = time.perf_counter()

    # Stage 1: load windows and combine physical and dynamic causal graphs.
    data_path = args.data_dir / DATA_FILES[args.dataset]
    bundle = load_data(data_path, args.window, args.batch_size, args.seed)
    active_indices = [bundle.labels.index(cause) for cause in causes]
    if args.ablation == "no_dynotears":
        dynamic_adjacency = torch.eye(bundle.num_nodes)
        adjacency = bundle.physical_adjacency.float().to(device)
    else:
        dynamic_adjacency, _ = fit_dynotears(
            bundle.causal_series,
            steps=args.dynotears_steps,
            quantile=args.dynotears_quantile,
            seed=args.seed,
        )
        adjacency = ((bundle.physical_adjacency + dynamic_adjacency) > 0).float().to(device)
    model = LineRCA(
        bundle.num_nodes,
        bundle.node_dim,
        bundle.consistency_dim,
        len(causes),
        args.hidden,
        args.heads,
        args.layers,
        rce_method=args.rce_method,
        rce_hazard=1.0 / args.rce_run_length,
    ).to(device)
    parameter_count = sum(value.numel() for value in model.parameters() if value.requires_grad)
    logger.info(
        "MODEL/GRAPH | physical_edges=%d | dynamic_edges=%d | fused_edges=%d",
        int(bundle.physical_adjacency.sum() - bundle.num_nodes),
        int(dynamic_adjacency.sum() - bundle.num_nodes),
        int(adjacency.sum() - bundle.num_nodes),
    )
    logger.info("MODEL/START | params=%d", parameter_count)
    # Stage 2: estimate cause-type probabilities.
    final_epoch, best_epoch = train_type_model(
        model, bundle, adjacency, active_indices, args, device, logger
    )

    type_scores, fusion_weights, row_indices = predict(
        model, bundle.loaders["test"], adjacency, device, args.ablation
    )
    test_rows = (
        bundle.loaders["test"].dataset.rows.iloc[row_indices].reset_index(drop=True)
    )

    # Stage 3: localize lines, buses, loads, or the external grid.
    # Entity localizers use training data only; test data are evaluation-only.
    frame, _, evidence, removed, localization_edges = build_localization_features(
        data_path, causes, window=8, seed=args.seed, dynotears_steps=30
    )
    logger.info(
        "DATA/LOCALIZATION | rows=%d | invisible_removed=%d | dynamic_edges=%d",
        len(frame),
        removed,
        localization_edges,
    )
    entity_features = np.c_[
        evidence["topology"], evidence["robust"], evidence["consistency"]
    ]
    train_mask = frame.split.eq("train").to_numpy()
    localizers = fit_entity_localizers(
        entity_features,
        frame,
        causes,
        train_mask,
        args.seed,
        args.entity_trees,
        logger,
    )
    # Align neural test rows and localization features with a three-field key.
    row_lookup = {
        (str(row.timestamp), str(row.grid_id), str(row.event_id)): index
        for index, row in frame.iterrows()
    }
    localization_rows = np.array(
        [
            row_lookup[(str(row.timestamp), str(row.grid_id), str(row.event_id))]
            for row in test_rows.itertuples(index=False)
        ]
    )
    candidates = build_candidate_schema(args.dataset, causes)
    # Joint score: P(entity, cause) = P(cause) * P(entity | cause).
    entity_scores = combine_type_and_entity_scores(
        entity_features[localization_rows],
        type_scores,
        causes,
        candidates,
        localizers,
    )
    true_entities = extract_true_entities(test_rows)
    entity_labels = encode_entity_labels(true_entities, candidates)
    metrics = localization_metrics(entity_labels, entity_scores)
    result = {
        "Dataset": args.dataset,
        "Model": f"LineRCA-GAT-{args.rce_method.upper()}-RCE",
        "Ablation": args.ablation,
        "Layers": args.layers,
        "Candidates": len(candidates),
        "TestRooted": int((entity_labels.sum(axis=1) > 0).sum()),
        "Epochs": final_epoch,
        "BestEpoch": best_epoch,
        "Params": parameter_count,
        "DmOmega": float(model.rce.omega.detach()) if hasattr(model.rce, "omega") else np.nan,
        "RCERunLength": args.rce_run_length,
        "DyNOTEARSQuantile": args.dynotears_quantile,
        "Seconds": time.perf_counter() - start_time,
        **metrics,
    }
    # Save metrics, predictions, and the checkpoint for reproducibility.
    pd.DataFrame([result]).to_csv(result_dir / "metrics.csv", index=False)

    ranking = np.argsort(-entity_scores, axis=1)[:, :10]
    predictions = test_rows[["timestamp", "grid_id", "root_cause", "loss_type"]].copy()
    predictions["true_entities"] = ["+".join(entities) for entities in true_entities]
    for rank in range(10):
        predictions[f"rank_{rank + 1}"] = [candidates[index] for index in ranking[:, rank]]
    predictions[["weight_cpe", "weight_rce"]] = fusion_weights
    predictions.to_csv(result_dir / "top10_predictions.csv", index=False)
    torch.save(
        {
            "model": model.state_dict(),
            "adjacency": adjacency.cpu(),
            "causes": causes,
            "aef_gamma": float(torch.sigmoid(model.fusion.gamma_logit).detach()),
        },
        result_dir / "best_model.pt",
    )
    logger.info("MODEL/FINAL | %s", json.dumps(result))
    logger.info("RUN/END | result_dir=%s", result_dir)
    print(result_dir)
    print(pd.DataFrame([result]).to_string(index=False))


if __name__ == "__main__":
    main()
