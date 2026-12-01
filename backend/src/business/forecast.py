import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from .trays import matrix, split_trays

PARAMS = dict(max_iter=110, max_leaf_nodes=11, min_samples_leaf=13,
              learning_rate=.09, l2_regularization=.2, random_state=411129)


def fit_model(source):
    """Fit the loss-rate regressor on trays that carry an observed loss."""
    total = np.array([row["plants"] for row in source])
    loss = np.array([row["loss"] for row in source])
    model = HistGradientBoostingRegressor(**PARAMS)
    model.fit(matrix(source), loss / total, sample_weight=total)
    return model


def predict(model, trays):
    """Predict loss counts, clipped to [0, plants]."""
    if not trays:
        return np.zeros(0)
    return np.clip(model.predict(matrix(trays)), 0, 1) * np.array([row["plants"] for row in trays])


def margin_from(residuals):
    """Upper 80% empirical residual used as the per-tray safety buffer."""
    return max(0, float(np.quantile(residuals, .8, method="higher")))


def mae(observed, predicted):
    return float(np.abs(observed - predicted).mean())


def baseline_bundle(rows):
    """Bundle for the incumbent baseline model, trained on the 训练 split.

    Intentionally identical to the original per-run training so the seeded
    demo results and published verification values stay unchanged.
    """
    source, holdout, _pending = split_trays(rows)
    model = fit_model(source)
    observed = np.array([row["loss"] for row in holdout])
    residuals = observed - predict(model, holdout)
    src_total = np.array([row["plants"] for row in source])
    src_loss = np.array([row["loss"] for row in source])
    rate_baseline = (src_loss.sum() / src_total.sum()) * np.array([row["plants"] for row in holdout])
    metrics = {
        "盲测损耗数量 MAE": mae(observed, predict(model, holdout)),
        "按总率的盲测 MAE": mae(observed, rate_baseline),
        "每盘残差缓冲（株）": margin_from(residuals),
    }
    return dict(
        model=model, margin=margin_from(residuals), metrics=metrics,
        training_batches=sorted({row["batch"] for row in source}),
        calibration_batches=sorted({row["batch"] for row in holdout}),
    )


def candidate_bundle(rows, blind_batches):
    """Bundle for a candidate model trained on a newly imported dataset.

    All 训练 split rows are fitted, even those whose batch is designated blind:
    if that happens the comparison detects the overlap and refuses to switch
    (a candidate is not silently scrubbed of data it was trained on).  The
    residual buffer is calibrated on 留出 rows outside the blind set so the
    blind batches stay untouched by the candidate.
    """
    source = [row for row in rows if row["split"] == "训练" and row["loss"] is not None]
    if len(source) < 40:
        raise ValueError("候选模型至少需要 40 个带实测损耗的训练盘。")
    model = fit_model(source)
    blind = set(blind_batches)
    calibration = [row for row in rows
                   if row["split"] == "留出" and row["batch"] not in blind and row["loss"] is not None]
    reference = calibration or source
    observed = np.array([row["loss"] for row in reference])
    residuals = observed - predict(model, reference)
    metrics = {
        "训练损耗数量 MAE": mae(np.array([row["loss"] for row in source]), predict(model, source)),
        "校准损耗数量 MAE": mae(observed, predict(model, reference)),
        "每盘残差缓冲（株）": margin_from(residuals),
    }
    return dict(
        model=model, margin=margin_from(residuals), metrics=metrics,
        training_batches=sorted({row["batch"] for row in source}),
        calibration_batches=sorted({row["batch"] for row in calibration}),
    )


def train(rows):
    """Original per-run training path, retained for runs queued before pinning."""
    source, holdout, pending = split_trays(rows)
    bundle = baseline_bundle(rows)
    return pending, predict(bundle["model"], pending), bundle["margin"], bundle["metrics"]
