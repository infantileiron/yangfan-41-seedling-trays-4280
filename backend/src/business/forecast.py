import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from .trays import matrix, split_trays


def train(rows):
    source, holdout, pending = split_trays(rows)
    src_total = np.array([row["plants"] for row in source])
    src_loss = np.array([row["loss"] for row in source])
    model = HistGradientBoostingRegressor(max_iter=110, max_leaf_nodes=11, min_samples_leaf=13,
                                         learning_rate=.09, l2_regularization=.2, random_state=411129)
    model.fit(matrix(source),src_loss/src_total,sample_weight=src_total)

    def predict(trays):
        return np.clip(model.predict(matrix(trays)),0,1)*np.array([row["plants"] for row in trays])

    observed = np.array([row["loss"] for row in holdout])
    residuals = observed - predict(holdout)
    margin = max(0,float(np.quantile(residuals,.8,method="higher")))
    baseline = (src_loss.sum()/src_total.sum())*np.array([row["plants"] for row in holdout])
    return pending,predict(pending),margin, {
        "盲测损耗数量 MAE":float(np.abs(residuals).mean()),
        "按总率的盲测 MAE":float(np.abs(observed-baseline).mean()),
        "每盘残差缓冲（株）":margin,
    }
