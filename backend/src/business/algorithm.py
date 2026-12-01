import numpy as np

from .forecast import mae, predict, train
from .handoff import allocate
from .trays import split_trays


def analyze(rows,parameter,bundle=None):
    if not float(parameter).is_integer():
        raise ValueError("备用苗额度必须是整株数量。")
    if bundle is None:
        pending,predicted,margin,metrics = train(rows)
    else:
        # Still validate the input shape, but score with the model pinned at
        # submit time instead of retraining.
        source,holdout,pending = split_trays(rows)
        predicted = predict(bundle["model"],pending)
        margin = bundle["margin"]
        if holdout:
            observed = np.array([row["loss"] for row in holdout])
            # Same rate baseline as the original path: training-split loss rate.
            rate = float(sum(row["loss"] for row in source) / sum(row["plants"] for row in source))
            baseline = rate * np.array([row["plants"] for row in holdout])
            metrics = {"盲测损耗数量 MAE":mae(observed,predict(bundle["model"],holdout)),
                       "按总率的盲测 MAE":mae(observed,baseline),
                       "每盘残差缓冲（株）":margin}
        else:
            metrics = bundle["metrics"]
    output,remaining = allocate(pending,predicted,margin,int(parameter))
    return dict(rows=output,remaining=remaining,summary=f"生成 {len(output)} 盘起苗补给决定。",
                metrics=[dict(label=k,value=round(v,5)) for k,v in metrics.items()],
                notes=["配额用于同批起苗备苗。", "仅在播种批互不重叠的记录上比较损耗数量误差。"])
