from .forecast import train
from .handoff import allocate


def analyze(rows,parameter):
    if not float(parameter).is_integer():
        raise ValueError("备用苗额度必须是整株数量。")
    pending,predicted,margin,metrics = train(rows)
    output,remaining = allocate(pending,predicted,margin,int(parameter))
    return dict(rows=output,remaining=remaining,summary=f"生成 {len(output)} 盘起苗补给决定。",
                metrics=[dict(label=k,value=round(v,5)) for k,v in metrics.items()],
                notes=["配额用于同批起苗备苗。", "仅在播种批互不重叠的记录上比较损耗数量误差。"])
