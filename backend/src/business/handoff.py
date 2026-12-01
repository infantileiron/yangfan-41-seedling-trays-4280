from collections import defaultdict
from math import ceil


def allocate(pending,predicted,margin,available):
    candidates = []
    for row,value in zip(pending,predicted):
        needed = min(int(row["plants"]),ceil(float(value)+margin))
        candidates.append((row,float(value),needed,needed/row["plants"]))
    output = []
    for row,value,needed,ratio in sorted(candidates,key=lambda item:(-item[3],-item[2],item[0]["sample_id"])):
        assigned = min(available,needed)
        available -= assigned
        decision = "已配" if assigned==needed else ("部分配苗" if assigned else "待补排")
        output.append(dict(sample_id=row["sample_id"],crop=row["crop"],predicted=round(value,4),
                           needed=needed,allocated=assigned,decision=decision))
    return output,available


def project_handoff(result,approved):
    groups = defaultdict(lambda:dict(allocated=0,unfilled=0,approved_trays=[], tray_orders=[]))
    for row in result["rows"]:
        group = groups[row["crop"]]
        group["allocated"] += row["allocated"]
        group["unfilled"] += row["needed"]-row["allocated"]
        if row["allocated"]:
            group["tray_orders"].append(dict(tray=row["sample_id"],plants=row["allocated"]))
            if row["sample_id"] in approved:
                group["approved_trays"].append(row["sample_id"])
    return dict(rows=result["rows"],crop_orders=dict(groups),available=result["remaining"])
