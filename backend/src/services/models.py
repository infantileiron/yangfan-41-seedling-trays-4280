"""Training, blind-batch comparison, and activation of loss-model versions.

Rules enforced here:

* A candidate is compared with whatever model is active *at finalization time*
  on one designated group of blind batches.  Evaluation and activation happen
  under a lock on the pointer row, so two candidates racing to switch versions
  are serialized: the later one is re-compared against the model that was just
  installed, not against the model that preceded it.
* If either side was trained or calibrated on any blind batch, the candidate
  is blocked and the version is not switched.
* The candidate replaces the incumbent only when no blind batch's mean absolute
  error increases.
* A retry of an interrupted switch is idempotent: an existing verdict for the
  same (candidate, incumbent, blind data) is returned, and an already-active
  candidate is never installed twice.
"""
import hashlib
import json
import threading

import joblib
import numpy as np
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from src.business import forecast
from src.config.settings import ARTIFACTS, Session
from src.constants.workflow import ModelState
from src.models.base import utcnow
from src.models.dataset import Dataset
from src.models.model_version import ModelEvaluation, ModelPointer, ModelVersion
from src.services.audit import record

# Deltas smaller than this are treated as "not increased" (float noise only).
TOLERANCE = 1e-9
LOCK = threading.Lock()
BASELINE_LOCK = threading.Lock()


class ModelError(ValueError):
    pass


def _artifact_path(model_id):
    return ARTIFACTS / f"model-{model_id}.joblib"


def _save_bundle(version_id, bundle):
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    path = _artifact_path(version_id)
    temporary = path.with_suffix(".tmp")
    joblib.dump({"bundle": bundle}, temporary)
    temporary.replace(path)
    return path.name


def load_bundle(version):
    path = ARTIFACTS / version.artifact
    if not version.artifact or not path.is_file():
        raise ModelError("模型产物缺失，无法用于计算。")
    return joblib.load(path)["bundle"]


def _pointer(db):
    return db.scalar(select(ModelPointer).where(ModelPointer.id == 1))


def _active(db):
    pointer = _pointer(db)
    if pointer is None or pointer.active_model_id is None:
        return None
    return db.get(ModelVersion, pointer.active_model_id)


def _earliest_dataset(db):
    return db.scalar(select(Dataset).order_by(Dataset.created_at, Dataset.id).limit(1))


def ensure_baseline(db=None):
    """Create the incumbent baseline model from the earliest dataset, once."""
    with BASELINE_LOCK:
        if db is None:
            with Session.begin() as own:
                _create_baseline(own)
            return
        _create_baseline(db)


def _create_baseline(db):
    if _pointer(db) is not None:
        return
    dataset = _earliest_dataset(db)
    if dataset is None:
        return
    bundle = forecast.baseline_bundle(dataset.rows)
    version = ModelVersion(
        dataset_id=dataset.id, label="基线模型", source="baseline", status=ModelState.ACTIVE.value,
        training_batches=bundle["training_batches"], calibration_batches=bundle["calibration_batches"],
        blind_batches=[], margin=bundle["margin"], metrics=bundle["metrics"], artifact="",
        activated_at=utcnow(),
    )
    try:
        # A savepoint keeps a concurrent creator's IntegrityError from rolling
        # back the caller's transaction.
        with db.begin_nested():
            db.add(version)
            db.flush()
            version.artifact = _save_bundle(version.id, bundle)
            db.add(ModelPointer(id=1, active_model_id=version.id))
            db.flush()
    except IntegrityError:
        # Another process created the baseline or the pointer first; keep theirs.
        _artifact_path(version.id).unlink(missing_ok=True)


def current_version(db):
    version = _active(db)
    return version


def version_view(version):
    return {
        "id": version.id, "label": version.label, "source": version.source, "status": version.status,
        "dataset_id": version.dataset_id, "training_batches": version.training_batches,
        "calibration_batches": version.calibration_batches,
        "blind_batches": version.blind_batches, "margin": version.margin, "metrics": version.metrics,
        "activated_at": version.activated_at.isoformat() if version.activated_at else None,
        "retired_at": version.retired_at.isoformat() if version.retired_at else None,
        "created_at": version.created_at.isoformat() if version.created_at else None,
    }


def _evaluation_item(evaluation):
    return {
        "id": evaluation.id, "candidate_id": evaluation.candidate_id,
        "incumbent_id": evaluation.incumbent_id, "blind_batches": evaluation.blind_batches,
        "overlap": evaluation.overlap, "details": evaluation.details,
        "decision": evaluation.decision, "reason": evaluation.reason,
        "created_at": evaluation.created_at.isoformat() if evaluation.created_at else None,
    }


def evaluation_view(evaluation, candidate, incumbent):
    return {**_evaluation_item(evaluation),
            "candidate": version_view(candidate) if candidate else None,
            "incumbent": version_view(incumbent) if incumbent else None}


def list_versions():
    ensure_baseline()
    with Session() as db:
        result = []
        for version in db.scalars(select(ModelVersion).order_by(ModelVersion.created_at.desc(), ModelVersion.id.desc())):
            evaluations = db.scalars(
                select(ModelEvaluation).where(ModelEvaluation.candidate_id == version.id)
                .order_by(ModelEvaluation.created_at.desc())
            ).all()
            result.append({**version_view(version),
                           "evaluations": [_evaluation_item(item) for item in evaluations]})
        return result


def list_evaluations():
    with Session() as db:
        return [
            evaluation_view(item, db.get(ModelVersion, item.candidate_id), db.get(ModelVersion, item.incumbent_id))
            for item in db.scalars(select(ModelEvaluation).order_by(ModelEvaluation.created_at.desc()))
        ]


def current_view():
    ensure_baseline()
    with Session() as db:
        version = current_version(db)
        pointer = _pointer(db)
        return {
            "model": version_view(version) if version else None,
            "blind_batches": list(pointer.blind_batches or []) if pointer else [],
        }


def _blind_rows(db, blind_batches):
    """Labeled trays of the designated blind batches, across datasets.

    The earliest copy of a tray wins, so repeated imports cannot restate the
    measurement every candidate is judged against; a batch first appearing in a
    newer dataset is picked up from that dataset.
    """
    blind = set(blind_batches)
    found = {}
    for dataset in db.scalars(select(Dataset).order_by(Dataset.created_at, Dataset.id)):
        for row in dataset.rows:
            if row["batch"] in blind and row["loss"] is not None:
                found.setdefault(row["sample_id"], row)
    return list(found.values())


def _signature(candidate_id, incumbent_id, blind_batches, blind_rows):
    payload = json.dumps(
        {"candidate": candidate_id, "incumbent": incumbent_id,
         "batches": blind_batches, "rows": sorted(blind_rows, key=lambda row: row["sample_id"])},
        ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False,
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def _compare(candidate, candidate_bundle, incumbent, incumbent_bundle, blind_rows, blind_batches):
    blind = set(blind_batches)
    candidate_seen = set(candidate.training_batches) | set(candidate.calibration_batches)
    incumbent_seen = set(incumbent.training_batches) | set(incumbent.calibration_batches)
    overlap = sorted(blind & (candidate_seen | incumbent_seen))
    if overlap:
        overlap_set = set(overlap)
        sides = [name for name, seen in (("候选模型", candidate_seen), ("现用模型", incumbent_seen))
                 if overlap_set & seen]
        return overlap, [], ModelState.BLOCKED.value, (
            f"{'、'.join(sides)}训练或校准见过盲测批 {'、'.join(overlap)}，不换版。"
        )

    observed = np.array([row["loss"] for row in blind_rows])
    candidate_pred = forecast.predict(candidate_bundle["model"], blind_rows)
    incumbent_pred = forecast.predict(incumbent_bundle["model"], blind_rows)
    details = []
    for batch in blind_batches:
        mask = np.array([row["batch"] == batch for row in blind_rows])
        if not mask.any():
            continue
        candidate_mae = float(np.abs(observed[mask] - candidate_pred[mask]).mean())
        incumbent_mae = float(np.abs(observed[mask] - incumbent_pred[mask]).mean())
        delta = candidate_mae - incumbent_mae
        details.append({
            "batch": batch, "trays": int(mask.sum()),
            "candidate_mae": round(candidate_mae, 6), "incumbent_mae": round(incumbent_mae, 6),
            "delta": round(delta, 6), "not_worse": delta <= TOLERANCE,
        })
    if not details:
        return overlap, details, ModelState.BLOCKED.value, "盲测批没有带实测损耗的记录，无法比较。"

    regressed = [item["batch"] for item in details if item["delta"] > TOLERANCE]
    if regressed:
        return overlap, details, ModelState.REJECTED.value, (
            f"盲测批 {'、'.join(regressed)} 平均绝对误差上升，不换版。"
        )
    improved = [item["batch"] for item in details if item["delta"] < -TOLERANCE]
    note = f"在 {'、'.join(improved)} 下降" if improved else "各批持平"
    return overlap, details, ModelState.APPROVED.value, f"盲测批平均绝对误差均未上升（{note}），换版。"


def _designate(db, blind_batches):
    """Lock the pointer and return the authoritative designated blind group.

    The first candidate to name a blind group fixes it; later candidates must
    reuse that same group so every comparison is made on identical batches.
    """
    pointer = db.scalar(select(ModelPointer).where(ModelPointer.id == 1).with_for_update())
    if pointer is None:
        pointer = ModelPointer(id=1, active_model_id=None)
        db.add(pointer)
        db.flush()
    designated = sorted(dict.fromkeys(blind_batches))
    if pointer.blind_batches:
        if sorted(pointer.blind_batches) != designated:
            raise ModelError(
                f"盲测批须沿用已指定的 {'、'.join(pointer.blind_batches)}，"
                f"不能改用 {'、'.join(designated)}。"
            )
        return sorted(pointer.blind_batches)
    pointer.blind_batches = designated
    db.flush()
    return designated


def designated_blind_batches(db):
    pointer = _pointer(db)
    return list(pointer.blind_batches or []) if pointer is not None else []


def _ensure_candidate(dataset_id, label, blind_batches, actor):
    """Get or train the candidate row in its own committed transaction.

    Keeping training separate from the comparison means an interrupted switch
    retries straight into finalization with the already-persisted candidate
    instead of fitting a second copy.
    """
    with Session.begin() as db:
        dataset = db.get(Dataset, dataset_id)
        if dataset is None:
            raise ModelError("训练数据版本不存在。")
        ensure_baseline(db)
        candidate = db.scalar(
            select(ModelVersion).where(
                ModelVersion.source == "candidate", ModelVersion.dataset_id == dataset_id,
                ModelVersion.label == label,
            )
        )
        if candidate is not None:
            if sorted(candidate.blind_batches) != blind_batches:
                raise ModelError(
                    f"候选「{label}」已按盲测批 {'、'.join(candidate.blind_batches)} 训练，"
                    f"不能改用 {'、'.join(blind_batches)}。"
                )
            _designate(db, candidate.blind_batches)
            return candidate.id
        # Validate the blind batches before they are locked in as designated,
        # so a typo cannot poison every later comparison.
        if not _blind_rows(db, blind_batches):
            raise ModelError("指定盲测批在所有数据版本中都没有带实测损耗的记录。")
        blind_batches = _designate(db, blind_batches)
        try:
            bundle = forecast.candidate_bundle(dataset.rows, blind_batches)
        except ValueError as exc:
            raise ModelError(str(exc)) from exc
        candidate = ModelVersion(
            dataset_id=dataset.id, label=label, source="candidate", status=ModelState.CANDIDATE.value,
            training_batches=bundle["training_batches"], calibration_batches=bundle["calibration_batches"],
            blind_batches=blind_batches, margin=bundle["margin"], metrics=bundle["metrics"], artifact="",
        )
        try:
            with db.begin_nested():
                db.add(candidate)
                db.flush()
                candidate.artifact = _save_bundle(candidate.id, bundle)
        except IntegrityError:
            # A concurrent request won the insert; reuse its candidate.
            _artifact_path(candidate.id).unlink(missing_ok=True)
            existing = db.scalar(select(ModelVersion).where(
                ModelVersion.source == "candidate", ModelVersion.dataset_id == dataset_id,
                ModelVersion.label == label,
            ))
            if existing is None:
                raise
            return existing.id
        record(db, actor, "model_candidate_trained", candidate.id)
        return candidate.id


def train_candidate(dataset_id, label, blind_batches, actor):
    blind_batches = sorted(dict.fromkeys(blind_batches))
    if not blind_batches:
        raise ModelError("必须指定至少一个盲测批。")
    with LOCK:
        candidate_id = _ensure_candidate(dataset_id, label, blind_batches, actor)
        with Session.begin() as db:
            candidate = db.get(ModelVersion, candidate_id)
            if candidate.status in (ModelState.ACTIVE.value, ModelState.RETIRED.value):
                # Already installed by an earlier (possibly interrupted) request;
                # return that verdict without installing the candidate again.
                return _activation_result(db, candidate)
            blind_batches = _designate(db, blind_batches)
            blind_rows = _blind_rows(db, blind_batches)
            if not blind_rows:
                raise ModelError("指定盲测批在所有数据版本中都没有带实测损耗的记录。")
            return _finalize(db, candidate, blind_batches, blind_rows, actor)


def _finalize(db, candidate, blind_batches, blind_rows, actor):
    """Evaluate against the currently active model and switch if warranted.

    The pointer row is locked so that a concurrent candidate (or retry) waits
    and then compares against the version that actually ended up active.
    """
    pointer = db.scalar(select(ModelPointer).where(ModelPointer.id == 1).with_for_update())
    incumbent = db.get(ModelVersion, pointer.active_model_id)
    if incumbent is None:
        raise ModelError("当前没有启用的模型版本，无法比较。")

    signature = _signature(candidate.id, incumbent.id, blind_batches, blind_rows)
    existing = db.scalar(select(ModelEvaluation).where(
        ModelEvaluation.candidate_id == candidate.id,
        ModelEvaluation.incumbent_id == incumbent.id,
        ModelEvaluation.signature == signature,
    ))
    if existing is not None:
        return evaluation_view(existing, candidate, incumbent)

    candidate_bundle = load_bundle(candidate)
    incumbent_bundle = load_bundle(incumbent)
    overlap, details, decision, reason = _compare(
        candidate, candidate_bundle, incumbent, incumbent_bundle, blind_rows, blind_batches
    )
    evaluation = ModelEvaluation(
        candidate_id=candidate.id, incumbent_id=incumbent.id, blind_batches=blind_batches,
        signature=signature, overlap=overlap, details=details, decision=decision, reason=reason,
        created_at=utcnow(),
    )
    db.add(evaluation)
    db.flush()

    if decision == ModelState.APPROVED.value:
        now = utcnow()
        incumbent.status = ModelState.RETIRED.value
        incumbent.retired_at = now
        candidate.status = ModelState.ACTIVE.value
        candidate.activated_at = now
        candidate.activation_evaluation_id = evaluation.id
        pointer.active_model_id = candidate.id
        pointer.updated_at = now
        record(db, actor, "model_activated", candidate.id)
        reason = reason + " 已启用。"
    else:
        candidate.status = decision
        record(db, actor, f"model_{decision}", evaluation.id)
    evaluation.reason = reason
    return evaluation_view(evaluation, candidate, incumbent)


def _activation_result(db, candidate):
    evaluation = db.scalar(
        select(ModelEvaluation).where(ModelEvaluation.candidate_id == candidate.id)
        .order_by(ModelEvaluation.created_at.desc())
    )
    incumbent = db.get(ModelVersion, evaluation.incumbent_id) if evaluation else None
    return evaluation_view(evaluation, candidate, incumbent) if evaluation else version_view(candidate)


def pinned_bundle(model_id):
    """Bundle for a run pinned to a model version at submit time."""
    with Session() as db:
        version = db.get(ModelVersion, model_id)
        if version is None:
            raise ModelError("计算单所引用的模型版本不存在。")
        return load_bundle(version), version
