from fastapi import APIRouter, Depends, HTTPException

from src.routes.dependencies import analyst, current_account
from src.schemas.requests import CandidateRequest
from src.services import models

router = APIRouter(prefix="/models", dependencies=[Depends(current_account)])


@router.get("", summary="模型版本列表")
def list_models():
    return models.list_versions()


@router.get("/current", summary="当前启用的模型版本")
def get_current():
    return models.current_view()


@router.get("/evaluations", summary="候选与现用模型的盲测批比较记录")
def list_evaluations():
    return models.list_evaluations()


@router.post("/candidates", status_code=201, summary="训练并按盲测批比较候选模型")
def train_candidate(body: CandidateRequest, account=Depends(analyst)):
    try:
        return models.train_candidate(body.dataset_id, body.label, body.blind_batches, account.email)
    except models.ModelError as exc:
        raise HTTPException(422, str(exc)) from exc
