from datetime import UTC, datetime
from uuid import UUID

from fastapi import APIRouter, Depends, Header, Query
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.api.deps import get_db
from app.api.v1.routers.individuals import get_individual_service
from app.models.individual_favorite import IndividualFavorite
from app.services.individual_service import IndividualService
from app.schemas.individuals import IndividualListOut

router = APIRouter(prefix="/favorites", tags=["favorites"])


def caller_id(x_user_id: UUID | None = Header(default=None)) -> UUID:
    if x_user_id is None:
        from fastapi import HTTPException

        raise HTTPException(status_code=401, detail="X-User-Id header is required")
    return x_user_id


@router.get("", response_model=IndividualListOut)
def list_favorites(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    user_id: UUID = Depends(caller_id),
    db: Session = Depends(get_db),
    service: IndividualService = Depends(get_individual_service),
) -> IndividualListOut:
    ids = list(db.scalars(select(IndividualFavorite.individual_id).where(IndividualFavorite.user_id == user_id)).all())
    selected = ids[offset : offset + limit]
    items = service.list_by_ids(selected)
    return IndividualListOut(items=items, total=len(ids), limit=limit, offset=offset)


@router.put("/{individual_id}", status_code=204)
def add_favorite(
    individual_id: UUID,
    user_id: UUID = Depends(caller_id),
    db: Session = Depends(get_db),
    service: IndividualService = Depends(get_individual_service),
) -> None:
    service.get(individual_id)
    existing = db.get(IndividualFavorite, (user_id, individual_id))
    if existing is None:
        db.add(IndividualFavorite(user_id=user_id, individual_id=individual_id, created_at=datetime.now(UTC)))
        db.commit()


@router.delete("/{individual_id}", status_code=204)
def remove_favorite(
    individual_id: UUID,
    user_id: UUID = Depends(caller_id),
    db: Session = Depends(get_db),
) -> None:
    db.execute(
        delete(IndividualFavorite).where(
            IndividualFavorite.user_id == user_id,
            IndividualFavorite.individual_id == individual_id,
        )
    )
    db.commit()
