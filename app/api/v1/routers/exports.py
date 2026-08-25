import csv
import io
import zipfile
from datetime import UTC, datetime, timedelta
from html import escape
from typing import Literal

from fastapi import APIRouter, Depends, Query
from fastapi.responses import Response
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import get_db
from app.api.v1.routers.individuals import get_individual_service
from app.models.turtle_log import TurtleLog
from app.schemas.enums import HealthStatus, TurtleSpecies
from app.services.individual_service import IndividualService

router = APIRouter(prefix="/exports", tags=["exports"])
FIELD_NAMES = {"profile", "measurements", "sighting_log", "condition_history", "coordinates", "photo"}


def _bounds(range_name: str, since: datetime | None, until: datetime | None):
    if since is not None or until is not None:
        return since, until
    now = datetime.now(UTC)
    if range_name == "7d":
        return now - timedelta(days=7), now
    if range_name == "30d":
        return now - timedelta(days=30), now
    if range_name == "this_year":
        return datetime(now.year, 1, 1, tzinfo=UTC), now
    return None, None


def _fields(fields: list[str] | None) -> list[str]:
    values = [part.strip() for value in (fields or ["profile"]) for part in value.split(",")]
    invalid = sorted(set(values) - FIELD_NAMES)
    if invalid:
        from fastapi import HTTPException
        raise HTTPException(status_code=422, detail=f"Unknown export fields: {', '.join(invalid)}")
    return list(dict.fromkeys(values))


def _logs(db: Session, ids: list, since: datetime | None, until: datetime | None) -> dict:
    if not ids:
        return {}
    filters = [TurtleLog.turtle_id.in_(ids), TurtleLog.meta_deleted_at.is_(None)]
    if since is not None:
        filters.append(TurtleLog.timestamp >= since)
    if until is not None:
        filters.append(TurtleLog.timestamp <= until)
    result = {item: [] for item in ids}
    for log in db.scalars(select(TurtleLog).where(*filters).order_by(TurtleLog.timestamp.desc())).all():
        result[log.turtle_id].append(log)
    return result


def _rows(items, logs_by_id: dict, fields: list[str]):
    headers = []
    if "profile" in fields: headers += ["id", "name", "species", "sex", "profile_code", "first_seen_date"]
    if "measurements" in fields: headers += ["measurement_log_id", "measurement_date", "curved_carapace_length", "curved_carapace_width", "weight"]
    if "sighting_log" in fields: headers += ["sighting_log_id", "sighting_date", "place_name", "status_kind", "behavior", "notes"]
    if "condition_history" in fields: headers += ["condition_log_id", "condition_date", "body_condition", "condition_notes"]
    if "coordinates" in fields: headers += ["latitude", "longitude", "coordinate_place_name", "coordinate_date"]
    if "photo" in fields: headers += ["left_photo_url", "right_photo_url"]
    rows = []
    for item in items:
        logs = logs_by_id.get(item.id, [])
        measured = next((log for log in logs if any(value is not None for value in (log.curved_carapace_length, log.curved_carapace_width, log.weight))), None)
        condition = next((log for log in logs if log.body_condition is not None), None)
        latest = logs[0] if logs else None
        coordinate = next((log for log in logs if log.latitude is not None and log.longitude is not None), None)
        row = []
        if "profile" in fields: row += [str(item.id), item.name, item.species.value, item.sex.value, item.profile_code, item.first_seen_date.isoformat()]
        if "measurements" in fields: row += [str(measured.id) if measured else "", measured.timestamp.isoformat() if measured else "", str(measured.curved_carapace_length) if measured and measured.curved_carapace_length is not None else "", str(measured.curved_carapace_width) if measured and measured.curved_carapace_width is not None else "", str(measured.weight) if measured and measured.weight is not None else ""]
        if "sighting_log" in fields: row += [str(latest.id) if latest else "", latest.timestamp.isoformat() if latest else "", latest.place_name if latest else "", latest.status_kind if latest else "", latest.behavior if latest else "", latest.notes if latest else ""]
        if "condition_history" in fields: row += [str(condition.id) if condition else "", condition.timestamp.isoformat() if condition else "", condition.body_condition if condition else "", condition.body_condition_notes if condition else ""]
        if "coordinates" in fields: row += [str(coordinate.latitude) if coordinate else "", str(coordinate.longitude) if coordinate else "", coordinate.place_name if coordinate else "", coordinate.timestamp.isoformat() if coordinate else ""]
        if "photo" in fields: row += [f"/api/v1/individuals/{item.id}/photos/left" if item.photos.get("left") else "", f"/api/v1/individuals/{item.id}/photos/right" if item.photos.get("right") else ""]
        rows.append(row)
    return headers, rows


def _csv(headers, rows):
    output = io.StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow(headers)
    writer.writerows(rows)
    return output.getvalue().encode("utf-8-sig")


def _xlsx(headers, rows):
    def cell(value, row, column):
        letters, number = "", column + 1
        while number:
            number, remainder = divmod(number - 1, 26)
            letters = chr(65 + remainder) + letters
        return f'<c r="{letters}{row}" t="inlineStr"><is><t>{escape(value)}</t></is></c>'
    sheet_rows = [f'<row r="{n}">' + "".join(cell(value, n, column) for column, value in enumerate(values)) + "</row>" for n, values in enumerate([headers, *rows], 1)]
    files = {
        "[Content_Types].xml": '<?xml version="1.0"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/><Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/></Types>',
        "_rels/.rels": '<?xml version="1.0"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/></Relationships>',
        "xl/_rels/workbook.xml.rels": '<?xml version="1.0"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/></Relationships>',
        "xl/workbook.xml": '<?xml version="1.0"?><workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets><sheet name="Export" sheetId="1" r:id="rId1"/></sheets></workbook>',
        "xl/worksheets/sheet1.xml": '<?xml version="1.0"?><worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>' + "".join(sheet_rows) + "</sheetData></worksheet>",
    }
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, content in files.items(): archive.writestr(name, content)
    return output.getvalue()


def _pdf(headers, rows):
    lines = ["Turtle export", " | ".join(headers)] + [" | ".join(row) for row in rows]
    objects = [b"<< /Type /Catalog /Pages 2 0 R >>", b""]
    page_refs = []
    for page_lines in [lines[i:i + 45] for i in range(0, max(len(lines), 1), 45)]:
        commands = ["BT", "/F1 8 Tf", "40 760 Td"]
        for index, line in enumerate(page_lines):
            safe = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")[:180]
            if index: commands.append("0 -15 Td")
            commands.append(f"({safe}) Tj")
        stream = ("\n".join(commands + ["ET"])).encode("latin-1", "replace")
        content_index = len(objects) + 1
        objects.append(f"<< /Length {len(stream)} >>\nstream\n".encode() + stream + b"\nendstream")
        page_index = len(objects) + 1
        objects.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 {len(objects) + 2} 0 R >> >> /Contents {content_index} 0 R >>".encode())
        objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
        page_refs.append(f"{page_index} 0 R")
    objects[1] = f"<< /Type /Pages /Kids [{' '.join(page_refs)}] /Count {len(page_refs)} >>".encode()
    output, offsets = bytearray(b"%PDF-1.4\n"), [0]
    for number, obj in enumerate(objects, 1):
        offsets.append(len(output))
        output.extend(f"{number} 0 obj\n".encode() + obj + b"\nendobj\n")
    xref = len(output)
    output.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode())
    output.extend(b"".join(f"{offset:010d} 00000 n \n".encode() for offset in offsets[1:]))
    output.extend(f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF".encode())
    return bytes(output)


def _build(scope, range_name, fields, q, species, condition, sort, since, until, db, service):
    start, end = _bounds(range_name, since, until)
    items, _ = service.list_individuals(q=q if scope == "current_view" else None, species=species if scope == "current_view" else None, condition=condition if scope == "current_view" else None, sort=sort, limit=10000, offset=0)
    return _rows(items, _logs(db, [item.id for item in items], start, end), _fields(fields))


@router.get("/individuals")
def export_individuals(
    format: Literal["csv", "xlsx", "pdf"] = Query(default="csv"),
    scope: Literal["current_view", "all"] = Query(default="current_view"),
    range: Literal["7d", "30d", "this_year", "all"] = Query(default="all"),
    fields: list[str] | None = Query(default=None),
    q: str | None = Query(default=None),
    species: list[TurtleSpecies] | None = Query(default=None),
    condition: HealthStatus | None = Query(default=None),
    sort: str = Query(default="name", pattern="^(name|last_seen_desc)$"),
    since: datetime | None = Query(default=None),
    until: datetime | None = Query(default=None),
    db: Session = Depends(get_db),
    service: IndividualService = Depends(get_individual_service),
) -> Response:
    headers, rows = _build(scope, range, fields, q, species, condition, sort, since, until, db, service)
    if format == "xlsx": body, media_type, filename = _xlsx(headers, rows), "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", "individuals.xlsx"
    elif format == "pdf": body, media_type, filename = _pdf(headers, rows), "application/pdf", "individuals.pdf"
    else: body, media_type, filename = _csv(headers, rows), "text/csv", "individuals.csv"
    return Response(content=body, media_type=media_type, headers={"Content-Disposition": f"attachment; filename={filename}"})


@router.get("/individuals.csv", include_in_schema=False)
def export_individuals_legacy(q: str | None = Query(default=None), species: list[TurtleSpecies] | None = Query(default=None), condition: HealthStatus | None = Query(default=None), sort: str = Query(default="name", pattern="^(name|last_seen_desc)$"), db: Session = Depends(get_db), service: IndividualService = Depends(get_individual_service)) -> Response:
    headers, rows = _build("current_view", "all", ["profile"], q, species, condition, sort, None, None, db, service)
    return Response(content=_csv(headers, rows), media_type="text/csv", headers={"Content-Disposition": "attachment; filename=individuals.csv"})
