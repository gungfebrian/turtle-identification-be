"""Streamlit dev UI for Individuals + Match API."""

from __future__ import annotations

import importlib
import sys
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID, uuid4

import httpx
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.test_ui import api_client as api_client_mod

importlib.reload(api_client_mod)
ApiClient = api_client_mod.ApiClient
SPECIES = api_client_mod.SPECIES
SEX = api_client_mod.SEX
SIDES = api_client_mod.SIDES

from app.schemas.enums import IdentificationMethod, MatchState, TurtleSide
from app.services.matching.product_copy import (
    allow_new_individual,
    confidence_band_label,
    pair_match_banner,
    pair_primary_cta,
    single_match_banner,
    single_primary_cta,
)

st.set_page_config(page_title="Turtle ID Test UI", page_icon="🐢", layout="wide")

DEFAULT_API = "http://localhost:8000"
DEFAULT_CANDIDATE_LIMIT = 3
EXPANDED_CANDIDATE_LIMIT = 5


def _client() -> ApiClient:
    base = st.session_state.get("api_base", DEFAULT_API)
    return ApiClient(base)


def _show_error(exc: Exception) -> None:
    if isinstance(exc, httpx.HTTPStatusError):
        st.error(str(exc))
        if exc.response is not None:
            try:
                st.json(exc.response.json())
            except Exception:
                st.code(exc.response.text)
    else:
        st.error(str(exc))


def _photo_column(client: ApiClient, individual_id: UUID, side: str, label: str) -> None:
    st.caption(label)
    fetched = client.fetch_photo(individual_id, side)
    if fetched is None:
        st.info("No photo")
        return
    data, _ = fetched
    st.image(data, use_container_width=True)


def tab_status() -> None:
    st.subheader("API status")
    client = _client()
    col1, col2 = st.columns(2)
    with col1:
        if st.button("Check /health", use_container_width=True):
            try:
                st.success(client.health())
            except Exception as exc:
                _show_error(exc)
    with col2:
        if st.button("Check /api/v1/models/status", use_container_width=True):
            try:
                st.json(client.models_status())
            except Exception as exc:
                _show_error(exc)


def tab_new_individual() -> None:
    st.subheader("New individual")
    pair = st.session_state.get("last_pair")
    pair_state = _match_state(pair.get("match_state") if pair else None)
    from_match = allow_new_individual(
        has_pair_result=pair is not None,
        pair_match_state=pair_state if pair else None,
    )
    pending = st.session_state.get("pending_log")
    if from_match:
        st.caption(
            "Paired match was not a likely match. Save creates the profile, uploads photos, "
            "then PATCHes the pending log (no second encounter)."
        )
    elif pair is not None:
        st.warning(
            "Pair result is a likely match — confirm that turtle on Match pair instead of creating a new individual."
        )
    else:
        st.caption(
            "Cold-start gallery enrollment. From matching, run Match pair first; "
            "New individual is gated on a paired result that is not likely_match."
        )

    name = st.text_input("Name", value="Turtle #001")
    species = st.selectbox("Species", SPECIES, index=SPECIES.index("green"))
    sex = st.selectbox("Sex", SEX, index=SEX.index("unknown"))
    left_file = st.file_uploader("Left photo", type=["jpg", "jpeg", "png", "webp"], key="new_left")
    right_file = st.file_uploader("Right photo", type=["jpg", "jpeg", "png", "webp"], key="new_right")

    save_disabled = pair is not None and not from_match
    if st.button("Save", type="primary", use_container_width=True, disabled=save_disabled):
        client = _client()
        try:
            with st.spinner("Creating profile…"):
                created = client.create_individual(name=name, species=species, sex=sex)
            individual_id = UUID(created["id"])
            st.success(f"Created {created['name']} ({individual_id})")

            if left_file is not None:
                with st.spinner("Uploading left photo…"):
                    client.upload_photo(
                        individual_id,
                        "left",
                        filename=left_file.name,
                        content=left_file.getvalue(),
                        content_type=left_file.type or "image/jpeg",
                    )
                st.info("Left photo uploaded")

            if right_file is not None:
                with st.spinner("Uploading right photo…"):
                    client.upload_photo(
                        individual_id,
                        "right",
                        filename=right_file.name,
                        content=right_file.getvalue(),
                        content_type=right_file.type or "image/jpeg",
                    )
                st.info("Right photo uploaded")

            st.session_state["last_individual_id"] = str(individual_id)
            if from_match and pending and pending.get("turtle_id") is None:
                _confirm_pending_log(
                    turtle_id=str(individual_id),
                    identification_method=IdentificationMethod.NEW_INDIVIDUAL.value,
                    match_confidence=None,
                )
            st.json(client.get_individual(individual_id))
        except Exception as exc:
            _show_error(exc)


def tab_gallery() -> None:
    st.subheader("Gallery")
    filter_species = st.selectbox("Filter species", ["(all)"] + SPECIES)
    search = st.text_input("Search name")
    if st.button("Refresh", use_container_width=True):
        client = _client()
        try:
            data = client.list_individuals(
                species=None if filter_species == "(all)" else filter_species,
                q=search or None,
            )
            st.session_state["gallery"] = data
        except Exception as exc:
            _show_error(exc)

    data = st.session_state.get("gallery")
    if not data:
        st.info("Click Refresh to load individuals.")
        return

    st.caption(f"{data['total']} individual(s)")
    client = _client()
    for item in data["items"]:
        with st.expander(f"{item['name']} — {item['species']} ({item['id']})", expanded=False):
            c1, c2, c3 = st.columns([1, 1, 2])
            with c1:
                _photo_column(client, UUID(item["id"]), "left", "Left")
            with c2:
                _photo_column(client, UUID(item["id"]), "right", "Right")
            with c3:
                st.json(item)
                if st.button("Delete", key=f"del-{item['id']}"):
                    try:
                        client.delete_individual(UUID(item["id"]))
                        st.warning("Deleted — refresh gallery")
                    except Exception as exc:
                        _show_error(exc)


def _confidence_band(result: dict, top: dict) -> str:
    return confidence_band_label(
        gallery_size=int(result.get("gallery_size", 0)),
        confidence_percent=int(top.get("confidence_percent", round(top.get("confidence", 0) * 100))),
        above_threshold=bool(top.get("above_threshold")),
    )


def _match_state(value: str | None) -> MatchState:
    try:
        return MatchState(value or MatchState.REVIEW.value)
    except ValueError:
        return MatchState.REVIEW


def _opposite_side(side: str) -> TurtleSide:
    return TurtleSide.RIGHT if side == TurtleSide.LEFT.value else TurtleSide.LEFT


def _confidence_percent(cand: dict) -> int:
    if cand.get("confidence_percent") is not None:
        return int(cand["confidence_percent"])
    return round(float(cand.get("confidence", 0.0)) * 100)


def _pending_log_panel() -> None:
    st.subheader("Pending encounter")
    pending = st.session_state.get("pending_log")
    place = st.text_input("Place name", value="Match session", key="pending_place_name")
    if pending is None:
        st.caption("Create a pending log (`turtle_id` null) before confirming a match.")
        if st.button("Start encounter", use_container_width=True):
            try:
                _ensure_pending_log(_client(), place_name=place)
                st.rerun()
            except Exception as exc:
                _show_error(exc)
        return
    assigned = pending.get("turtle_id")
    if assigned:
        st.success(f"Identified · log `{pending['id']}` → `{assigned}`")
        if st.button("Start new encounter", use_container_width=True):
            st.session_state.pop("pending_log", None)
            st.session_state.pop("last_pair", None)
            st.session_state.pop("last_match", None)
            st.rerun()
        return
    st.info(f"Pending log `{pending['id']}` — confirm via PATCH, not a second POST.")
    if st.button("Discard pending log", use_container_width=True):
        st.session_state.pop("pending_log", None)
        st.rerun()


def _ensure_pending_log(client: ApiClient, *, place_name: str) -> dict:
    existing = st.session_state.get("pending_log")
    if existing and existing.get("turtle_id") is None:
        return existing
    payload = {
        "id": str(uuid4()),
        "turtle_id": None,
        "timestamp": datetime.now(UTC).isoformat(),
        "place_name": place_name or "Match session",
        "status_kind": "sighting",
    }
    created = client.create_log(payload)
    st.session_state["pending_log"] = created
    return created


def _confirm_pending_log(
    *,
    turtle_id: str,
    identification_method: str,
    match_confidence: float | None,
) -> None:
    pending = st.session_state.get("pending_log")
    if pending is None:
        st.warning("Create a pending log first (Match tab).")
        return
    try:
        body: dict = {
            "turtle_id": turtle_id,
            "identification_method": identification_method,
        }
        if match_confidence is not None:
            body["match_confidence"] = match_confidence
        updated = _client().patch_log(UUID(pending["id"]), body)
        st.session_state["pending_log"] = updated
        st.success(f"Assigned log {updated['id']} via {identification_method}.")
    except Exception as exc:
        _show_error(exc)


def _query_payload(uploaded, side: str) -> dict:
    return {
        "side": side,
        "content": uploaded.getvalue(),
        "filename": uploaded.name,
        "content_type": uploaded.type or "image/jpeg",
    }


def _show_query_image(query: dict | None, caption: str) -> None:
    if query is None:
        st.info("Re-run match to keep this query photo.")
        return
    st.image(query["content"], caption=caption, use_container_width=True)


def _show_gallery_photo(individual_id: str, side: str, caption: str) -> None:
    fetched = _client().fetch_photo(UUID(individual_id), side)
    if fetched:
        st.image(fetched[0], caption=caption, use_container_width=True)
        return
    st.info("No gallery photo")


def _overlay_png(query: dict | None, cand: dict | None, *, cache_key: str) -> bytes | None:
    if query is None or cand is None or not cand.get("matched_photo_side"):
        return None
    if cache_key in st.session_state:
        return st.session_state[cache_key]
    overlay_fn = getattr(_client(), "match_overlay", None)
    if overlay_fn is None:
        st.error("Streamlit is stale — restart `streamlit run scripts/test_ui/app.py`.")
        return None
    try:
        png = overlay_fn(
            side=query["side"],
            candidate_individual_id=UUID(cand["individual_id"]),
            candidate_side=cand["matched_photo_side"],
            content=query["content"],
            filename=query["filename"],
            content_type=query["content_type"],
        )
    except Exception as exc:
        _show_error(exc)
        return None
    st.session_state[cache_key] = png
    return png


def _candidate_title(cand: dict, *, extra: str = "") -> str:
    name = cand.get("name") or cand["individual_id"][:8]
    pct = _confidence_percent(cand)
    threshold = " ✓" if cand.get("above_threshold") else ""
    local = cand.get("local_match")
    local_bit = f" · local={local}" if local is not None else ""
    return (
        f"#{cand['rank']} · {name} · {cand.get('species', '')} · "
        f"{pct}% sep.{local_bit}{threshold}{extra}"
    )


def _confirm_candidate_button(
    cand: dict,
    *,
    method: str,
    key: str,
    primary: bool = False,
) -> None:
    pending = st.session_state.get("pending_log")
    disabled = pending is None or pending.get("turtle_id") is not None
    name = cand.get("name") or cand["individual_id"][:8]
    if st.button(
        f"Confirm {name}",
        key=key,
        use_container_width=True,
        disabled=disabled,
        type="primary" if primary else "secondary",
    ):
        _confirm_pending_log(
            turtle_id=cand["individual_id"],
            identification_method=method,
            match_confidence=float(cand.get("confidence", 0.0)),
        )


def _paired_gallery_side(cand: dict) -> str:
    if cand.get("matched_photo_side"):
        return cand["matched_photo_side"]
    photos = cand.get("photos") or {}
    left = photos.get("left")
    right = photos.get("right")
    if left:
        return TurtleSide.LEFT.value
    if right:
        return TurtleSide.RIGHT.value
    return TurtleSide.LEFT.value


def _render_candidate_list(
    result: dict,
    query: dict | None,
    *,
    key_prefix: str,
    auto_threads: bool = True,
    preselect_rank1: bool = False,
    confirm_rank1_as_photo_match: bool = False,
    visible_limit: int = DEFAULT_CANDIDATE_LIMIT,
) -> None:
    candidates = list(result.get("candidates") or [])
    if not candidates:
        st.warning("No candidates returned.")
        return
    client = _client()
    for cand in candidates[:visible_limit]:
        name = cand.get("name") or cand["individual_id"][:8]
        expand = preselect_rank1 and cand["rank"] == 1
        extra = " · sides agree" if cand.get("agreed") else ""
        with st.expander(_candidate_title(cand, extra=extra), expanded=expand):
            left, right = st.columns(2)
            side = _paired_gallery_side(cand)
            with left:
                st.caption("Query")
                _show_query_image(query, "Query")
            with right:
                st.caption(f"{name} · {side}")
                _show_gallery_photo(cand["individual_id"], side, f"{name}")

            is_rank1 = cand["rank"] == 1
            method = (
                IdentificationMethod.PHOTO_MATCH.value
                if is_rank1 and confirm_rank1_as_photo_match
                else IdentificationMethod.MANUAL.value
            )
            _confirm_candidate_button(
                cand,
                method=method,
                key=f"confirm-{key_prefix}-{cand['individual_id']}",
                primary=is_rank1 and confirm_rank1_as_photo_match,
            )

            show_threads = st.button(
                "Show XFeat threads",
                key=f"threads-{key_prefix}-{cand['individual_id']}",
                use_container_width=True,
            )
            overlay_side = cand.get("matched_photo_side")
            if (
                overlay_side
                and (show_threads or (auto_threads and cand["rank"] == 1))
                and query is not None
            ):
                cache_key = f"overlay-{key_prefix}-{cand['individual_id']}-{overlay_side}"
                if cache_key not in st.session_state:
                    overlay_fn = getattr(client, "match_overlay", None)
                    if overlay_fn is None:
                        st.error("Streamlit is stale — restart `streamlit run scripts/test_ui/app.py`.")
                    else:
                        try:
                            with st.spinner("Drawing XFeat match threads…"):
                                st.session_state[cache_key] = overlay_fn(
                                    side=query["side"],
                                    candidate_individual_id=UUID(cand["individual_id"]),
                                    candidate_side=overlay_side,
                                    content=query["content"],
                                    filename=query["filename"],
                                    content_type=query["content_type"],
                                )
                        except Exception as exc:
                            _show_error(exc)
                png = st.session_state.get(cache_key)
                if png:
                    st.image(
                        png,
                        caption="XFeat LighterGlue threads (512×512 matcher crop)",
                        use_container_width=True,
                    )
            st.caption("Badge is rival-margin separation from the next candidate — not P(correct).")
            st.json(cand)


def _render_match_result(
    result: dict,
    query: dict | None,
    *,
    key_prefix: str,
    auto_threads: bool = True,
    visible_limit: int = DEFAULT_CANDIDATE_LIMIT,
) -> None:
    state = _match_state(result.get("match_state"))
    top = result["candidates"][0] if result.get("candidates") else None
    name = (top.get("name") if top else None) or None
    banner = single_match_banner(state, name=name)
    query_side = (query or {}).get("side") or result.get("query", {}).get("side")
    opposite = _opposite_side(query_side) if query_side else None
    cta = single_primary_cta(state, name=name, opposite_side=opposite)

    if state is MatchState.LIKELY_MATCH:
        st.success(banner)
    elif state is MatchState.REVIEW:
        st.warning(banner)
    else:
        st.error(banner)

    if top is not None:
        band = _confidence_band(result, top)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Gallery size", result["gallery_size"])
        m2.metric("Shortlist size", result["shortlist_size"])
        m3.metric("match_state", state.value)
        m4.metric(f"{_confidence_percent(top)}% sep.", band)
        st.progress(min(max(float(top["confidence"]), 0.0), 1.0))
        st.caption(
            f"Method: `{result['method']}` · flipped: `{result['query']['flipped']}` · "
            f"has_match=`{result.get('has_match')}` — "
            "separation badge is fused vs the next-best turtle, not match probability."
        )

    st.info(f"Primary CTA: **{cta}**")
    if state is not MatchState.LIKELY_MATCH:
        st.caption("Do not create a new individual from a single photo — add the opposite side first.")
        if st.button("Go to Match pair (add opposite side)", key=f"{key_prefix}-add-opposite"):
            if query_side:
                st.session_state["pair_side_a"] = query_side
                st.session_state["pair_side_b"] = _opposite_side(query_side).value
            st.session_state["hint_add_opposite"] = True

    _render_candidate_list(
        result,
        query,
        key_prefix=key_prefix,
        auto_threads=auto_threads,
        preselect_rank1=state is MatchState.LIKELY_MATCH,
        confirm_rank1_as_photo_match=state is MatchState.LIKELY_MATCH,
        visible_limit=visible_limit,
    )


def tab_match() -> None:
    st.subheader("Match one photo")
    st.caption(
        "MiewID + XFeat LighterGlue CalShortlist — gallery must be indexed (photos uploaded with ML enabled). "
        "Default list is 3 cards; expand to 5 if needed."
    )

    side = st.selectbox("Query side", SIDES, index=0)
    limit = st.radio(
        "Candidate cards",
        [DEFAULT_CANDIDATE_LIMIT, EXPANDED_CANDIDATE_LIMIT],
        index=0,
        horizontal=True,
        key="single_limit",
        help="Send limit=3 by default. Ranks 4–5 add recall on some packs only.",
    )
    query_file = st.file_uploader("Query photo", type=["jpg", "jpeg", "png", "webp"], key="match_query")
    if query_file is not None:
        st.image(query_file.getvalue(), caption="Query preview", width=240)

    if st.button("Run match", type="primary", use_container_width=True):
        if query_file is None:
            st.warning("Upload a query photo first.")
            return
        client = _client()
        try:
            _ensure_pending_log(
                client,
                place_name=st.session_state.get("pending_place_name", "Match session"),
            )
            with st.spinner("Running CalShortlist (MiewID shortlist → XFeat LighterGlue → fusion)…"):
                result = client.match_photo(
                    side=side,
                    content=query_file.getvalue(),
                    filename=query_file.name,
                    content_type=query_file.type or "image/jpeg",
                    limit=int(limit),
                )
            st.session_state["last_match"] = result
            st.session_state["last_query"] = _query_payload(query_file, side)
        except Exception as exc:
            _show_error(exc)

    result = st.session_state.get("last_match")
    if not result:
        return
    _render_match_result(
        result,
        st.session_state.get("last_query"),
        key_prefix="single",
        visible_limit=int(limit),
    )


def tab_match_pair() -> None:
    st.subheader("Match two photos")
    st.caption(
        "Each photo is searched on its own. Pre-select only when sides agree and pair "
        "match_state is likely_match. Disagree shows both rank-1s with no default."
    )
    if st.session_state.get("hint_add_opposite"):
        last = st.session_state.get("last_query")
        if last:
            st.info(
                f"Last single query was **{last['side']}**. Upload that photo as A and the "
                f"**{_opposite_side(last['side']).value}** profile as B, then run pair match."
            )

    limit = st.radio(
        "Candidate cards",
        [DEFAULT_CANDIDATE_LIMIT, EXPANDED_CANDIDATE_LIMIT],
        index=0,
        horizontal=True,
        key="pair_limit",
    )
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**Photo A**")
        side_a = st.selectbox("Side", SIDES, index=0, key="pair_side_a")
        file_a = st.file_uploader("Upload A", type=["jpg", "jpeg", "png", "webp"], key="match_query_a")
        if file_a is not None:
            st.image(file_a.getvalue(), caption="A", use_container_width=True)
    with col_b:
        st.markdown("**Photo B**")
        side_b = st.selectbox("Side", SIDES, index=1 if SIDES[0] == "left" else 0, key="pair_side_b")
        file_b = st.file_uploader("Upload B", type=["jpg", "jpeg", "png", "webp"], key="match_query_b")
        if file_b is not None:
            st.image(file_b.getvalue(), caption="B", use_container_width=True)

    if st.button("Run pair match", type="primary", use_container_width=True):
        if file_a is None or file_b is None:
            st.warning("Upload both photos first.")
            return
        client = _client()
        match_pair = getattr(client, "match_photo_pair", None)
        if match_pair is None:
            st.error("Streamlit is stale — restart `streamlit run scripts/test_ui/app.py`.")
            return
        try:
            _ensure_pending_log(
                client,
                place_name=st.session_state.get("pending_place_name", "Match session"),
            )
            with st.spinner("Matching both photos against the gallery (about 2× a single match)…"):
                pair = match_pair(
                    side_a=side_a,
                    side_b=side_b,
                    content_a=file_a.getvalue(),
                    filename_a=file_a.name,
                    content_type_a=file_a.type or "image/jpeg",
                    content_b=file_b.getvalue(),
                    filename_b=file_b.name,
                    content_type_b=file_b.type or "image/jpeg",
                    limit=int(limit),
                )
            st.session_state["last_pair"] = pair
            st.session_state["last_query_a"] = _query_payload(file_a, side_a)
            st.session_state["last_query_b"] = _query_payload(file_b, side_b)
            st.session_state["hint_add_opposite"] = False
        except Exception as exc:
            _show_error(exc)

    pair = st.session_state.get("last_pair")
    if not pair:
        return

    query_a = st.session_state.get("last_query_a")
    query_b = st.session_state.get("last_query_b")
    top_a = pair["photo_a"]["candidates"][0] if pair["photo_a"]["candidates"] else None
    top_b = pair["photo_b"]["candidates"][0] if pair["photo_b"]["candidates"] else None
    state = _match_state(pair.get("match_state"))
    agreed = bool(pair.get("agreed"))
    name = pair.get("name")
    banner = pair_match_banner(agreed=agreed, match_state=state, name=name)
    cta = pair_primary_cta(agreed=agreed, match_state=state, name=name)
    can_create = allow_new_individual(has_pair_result=True, pair_match_state=state)

    if not agreed:
        st.warning(f"{banner} — suggestion only. Pick manually.")
    elif state is MatchState.LIKELY_MATCH:
        st.success(banner)
    elif state is MatchState.REVIEW:
        st.warning(banner)
    else:
        st.error(banner)

    st.info(f"Primary CTA: **{cta}** · has_match=`{pair.get('has_match')}`")

    pct = int(pair.get("confidence_percent", round(float(pair.get("confidence", 0.0)) * 100)))
    band = confidence_band_label(
        gallery_size=max(
            int(pair["photo_a"].get("gallery_size", 0)),
            int(pair["photo_b"].get("gallery_size", 0)),
        ),
        confidence_percent=pct,
        above_threshold=state is MatchState.LIKELY_MATCH,
    )
    m1, m2, m3 = st.columns(3)
    m1.metric("match_state", state.value)
    m2.metric("Species", pair.get("species") or "—")
    m3.metric(f"{pct}% sep.", band)
    st.progress(min(max(float(pair.get("confidence", 0.0)), 0.0), 1.0))
    st.caption("Pair badge is rival-margin separation (combined only when sides agree) — not P(correct).")

    if not agreed:
        left, right = st.columns(2)
        with left:
            st.markdown(f"**A rank-1:** {(top_a or {}).get('name') or '—'}")
            _show_query_image(query_a, "A")
            if top_a:
                _show_gallery_photo(
                    top_a["individual_id"],
                    top_a["matched_photo_side"],
                    top_a.get("name") or "A",
                )
        with right:
            st.markdown(f"**B rank-1:** {(top_b or {}).get('name') or '—'}")
            _show_query_image(query_b, "B")
            if top_b:
                _show_gallery_photo(
                    top_b["individual_id"],
                    top_b["matched_photo_side"],
                    top_b.get("name") or "B",
                )
    elif pair.get("individual_id") and (top_a or top_b):
        winner = top_a if top_a and top_a["individual_id"] == pair["individual_id"] else top_b
        left, mid, right = st.columns(3)
        with left:
            st.caption(f"Photo A · {query_a['side'] if query_a else ''}")
            _show_query_image(query_a, "A")
        with mid:
            st.caption(f"Gallery · {name or 'winner'}")
            if winner:
                _show_gallery_photo(pair["individual_id"], winner["matched_photo_side"], name or "winner")
        with right:
            st.caption(f"Photo B · {query_b['side'] if query_b else ''}")
            _show_query_image(query_b, "B")
    else:
        st.warning("No rank-1 prediction from either photo.")
        left, right = st.columns(2)
        with left:
            st.caption("Photo A")
            _show_query_image(query_a, "A")
        with right:
            st.caption("Photo B")
            _show_query_image(query_b, "B")

    if can_create:
        st.markdown("**New individual** is available — pair match_state is not likely_match.")
        st.caption("Open the New individual tab, save the profile, and the pending log is PATCHed.")
    else:
        st.caption("New individual stays hidden until a paired result is not likely_match.")

    st.markdown("**Merged candidates**")
    _render_candidate_list(
        pair,
        query_a or query_b,
        key_prefix="pair-merged",
        auto_threads=False,
        preselect_rank1=agreed and state is MatchState.LIKELY_MATCH,
        confirm_rank1_as_photo_match=agreed and state is MatchState.LIKELY_MATCH,
        visible_limit=int(limit),
    )

    st.markdown("**XFeat threads**")
    st.caption("Query (left of each strip) ↔ gallery rank-1 (right) — LighterGlue lines on the 512×512 crop.")
    with st.spinner("Drawing XFeat threads for both photos…"):
        png_a = _overlay_png(
            query_a,
            top_a,
            cache_key=f"overlay-pair-a-{top_a['individual_id'] if top_a else 'none'}",
        )
        png_b = _overlay_png(
            query_b,
            top_b,
            cache_key=f"overlay-pair-b-{top_b['individual_id'] if top_b else 'none'}",
        )
    thread_a, thread_b = st.columns(2)
    with thread_a:
        label_a = (top_a.get("name") if top_a else None) or "rank-1"
        st.caption(f"A ↔ {label_a}")
        if png_a:
            st.image(png_a, use_container_width=True)
        else:
            st.info("No overlay for photo A")
    with thread_b:
        label_b = (top_b.get("name") if top_b else None) or "rank-1"
        st.caption(f"B ↔ {label_b}")
        if png_b:
            st.image(png_b, use_container_width=True)
        else:
            st.info("No overlay for photo B")

    with st.expander("Per-side diagnostics", expanded=False):
        left, right = st.columns(2)
        with left:
            st.markdown(f"**Photo A** · `{pair['photo_a'].get('match_state')}`")
            _render_candidate_list(
                pair["photo_a"],
                query_a,
                key_prefix="pair-a",
                auto_threads=False,
                visible_limit=int(limit),
            )
        with right:
            st.markdown(f"**Photo B** · `{pair['photo_b'].get('match_state')}`")
            _render_candidate_list(
                pair["photo_b"],
                query_b,
                key_prefix="pair-b",
                auto_threads=False,
                visible_limit=int(limit),
            )


def main() -> None:
    st.title("Turtle Identification — Test UI")
    st.caption("Dev harness for Individuals CRUD and MiewID + LighterGlue matching.")

    with st.sidebar:
        st.header("Settings")
        st.session_state["api_base"] = st.text_input(
            "API base URL",
            value=st.session_state.get("api_base", DEFAULT_API),
        )
        st.markdown("---")
        _pending_log_panel()
        st.markdown("---")
        st.markdown(
            "**Start API:**\n\n"
            "```bash\n"
            "./scripts/run.sh\n"
            "```"
        )
        st.markdown(
            "**Run this UI:**\n\n"
            "```bash\n"
            "uv run streamlit run scripts/test_ui/app.py\n"
            "```"
        )

    tabs = st.tabs(["Status", "New individual", "Gallery", "Match", "Match pair"])
    with tabs[0]:
        tab_status()
    with tabs[1]:
        tab_new_individual()
    with tabs[2]:
        tab_gallery()
    with tabs[3]:
        tab_match()
    with tabs[4]:
        tab_match_pair()


if __name__ == "__main__":
    main()
