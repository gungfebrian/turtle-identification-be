"""Streamlit dev UI for Individuals + Match API."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from uuid import UUID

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

st.set_page_config(page_title="Turtle ID Test UI", page_icon="🐢", layout="wide")

DEFAULT_API = "http://localhost:8000"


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
    st.caption("Mirrors the iOS Save flow: create profile, then upload left/right photos.")

    name = st.text_input("Name", value="Turtle #001")
    species = st.selectbox("Species", SPECIES, index=SPECIES.index("green"))
    sex = st.selectbox("Sex", SEX, index=SEX.index("unknown"))
    left_file = st.file_uploader("Left photo", type=["jpg", "jpeg", "png", "webp"], key="new_left")
    right_file = st.file_uploader("Right photo", type=["jpg", "jpeg", "png", "webp"], key="new_right")

    if st.button("Save", type="primary", use_container_width=True):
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
    if result["gallery_size"] <= 1:
        return "Only turtle in gallery"
    if top["above_threshold"] and top["confidence"] >= 0.7:
        return "High"
    if top["above_threshold"] and top["confidence"] >= 0.4:
        return "Medium"
    return "Low — review"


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
    if query is None or cand is None:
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


def _render_candidate_list(
    result: dict,
    query: dict | None,
    *,
    key_prefix: str,
    auto_threads: bool = True,
) -> None:
    if not result.get("candidates"):
        st.warning("No candidates returned.")
        return
    client = _client()
    for cand in result["candidates"]:
        name = cand.get("name") or cand["individual_id"][:8]
        title = (
            f"#{cand['rank']} · {name} · {cand.get('species', '')} · "
            f"{cand['confidence']:.0%} · local={cand['local_match']}"
            f"{' ✓' if cand['above_threshold'] else ''}"
        )
        with st.expander(title, expanded=cand["rank"] == 1):
            left, right = st.columns(2)
            with left:
                st.caption("Query")
                _show_query_image(query, "Query")
            with right:
                st.caption(f"{name} · {cand['matched_photo_side']}")
                _show_gallery_photo(cand["individual_id"], cand["matched_photo_side"], f"{name}")

            show_threads = st.button(
                "Show XFeat threads",
                key=f"threads-{key_prefix}-{cand['individual_id']}",
                use_container_width=True,
            )
            if (show_threads or (auto_threads and cand["rank"] == 1)) and query is not None:
                cache_key = f"overlay-{key_prefix}-{cand['individual_id']}-{cand['matched_photo_side']}"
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
                                    candidate_side=cand["matched_photo_side"],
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
            st.json(cand)


def _render_match_result(
    result: dict,
    query: dict | None,
    *,
    key_prefix: str,
    auto_threads: bool = True,
) -> None:
    if not result["candidates"]:
        st.warning("No candidates returned.")
        return

    top = result["candidates"][0]
    band = _confidence_band(result, top)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Gallery size", result["gallery_size"])
    m2.metric("Shortlist size", result["shortlist_size"])
    m3.metric("Top match", top.get("name") or top["individual_id"][:8], band)
    m4.metric("Top confidence", f"{top['confidence']:.0%}")
    st.progress(min(max(top["confidence"], 0.0), 1.0))
    st.caption(
        f"Method: `{result['method']}` · flipped: `{result['query']['flipped']}` — "
        "per-photo confidence is fused vs the next-best turtle."
    )
    _render_candidate_list(result, query, key_prefix=key_prefix, auto_threads=auto_threads)


def tab_match() -> None:
    st.subheader("Match one photo")
    st.caption("MiewID + XFeat LighterGlue CalShortlist — gallery must be indexed (photos uploaded with ML enabled).")

    side = st.selectbox("Query side", SIDES, index=0)
    limit = st.slider("Result limit", min_value=1, max_value=20, value=5, key="single_limit")
    query_file = st.file_uploader("Query photo", type=["jpg", "jpeg", "png", "webp"], key="match_query")
    if query_file is not None:
        st.image(query_file.getvalue(), caption="Query preview", width=240)

    if st.button("Run match", type="primary", use_container_width=True):
        if query_file is None:
            st.warning("Upload a query photo first.")
            return
        client = _client()
        try:
            with st.spinner("Running CalShortlist (MiewID shortlist → XFeat LighterGlue → fusion)…"):
                result = client.match_photo(
                    side=side,
                    content=query_file.getvalue(),
                    filename=query_file.name,
                    content_type=query_file.type or "image/jpeg",
                    limit=limit,
                )
            st.session_state["last_match"] = result
            st.session_state["last_query"] = _query_payload(query_file, side)
        except Exception as exc:
            _show_error(exc)

    result = st.session_state.get("last_match")
    if not result:
        return
    _render_match_result(result, st.session_state.get("last_query"), key_prefix="single")


def tab_match_pair() -> None:
    st.subheader("Match two photos")
    st.caption(
        "Each photo is searched on its own. If both rank the same turtle first, confidence is combined. "
        "If they disagree, the API keeps the stronger rank-1 as a suggestion."
    )

    limit = st.slider("Result limit", min_value=1, max_value=20, value=5, key="pair_limit")
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**Photo A**")
        side_a = st.selectbox("Side", SIDES, index=0, key="pair_side_a")
        file_a = st.file_uploader("Upload A", type=["jpg", "jpeg", "png", "webp"], key="match_query_a")
        if file_a is not None:
            st.image(file_a.getvalue(), caption="A", use_container_width=True)
    with col_b:
        st.markdown("**Photo B**")
        side_b = st.selectbox("Side", SIDES, index=0, key="pair_side_b")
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
                    limit=limit,
                )
            st.session_state["last_pair"] = pair
            st.session_state["last_query_a"] = _query_payload(file_a, side_a)
            st.session_state["last_query_b"] = _query_payload(file_b, side_b)
        except Exception as exc:
            _show_error(exc)

    pair = st.session_state.get("last_pair")
    if not pair:
        return

    query_a = st.session_state.get("last_query_a")
    query_b = st.session_state.get("last_query_b")
    top_a = pair["photo_a"]["candidates"][0] if pair["photo_a"]["candidates"] else None
    top_b = pair["photo_b"]["candidates"][0] if pair["photo_b"]["candidates"] else None
    picked_id = pair.get("individual_id")
    winner = None
    if picked_id is not None:
        if top_a is not None and top_a["individual_id"] == picked_id:
            winner = top_a
        elif top_b is not None:
            winner = top_b

    if picked_id is not None and winner is not None:
        name = pair.get("name") or winner["individual_id"][:8]
        if pair["agreed"]:
            st.success(f"Both photos ranked **{name}** first.")
            conf_label = "Combined confidence"
        else:
            st.warning(f"Sides disagreed — using the stronger rank-1: **{name}**.")
            conf_label = "Rank-1 confidence"
        band = "High" if pair["agreed"] and pair["confidence"] >= 0.7 else (
            "Medium" if pair["confidence"] >= 0.4 else "Low"
        )
        m1, m2, m3 = st.columns(3)
        m1.metric("Turtle", name)
        m2.metric("Species", pair.get("species") or "—")
        m3.metric(conf_label, f"{pair['confidence']:.0%}", band)
        st.progress(min(max(pair["confidence"], 0.0), 1.0))

        left, mid, right = st.columns(3)
        with left:
            st.caption(f"Photo A · {query_a['side'] if query_a else ''}")
            _show_query_image(query_a, "A")
        with mid:
            st.caption(f"Gallery · {name}")
            _show_gallery_photo(picked_id, winner["matched_photo_side"], name)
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

    st.markdown("---")
    left, right = st.columns(2)
    with left:
        st.markdown("**Photo A candidates**")
        _render_candidate_list(pair["photo_a"], query_a, key_prefix="pair-a", auto_threads=False)
    with right:
        st.markdown("**Photo B candidates**")
        _render_candidate_list(pair["photo_b"], query_b, key_prefix="pair-b", auto_threads=False)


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
        st.markdown(
            "**Start API:**\n\n"
            "```bash\n"
            "./scripts/dev-up.sh\n"
            "uv run alembic upgrade head\n"
            "PYTHONPATH=. uv run python scripts/fit_miewid_calibrators.py\n"
            "ML_MODELS_ENABLED=true uv run uvicorn app.main:app --reload\n"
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
