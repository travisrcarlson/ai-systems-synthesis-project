"""Guided Tour: ten stops, from the season's map to its evaluation and the public summary (Inside the twin, restricted).

Draws all ten stops immediately without waiting for the 2-minute season rebuild, then warms
the cached twin bundle at the very end of the page so subsequent stops open right away.
Shows no result from the Evaluation screen and reads no evaluation or replay files.
"""
from pathlib import Path

import streamlit as st

from loaders import (
    get_twin_bundle,
    nav_to_dossier_review,
    nav_to_evaluation,
    nav_to_log_zone,
    nav_to_overview_week,
    nav_to_plan_section,
    nav_to_public_section,
    peek_twin_bundle,
    restricted_header,
)

TOUR_STOPS = [
    {
        "title": "1. The season on the map",
        "text": "See the 15 pilot municipalities in week 30, with the risk model's chances beside each area's land release status.",
        "button": "Open Overview (Week 30)",
        "on_click": nav_to_overview_week,
        "args": (30,),
    },
    {
        "title": "2. The first plan beside the rule of thumb",
        "text": "Compare the week-1 integer programme with the rule of thumb, which works the zones with the most expected mine areas first.",
        "button": "Open Plan vs. Rule of Thumb",
        "on_click": nav_to_plan_section,
        "args": ("⚖️ Optimised Plan vs. Rule of Thumb",),
    },
    {
        "title": "3. One zone, from survey to declared free",
        "text": "Trace SAB-Z02 through the single operational log, from its survey task order to its declaration as free.",
        "button": "Open SAB-Z02 Story",
        "on_click": nav_to_log_zone,
        "args": ("SAB-Z02",),
    },
    {
        "title": "4. One sign-off sheet",
        "text": "Read the dossier review and sign-off sheet for SAB-0246 (week 30, visit 1), with its evidence register and rule check.",
        "button": "Open SAB-0246 Sign-Off Sheet",
        "on_click": nav_to_dossier_review,
        "args": (30, "SAB-0246", 1),
    },
    {
        "title": "5. The five goals",
        "text": "Review the paper's summary table (Table 1) on the Evaluation screen.",
        "button": "Open Five Goals (Table 1)",
        "on_click": nav_to_evaluation,
        "args": ("five_goals",),
    },
    {
        "title": "6. Expected and actual mine areas",
        "text": "Compare the mine areas the risk model expected at the start of the season with RELand's labels, in each of the 15 municipalities.",
        "button": "Open Expected vs. Actual",
        "on_click": nav_to_evaluation,
        "args": ("expected_actual",),
    },
    {
        "title": "7. What the expert review caught",
        "text": "Inspect the domain expert's judgement on SAB-0214 alongside the saved dossier review.",
        "button": "Open SAB-0214 Review",
        "on_click": nav_to_evaluation,
        "args": ("expert_audit", "SAB-0214"),
    },
    {
        "title": "8. When things go wrong",
        "text": "Inspect how the twin responded when faults and shocks were injected into the simulated season.",
        "button": "Open Injected Scenarios",
        "on_click": nav_to_evaluation,
        "args": ("scenarios",),
    },
    {
        "title": "9. Two fixes, tested",
        "text": "See the Evaluation view for stricter cancellation rules and forecast interval corrections across 140 seasons.",
        "button": "Open Two Fixes Tested",
        "on_click": nav_to_evaluation,
        "args": ("two_fixes",),
    },
    {
        "title": "10. What the public would see",
        "text": "Open the municipal overview board built solely from open layers, with no zones, areas, teams, or coordinates.",
        "button": "Open Public Overview Board",
        "on_click": nav_to_public_section,
        "args": ("🗺️ Municipal Overview Board",),
    },
]


def render_guided_tour(root: Path) -> None:
    restricted_header(
        "Guided Tour",
        "Ten stops, from the season's map to its evaluation and the public summary. This screen names one zone "
        "(SAB-Z02) and two areas (SAB-0246, SAB-0214), so it stays inside the twin. No Evaluation results are shown here.",
    )
    st.markdown(
        "Use the buttons below to step through the simulated season in order. "
        "Each stop opens the right screen and view directly."
    )

    for idx in range(0, len(TOUR_STOPS), 2):
        cols = st.columns(2)
        for col, offset in zip(cols, (0, 1)):
            stop_num = idx + offset + 1
            stop = TOUR_STOPS[idx + offset]
            with col:
                with st.container(border=True):
                    st.markdown(f"#### {stop['title']}")
                    st.write(stop["text"])
                    st.button(
                        stop["button"],
                        key=f"tour_stop_{stop_num}",
                        width="stretch",
                        on_click=stop["on_click"],
                        args=stop["args"],
                    )

    st.divider()
    if peek_twin_bundle(root) is None:
        note = st.empty()
        note.caption("Loading the saved season, so that every stop opens at once…")
        get_twin_bundle(root)
        note.empty()
        st.success("Season loaded. Every stop above will now open immediately.")
    else:
        st.caption("Season already loaded in memory — every stop above opens immediately.")
