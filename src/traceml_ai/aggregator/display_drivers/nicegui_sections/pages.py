"""Dashboard pages: context strip, then the sections the profile owns."""

from nicegui import app, ui

from traceml_ai.aggregator.display_drivers.layout import (
    CONTEXT_LAYOUT,
    MODEL_COMBINED_LAYOUT,
    MODEL_DIAGNOSTICS_LAYOUT,
    MODEL_MEMORY_LAYOUT,
    PROCESS_LAYOUT,
    SYSTEM_LAYOUT,
)

from . import theme
from .context_section import (
    build_context_section,
    resolve_run_identity,
    sections_for_profile,
    update_context_section,
)
from .model_combined_section import (
    build_model_combined_section,
    update_model_combined_section,
)
from .model_diagnostics_section import (
    build_model_diagnostics_section,
    update_model_diagnostics_section,
)
from .process_section import build_process_section, update_process_section
from .step_memory_section import (
    build_step_memory_section,
    update_step_memory_section,
)
from .system_section import build_system_section, update_system_section


def _cell(flex: str):
    return ui.element("div").style(
        f"flex:{flex}; min-width:300px; display:flex; flex-direction:column;"
    )


def define_pages(cls):
    """Attach the NiceGUI pages: context strip, then the profile's sections."""
    theme.register_static_fonts(app)
    profile = str(getattr(cls._settings, "profile", "run") or "run")
    deep_enabled = profile == "deep"
    shown = sections_for_profile(profile)
    identity = resolve_run_identity(cls._settings)

    @ui.page("/")
    def main_page():
        ui.add_head_html(theme.head_html())
        with (
            ui.column()
            .classes("w-full")
            .style(
                "gap:16px; padding:22px 26px; max-width:1380px; margin:0 auto;"
            )
        ):
            # Row 1: one panel the page frames. Run information takes the
            # full width; Diagnostics sits under it, behind a divider, its
            # entries in up to two columns. Whether Diagnostics shows follows
            # the profile, not whether data has arrived: a watch session has
            # no step loop, so run information is the whole panel.
            with (
                ui.element("div")
                .classes("glass reveal w-full tml-runpanel")
                .style("min-width:0;")
            ):
                with ui.element("div").classes("tml-runpanel-part"):
                    strip = build_context_section(
                        identity,
                        cls.register_staleness_label,
                        show_layers=deep_enabled,
                        sampler_interval_s=getattr(
                            cls._settings, "sampler_interval_sec", None
                        ),
                        framed=False,
                    )
                if "model_diagnostics" in shown:
                    with ui.element("div").classes("tml-runpanel-part"):
                        diag_cards = build_model_diagnostics_section(
                            framed=False
                        )
                        cls.subscribe_layout(
                            MODEL_DIAGNOSTICS_LAYOUT,
                            diag_cards,
                            update_model_diagnostics_section,
                        )
            cls.subscribe_layout(CONTEXT_LAYOUT, strip, update_context_section)

            if "model_combined" in shown:
                # Row 2: hero (Step Time summary + phase tree). A watch session
                # has no step loop, so no hero: the resource panes lead.
                with (
                    ui.row()
                    .classes("w-full items-stretch")
                    .style("gap:16px; flex-wrap:wrap;")
                ):
                    with _cell("1"):
                        hero_cards = build_model_combined_section()
                        cls.subscribe_layout(
                            MODEL_COMBINED_LAYOUT,
                            hero_cards,
                            update_model_combined_section,
                        )

            # System | Process: the evidence pair (the node, its ranks),
            # side by side at exactly half the width each. Heights are not
            # stretched to match (items-start): the two blocks share one
            # skeleton (a tiles row, fixed-height chart slots, one
            # disclosure), so they are equal by construction while their
            # disclosures are closed, and an opened disclosure grows only
            # its own card. Process adopts the skeleton in its own PR; until
            # then it is today's card. The System block carries the GPU
            # headline itself (util tile + per-GPU rows), so there is no
            # gauge.
            with (
                ui.row()
                .classes("w-full items-start")
                .style("gap:16px; flex-wrap:wrap;")
            ):
                with _cell("1 1 0"):
                    system_cards = build_system_section()
                with _cell("1 1 0"):
                    cards = build_process_section()
                    cls.subscribe_layout(
                        PROCESS_LAYOUT, cards, update_process_section
                    )

            cls.subscribe_layout(
                SYSTEM_LAYOUT, system_cards, update_system_section
            )

            # Row 4: Step Memory, now the whole row (training runs only)
            if "step_memory" in shown:
                with (
                    ui.row()
                    .classes("w-full items-stretch")
                    .style("gap:16px; flex-wrap:wrap;")
                ):
                    with _cell("1") as cell:
                        cards = build_step_memory_section()
                        # The card hides this cell on a run with no GPU.
                        cards["container"] = cell
                        cls.subscribe_layout(
                            MODEL_MEMORY_LAYOUT,
                            cards,
                            update_step_memory_section,
                        )

        cls.ensure_ui_timer(0.75)
        if not cls._ui_ready:
            cls._ui_ready = True
