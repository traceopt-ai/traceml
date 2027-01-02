"""Shared run header and the Overview and Resources tabs."""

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
    navigation_tab,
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


def _local_panels(tabs: ui.element, key: str) -> ui.element:
    """Keep the tab strip and panels in sync without a server round trip."""
    selection = f"window.traceMLNavigation.{key}"
    panels = ui.element("q-tab-panels").props("keep-alive")
    tabs.props[":model-value"] = selection
    panels.props[":model-value"] = selection
    tabs.on(
        "update:model-value", js_handler=f"name => {{ {selection} = name }}"
    )
    return panels


def _build_overview(cls, shown):
    if "model_diagnostics" in shown:
        with ui.element("div").classes("w-full"):
            cards = build_model_diagnostics_section()
            cls.subscribe_layout(
                MODEL_DIAGNOSTICS_LAYOUT,
                cards,
                update_model_diagnostics_section,
            )

    if "model_combined" in shown:
        cards = build_model_combined_section()
        cls.subscribe_layout(
            MODEL_COMBINED_LAYOUT, cards, update_model_combined_section
        )

    # The System builder fills this slot and its detail charts from one subscription.
    system_slot = ui.element("section").classes("w-full")

    if "step_memory" in shown:
        with ui.element("div").classes("w-full") as cell:
            cards = build_step_memory_section()
            cards["container"] = cell  # Hidden when the run has no GPU.
            cls.subscribe_layout(
                MODEL_MEMORY_LAYOUT, cards, update_step_memory_section
            )

    return system_slot


def _build_resources(cls, system_slot):
    with (
        ui.element("q-tabs")
        .classes("tml-resource-tabs")
        .props('no-caps dense align="left" aria-label="Resources"') as tabs
    ):
        gpu_tab = navigation_tab("GPUs")
        navigation_tab("Host system")
        navigation_tab("Trainer process")

    with _local_panels(tabs, "resource").classes("w-full tml-resource-views"):
        gpu_slot = ui.tab_panel("GPUs")
        host_slot = ui.tab_panel("Host system")
        with ui.tab_panel("Trainer process"):
            process = build_process_section()

    def set_gpu_visible(visible: bool) -> None:
        gpu_tab.set_visibility(visible)
        if not visible:
            # A CPU-only sample can arrive after the user has selected Trainer.
            gpu_tab.client.run_javascript(
                "if (window.traceMLNavigation.resource === 'GPUs') "
                "window.traceMLNavigation.resource = 'Host system'"
            )

    system = build_system_section(
        system_slot, gpu_slot=gpu_slot, host_slot=host_slot
    )
    system["set_gpu_visible"] = set_gpu_visible
    cls.subscribe_layout(SYSTEM_LAYOUT, system, update_system_section)
    cls.subscribe_layout(PROCESS_LAYOUT, process, update_process_section)


def define_pages(cls):
    """Build both views once per client and keep the run header shared."""
    theme.register_static_fonts(app)
    identity = resolve_run_identity(cls._settings)
    shown = sections_for_profile(identity["profile"])

    @ui.page("/")
    def main_page():
        ui.add_head_html(theme.head_html())
        ui.add_body_html("""<script type="module">
            window.traceMLNavigation = Vue.reactive({
                view: 'Overview', resource: 'GPUs', trainerMetric: 'cpu', runDetails: false
            })
            </script>""")
        strip = build_context_section(
            identity,
            cls.register_staleness_label,
            sampler_interval_s=getattr(
                cls._settings, "sampler_interval_sec", None
            ),
        )
        cls.subscribe_layout(CONTEXT_LAYOUT, strip, update_context_section)

        with _local_panels(strip["tabs"], "view").classes("w-full tml-views"):
            with ui.tab_panel("Overview").classes("tml-wrap"):
                system_slot = _build_overview(cls, shown)
            with ui.tab_panel("Resources").classes("tml-wrap"):
                _build_resources(cls, system_slot)

        cls.ensure_ui_timer(0.75)
        if not cls._ui_ready:
            cls._ui_ready = True
