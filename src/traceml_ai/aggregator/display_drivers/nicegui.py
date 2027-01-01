"""
NiceGUI display driver for TraceML Aggregator.

Threading model
---------------
- Aggregator thread:
  - calls tick()
  - computes renderer payloads (NO UI touching)
  - stores latest payloads under a lock

- UI thread:
  - periodically runs _ui_update_loop() via ui.timer(...)
  - snapshots latest payloads under lock
  - applies payloads to UI widgets via registered update functions

Multi-subscriber support
------------------------
A single layout section (e.g. MODEL_COMBINED_LAYOUT) may be displayed on multiple
pages or multiple UI regions.

To support this without recomputing:
- Each layout registers exactly ONE compute callback: layout -> content_fn
- Each layout may have MANY UI subscribers: layout -> [(cards, update_fn), ...]

Compute still happens once per tick per layout.

Important reliability notes
---------------------------
- NiceGUI timers can stop if their callback raises; _ui_update_loop is guarded.
- Timers are typically client/session-bound; we therefore schedule the update
  timer once per client to avoid "stops after reconnect".
- Locks are held only for snapshots / swapping payload dicts:
  - We do NOT compute while holding the lock.
  - We do NOT update UI while holding the lock.
- NiceGUI prints its "ready" banner from the ASGI lifespan, which runs
  BEFORE the socket is bound. A server that never binds therefore looks
  healthy in stdout. start() probes the socket, and if the bind is not
  confirmed in time a watchdog keeps probing and logs an ERROR with the
  server thread's stack, so the failure reaches the error log.
- The error log is file-only, so each startup outcome is also printed to
  stderr as one [TraceML] line; the launcher mirrors aggregator stderr to
  the terminal in dashboard mode (#488).

Aggregator contract (required by trace_aggregator)
--------------------------------------------------
- start()
- tick()
- stop()
"""

from __future__ import annotations

import importlib
import os
import sys
import threading
import time
import traceback
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

from nicegui import app, ui

from traceml_ai.aggregator.display_drivers.base import BaseDisplayDriver
from traceml_ai.aggregator.display_drivers.layout import (
    CONTEXT_LAYOUT,
    MODEL_COMBINED_LAYOUT,
    MODEL_DIAGNOSTICS_LAYOUT,
)
from traceml_ai.aggregator.display_drivers.nicegui_sections.pages import (
    define_pages,
)
from traceml_ai.aggregator.display_drivers.server_readiness import (
    ServerReadiness,
    ServerWatchOutcome,
    socket_is_listening,
    wait_for_server_ready,
    watch_server_startup,
)
from traceml_ai.aggregator.display_drivers.staleness import format_staleness
from traceml_ai.loggers.error_log import log_internal_exception
from traceml_ai.renderers.base_renderer import DashboardRenderer
from traceml_ai.renderers.context.renderer import ContextRenderer
from traceml_ai.renderers.model_diagnostics.renderer import (
    ModelDiagnosticsRenderer,
)
from traceml_ai.renderers.process.renderer import ProcessRenderer
from traceml_ai.renderers.step_memory.renderer import StepMemoryRenderer
from traceml_ai.renderers.system.renderer import SystemRenderer
from traceml_ai.runtime.settings import TraceMLSettings
from traceml_ai.step_time.pipeline import (
    LiveStepTimeResult,
    LiveStepTimeSession,
)

# Max seconds start() waits to confirm the dashboard server is listening before
# returning anyway. Training must never block on the dashboard (TRA-68).
_SERVER_STARTUP_TIMEOUT_SEC = 10.0

# After start() gave up waiting, a daemon watchdog keeps probing for this long
# before logging an ERROR with diagnostics (a server that never binds is
# otherwise indistinguishable from a slow one, and stays silent).
_SERVER_STARTUP_GRACE_SEC = 60.0


_WILDCARD_HOSTS = frozenset({"0.0.0.0", "::", ""})


def _configured_host() -> Optional[str]:
    """Bind address from TRACEML_DASHBOARD_HOST, or None for NiceGUI's default."""
    return os.environ.get("TRACEML_DASHBOARD_HOST") or None


def _probe_host() -> str:
    """Address to probe for readiness: the configured host, or loopback.

    A wildcard bind (0.0.0.0, ::) accepts loopback connections, so probe
    127.0.0.1 for those and for the unset default.
    """
    host = _configured_host()
    if host is None or host in _WILDCARD_HOSTS:
        return "127.0.0.1"
    return host


def _stack_versions() -> str:
    """Versions of the serving stack, for startup log lines."""
    parts = []
    for name in ("nicegui", "uvicorn"):
        try:
            module = importlib.import_module(name)
            parts.append(f"{name} {getattr(module, '__version__', '?')}")
        except Exception:
            parts.append(f"{name} ?")
    return ", ".join(parts)


def _print_startup_notice(
    outcome: ServerReadiness | ServerWatchOutcome,
    port: int,
    *,
    timeout_sec: float,
    port_in_use: bool = False,
    elapsed_sec: Optional[float] = None,
) -> None:
    """Print one startup outcome to stderr as a [TraceML] line, best effort.

    The error logger writes to a file only, so without this line a dashboard
    that never came up is invisible on the console. The stack and
    diagnostics stay in the log file. A failed print never raises.
    """
    try:
        stream = sys.stderr
        if stream is None:
            # print(file=None) would fall back to stdout.
            return
        # Same spelling as the launcher's "Open locally" line.
        url = f"http://127.0.0.1:{port}"
        if outcome is ServerReadiness.READY:
            message = f"Dashboard ready at {url}"
        elif outcome is ServerWatchOutcome.READY_LATE:
            late = f" after {elapsed_sec:.0f}s" if elapsed_sec else ""
            message = f"Dashboard ready at {url}{late}"
        elif outcome is ServerReadiness.TIMEOUT:
            message = (
                f"Dashboard not confirmed within {timeout_sec:.0f}s; "
                f"continuing. It may still come up at {url}."
            )
        elif port_in_use:
            # `traceml serve` has no --dashboard-port; the env var works on
            # every entry point.
            message = (
                f"Dashboard could not start: port {port} is already in use. "
                f"Training continues without the dashboard. Set "
                f"TRACEML_DASHBOARD_PORT to a free port, or pass "
                f"--dashboard-port with traceml run or watch."
            )
        else:
            message = (
                f"Dashboard did not start on port {port}; training continues "
                f"without it. Details: see traceml_errors.log in the "
                f"session's aggregator directory."
            )
        print(f"[TraceML] {message}", file=stream, flush=True)
    except Exception:
        pass


@dataclass
class LayoutError:
    """A section compute error captured as a payload so the UI can show it."""

    message: str


def _latest_shared_step(context: Dict[str, Any], timing: Any) -> Optional[int]:
    """Return the last aligned step only when every global rank is present."""
    if (
        not isinstance(timing, LiveStepTimeResult)
        or timing.freshness != "live"
    ):
        return None
    size = context.get("world_size")
    if (
        not isinstance(size, int)
        or size <= 0
        or context.get("ranks_reporting") != size
    ):
        return None

    # The analyzer aligns ranks with timing rows. A process can be reporting
    # system data before it has published its first timing row.
    window = timing.analysis.window
    if not window.steps or len(window.rank_facts) != size:
        return None
    if {r.global_rank for r in window.rank_facts} != set(range(size)):
        return None
    return window.steps[-1]


def render_error(cards: Dict[str, Any], message: str) -> None:
    """Let a section reset its own widgets, falling back to plain text."""
    on_error = cards.get("on_error")
    if callable(on_error):
        on_error()
        return
    text = f"⚠️ {message}"
    for widget in cards.values():
        if hasattr(widget, "text"):
            widget.text = text


def _safe(logger: Any, label: str, fn: Callable[[], Any]) -> Any:
    """Best-effort execution helper; logs exceptions and continues."""
    try:
        return fn()
    except Exception as e:
        logger.error(f"[TraceML] {label}: {e}")
        logger.error(traceback.format_exc())
        return None


# (client_id, cards, update_fn)
Subscriber = Tuple[
    Optional[str], Dict[str, Any], Callable[[Dict[str, Any], Any], None]
]


class NiceGUIDisplayDriver(BaseDisplayDriver):
    """
    NiceGUI dashboard display driver.

    This class is intentionally small and table-driven:
    - renderers define "what to compute" per layout via get_dashboard_renderable()
    - pages define "how to display" per layout via subscribe_layout(...)
    """

    def __init__(self, logger: Any, settings: TraceMLSettings) -> None:
        super().__init__(logger=logger, settings=settings)

        # ---- UI lifecycle ----
        self._ui_started: bool = False
        self._ui_ready: bool = False  # a browser has rendered a page

        # ---- Server readiness (TRA-68): start() waits for the socket, never
        # for a browser, and always returns within the timeout. ----
        self._lifespan_started = threading.Event()
        self._server_thread: Optional[threading.Thread] = None
        self._startup_timeout_sec: float = _SERVER_STARTUP_TIMEOUT_SEC
        self._startup_grace_sec: float = _SERVER_STARTUP_GRACE_SEC
        self._startup_watchdog: Optional[threading.Thread] = None

        # ---- Staleness (TRA-68): seconds since payloads last refreshed,
        # computed UI-side so a wedged display loop stops looking fresh. ----
        self._last_data_monotonic: Optional[float] = None
        self._staleness_threshold_sec: float = 5.0
        self._staleness_labels: Dict[Optional[str], Any] = {}

        # ---- Compute callbacks (one per layout) ----
        self._layout_content_fns: Dict[str, Callable[[], Any]] = {}

        # ---- UI subscribers (many per layout) ----
        self._layout_subscribers: Dict[str, List[Subscriber]] = {}

        # ---- Shared payload storage ----
        self._latest_data_lock = threading.Lock()
        self.latest_data: Dict[str, Any] = {}

        # ---- Timer tracking (per client/session) ----
        self._timer_clients: set[str] = set()

        # ---- Deduplicated card error logging ----
        self._logged_card_errors: set[Tuple[str, str, str]] = set()

        # ---- Registration ----
        self._registered: bool = False

        # Both run and watch show the header and resource panels.
        db_path = settings.db_path
        self._renderers: List[DashboardRenderer] = [
            ContextRenderer(db_path=db_path),
            SystemRenderer(
                db_path=db_path,
                sampler_interval_s=settings.sampler_interval_sec,
            ),
            ProcessRenderer(
                db_path=db_path,
                sampler_interval_s=settings.sampler_interval_sec,
            ),
        ]

        # Watch has no training loop or step panels.
        self._step_time_session: Optional[LiveStepTimeSession] = None
        self._model_diagnostics: Optional[ModelDiagnosticsRenderer] = None
        if settings.profile != "watch":
            self._step_time_session = LiveStepTimeSession(db_path=db_path)
            self._model_diagnostics = ModelDiagnosticsRenderer(db_path=db_path)
            self._renderers.append(StepMemoryRenderer(db_path=db_path))

        # ---- UI server config (resolved via traceml.yaml/env/CLI) ----
        self._port: int = settings.dashboard_port
        self._show: bool = settings.dashboard_auto_open

    # ---------------------------------------------------------------------
    # Aggregator contract
    # ---------------------------------------------------------------------

    def start(self) -> None:
        """
        Start the NiceGUI server in a background daemon thread (best effort).

        Waits for the server socket to start listening (NOT for a browser to
        connect) and always returns within _startup_timeout_sec, so a headless
        or remote training run is never blocked (TRA-68). _ui_ready stays a
        pure compute gate: tick() computes only once a browser has rendered.
        """
        if self._ui_started:
            return

        self._ui_started = True

        # Deterministic pre-check: if the port is already held, our bind is
        # doomed -- report it clearly instead of starting a server that will
        # die, and avoid mistaking the foreign listener for our own.
        if socket_is_listening(_probe_host(), self._port):
            self._log_startup_result(ServerReadiness.FAILED, port_in_use=True)
            return

        self._lifespan_started.clear()
        self._server_thread = threading.Thread(
            target=self._start_ui_server, daemon=True
        )
        self._server_thread.start()

        result = wait_for_server_ready(
            is_listening=lambda: socket_is_listening(
                _probe_host(), self._port
            ),
            is_alive=self._server_thread.is_alive,
            lifespan_started=self._lifespan_started.is_set,
            timeout=self._startup_timeout_sec,
        )
        self._log_startup_result(result)
        if result is ServerReadiness.TIMEOUT:
            # Keep watching in the background: a slow bind becomes an INFO
            # line, a bind that never happens becomes an ERROR with the
            # server thread's stack (best effort, never blocks the caller).
            self._startup_watchdog = threading.Thread(
                target=self._watch_startup, daemon=True
            )
            self._startup_watchdog.start()

    def _log_startup_result(
        self, result: ServerReadiness, *, port_in_use: bool = False
    ) -> None:
        url = f"http://localhost:{self._port}"
        if result is ServerReadiness.READY:
            self._logger.info(
                f"[TraceML] Dashboard ready at {url} ({_stack_versions()})"
            )
        elif result is ServerReadiness.FAILED:
            self._logger.error(
                f"[TraceML] Dashboard server failed to start on port "
                f"{self._port} (is the port already in use?). Training "
                f"continues without the dashboard."
            )
        else:  # TIMEOUT
            self._logger.warning(
                f"[TraceML] Dashboard not confirmed within "
                f"{self._startup_timeout_sec:.0f}s; continuing. It may still "
                f"come up at {url}."
            )
        _print_startup_notice(
            result,
            self._port,
            timeout_sec=self._startup_timeout_sec,
            port_in_use=port_in_use,
        )

    def _watch_startup(self) -> None:
        """Daemon watchdog: settle a timed-out startup within the grace."""
        url = f"http://localhost:{self._port}"
        thread = self._server_thread
        try:
            started = time.monotonic()
            outcome = watch_server_startup(
                is_listening=lambda: socket_is_listening(
                    _probe_host(), self._port
                ),
                is_alive=thread.is_alive if thread else (lambda: False),
                lifespan_started=self._lifespan_started.is_set,
                grace=self._startup_grace_sec,
            )
            elapsed = time.monotonic() - started + self._startup_timeout_sec
            if outcome is ServerWatchOutcome.READY_LATE:
                self._logger.info(
                    f"[TraceML] Dashboard ready at {url} after "
                    f"{elapsed:.0f}s ({_stack_versions()})"
                )
            elif outcome is ServerWatchOutcome.THREAD_DIED:
                self._logger.error(
                    f"[TraceML] Dashboard server thread exited without "
                    f"binding port {self._port}; training continues without "
                    f"the dashboard. Diagnostics:\n"
                    + self._startup_diagnostics()
                )
            else:
                self._logger.error(
                    f"[TraceML] Dashboard still not listening on port "
                    f"{self._port} after {elapsed:.0f}s; training continues "
                    f"without the dashboard. Diagnostics:\n"
                    + self._startup_diagnostics()
                )
            _print_startup_notice(
                outcome,
                self._port,
                timeout_sec=self._startup_timeout_sec,
                elapsed_sec=elapsed,
            )
        except Exception as e:  # the watchdog itself must never raise
            self._logger.error(f"[TraceML] Dashboard startup watchdog: {e}")

    def _startup_diagnostics(self) -> str:
        """State of the serving thread, including its live Python stack."""
        thread = self._server_thread
        alive = bool(thread is not None and thread.is_alive())
        lines = [
            f"port={self._port}",
            f"server_thread_alive={alive}",
            f"lifespan_started={self._lifespan_started.is_set()}",
            f"versions={_stack_versions()}",
        ]
        ident = getattr(thread, "ident", None)
        frame = sys._current_frames().get(ident) if ident else None
        if frame is not None:
            stack = "".join(traceback.format_stack(frame, limit=12))
            lines.append("server thread stack (innermost last):\n" + stack)
        return "\n".join(lines)

    def tick(self) -> None:
        """
        Called from aggregator thread.

        SAFE:
        - registers compute callbacks once
        - computes payloads and swaps latest_data (no UI calls)
        """
        if not self._ui_ready:
            return

        self._register_once()
        self.update_display()

    def stop(self) -> None:
        """Best-effort cleanup of in-memory state."""
        self.release_display()

    # ---------------------------------------------------------------------
    # UI server thread
    # ---------------------------------------------------------------------

    def _start_ui_server(self) -> None:
        """
        Runs inside a background thread.

        define_pages(self) should:
        - build UI
        - subscribe layouts via subscribe_layout(...)
        - schedule timer via ensure_ui_timer(...)
        - set self._ui_ready = True
        """
        try:
            define_pages(self)
            # Fires when our ASGI lifespan starts (just before the socket is
            # bound); gates the readiness probe in start().
            app.on_startup(self._lifespan_started.set)
            # A page that never opens its socket is deleted without a
            # disconnect. The hook needs NiceGUI 3.0.
            # Since NiceGUI 3.0, on_disconnect also runs when a live
            # connection drops briefly, while the page is kept for a
            # reconnect. Prune on delete so a page that reconnects keeps
            # its subscribers and timer; keep on_disconnect only as the
            # fallback for older NiceGUI.
            if hasattr(app, "on_delete"):
                app.on_delete(self._handle_disconnect)
            else:
                app.on_disconnect(self._handle_disconnect)
            # Unset keeps NiceGUI's default bind. Containers set
            # TRACEML_DASHBOARD_HOST=0.0.0.0 so a published port reaches it.
            ui.run(
                host=_configured_host(),
                port=self._port,
                reload=False,
                show=self._show,
                title="TraceML Dashboard",
            )
        except BaseException as e:  # uvicorn calls sys.exit() on bind failure
            # SystemExit is not an Exception; catching it here turns a port
            # conflict into a logged failure instead of a wedged daemon thread.
            # No console line here: start() or the watchdog sees the thread
            # exit and prints the one startup notice.
            self._logger.error(f"[TraceML] NiceGUI server failed: {e}")
            self._logger.error(traceback.format_exc())
            self._ui_ready = False

    def ensure_ui_timer(self, interval_s: float = 0.75) -> None:
        """
        Ensure the UI update loop is scheduled once per NiceGUI client.

        Why per-client:
        - Timers created in page contexts are often bound to the client/session.
        - If a session reloads/reconnects, its timer may stop.
        - A global "started" flag can prevent scheduling a new timer and cause
          the dashboard to stop updating.
        """
        client = getattr(ui.context, "client", None)
        client_id = getattr(client, "id", None)
        if not client_id:
            # Called outside a client context; skip scheduling.
            return

        if client_id in self._timer_clients:
            return

        ui.timer(interval_s, self._ui_update_loop)
        self._timer_clients.add(client_id)

    def _ui_update_loop(self) -> None:
        """
        UI-thread update loop.

        - Must never throw (some NiceGUI versions stop timers on exceptions).
        - Must not hold shared locks while touching UI widgets.
        """
        if not self._ui_ready:
            return

        try:
            # Snapshot shared state quickly under lock
            with self._latest_data_lock:
                data_snapshot = dict(self.latest_data)
                subs_snapshot = {
                    layout: list(subs)
                    for layout, subs in self._layout_subscribers.items()
                }

            # Apply updates WITHOUT holding the lock
            for layout, data in data_snapshot.items():
                for client_id, cards, update_fn in subs_snapshot.get(
                    layout, []
                ):
                    try:
                        if isinstance(data, LayoutError):
                            render_error(cards, data.message)
                            continue
                        try:
                            update_fn(cards, data)
                        except Exception as exc:
                            # Best-effort: keep the UI alive if a section
                            # fails.
                            self._log_card_error(layout, exc)
                            render_error(cards, "could not update")
                    except Exception:
                        # The page is gone (e.g. NiceGUI deleted a client
                        # that never opened its socket, so no disconnect
                        # ever fired). Drop it; never stop the other pages.
                        if client_id is not None:
                            self._prune_client(client_id)

            # Refresh the staleness indicator(s) on every UI tick so a wedged
            # display loop stops looking fresh (computed UI-side, not at swap).
            staleness = self.staleness_text()
            for label in list(self._staleness_labels.values()):
                if hasattr(label, "text"):
                    label.text = staleness

        except Exception as e:
            self._logger.error(f"[TraceML] UI update loop failed: {e}")
            self._logger.error(traceback.format_exc())

    # ---------------------------------------------------------------------
    # Registration & subscription
    # ---------------------------------------------------------------------

    def register_layout_content(
        self, layout_section: str, content_fn: Callable[[], Any]
    ) -> None:
        """
        Register a compute callback for a layout section.

        Notes:
        - Exactly one compute callback per layout is expected.
        - Re-registering overwrites the previous callback.
        """
        self._layout_content_fns[layout_section] = content_fn

    def subscribe_layout(
        self,
        layout_section: str,
        cards: Dict[str, Any],
        update_fn: Callable[[Dict[str, Any], Any], None],
        *,
        replace_for_client: bool = True,
    ) -> None:
        """
        Subscribe a UI region to a layout payload.

        Parameters
        ----------
        layout_section:
            Layout key (e.g. MODEL_COMBINED_LAYOUT).
        cards:
            Dict of UI handles returned by build_*_section().
        update_fn:
            Function that updates those handles from the payload.
        replace_for_client:
            If True, replaces any existing subscriber for (layout, client_id).
            This prevents duplicate subscribers when the page reloads.
        """
        client = getattr(ui.context, "client", None)
        client_id = getattr(client, "id", None)

        subs = self._layout_subscribers.setdefault(layout_section, [])

        if replace_for_client and client_id:
            subs[:] = [s for s in subs if s[0] != client_id]

        subs.append((client_id, cards, update_fn))

    def _handle_disconnect(self, client: Any) -> None:
        """Prune the state of a client that disconnected or was deleted."""
        client_id = getattr(client, "id", None)
        if client_id is not None:
            self._prune_client(client_id)

    def _prune_client(self, client_id: str) -> None:
        """
        Remove a disconnected client's subscribers and timer registration.

        Without this, every browser session leaks subscribers and a ui.timer
        that are never reclaimed, so per-tick work grows without bound across
        reconnects (TRA-68).
        """
        for layout in list(self._layout_subscribers):
            remaining = [
                sub
                for sub in self._layout_subscribers[layout]
                if sub[0] != client_id
            ]
            if remaining:
                self._layout_subscribers[layout] = remaining
            else:
                del self._layout_subscribers[layout]
        self._timer_clients.discard(client_id)
        self._staleness_labels.pop(client_id, None)

    def register_staleness_label(self, label: Any) -> None:
        """Register a per-client widget that shows the staleness indicator."""
        client = getattr(ui.context, "client", None)
        client_id = getattr(client, "id", None)
        self._staleness_labels[client_id] = label

    # ---------------------------------------------------------------------
    # Aggregator thread: compute & store latest payloads
    # ---------------------------------------------------------------------

    def update_display(self) -> None:
        """
        Compute latest payloads and store them in latest_data.

        Critical:
        - Do not hold the lock while calling content_fns (they can be slow).
        - Swap under lock in one shot.
        """
        if not self._ui_ready:
            return

        new_data = self._compute_model_payloads()
        for layout, fn in self._layout_content_fns.items():
            try:
                new_data[layout] = fn()
            except Exception as e:
                self._log_card_error(layout, e)
                new_data[layout] = LayoutError(str(e))

        context = new_data.get(CONTEXT_LAYOUT)
        if isinstance(context, dict) and MODEL_COMBINED_LAYOUT in new_data:
            # Keep presentation-only progress out of the renderer's cache.
            new_data[CONTEXT_LAYOUT] = {
                **context,
                "latest_shared_step": _latest_shared_step(
                    context, new_data[MODEL_COMBINED_LAYOUT]
                ),
            }

        with self._latest_data_lock:
            self.latest_data = new_data

        # Mark "fresh" only when real data flowed; all-error ticks leave the
        # timestamp untouched so the staleness indicator advances.
        if any(
            not isinstance(payload, LayoutError)
            for payload in new_data.values()
        ):
            self._last_data_monotonic = time.monotonic()

    def _log_card_error(self, card_name: str, exc: Exception) -> None:
        """Log each (card, error) pair once with a traceback; never raises."""
        try:
            if self._logger is None:
                return
            key = (card_name, type(exc).__name__, str(exc))
            if key in self._logged_card_errors:
                return
            if len(self._logged_card_errors) >= 1000:
                self._logged_card_errors.clear()
            self._logged_card_errors.add(key)
            log_internal_exception(
                self._logger,
                f"[TraceML] Dashboard card {card_name!r} failed: {exc}",
                exc,
            )
        except Exception:
            pass

    def _compute_model_payloads(self) -> Dict[str, Any]:
        """Fan one live Step Time result to the hero and diagnostics rail."""
        if self._step_time_session is None or self._model_diagnostics is None:
            return {}

        try:
            step_time = self._step_time_session.refresh()
        except Exception as exc:
            self._log_card_error(MODEL_COMBINED_LAYOUT, exc)
            error = LayoutError(str(exc))
            return {
                MODEL_COMBINED_LAYOUT: error,
                MODEL_DIAGNOSTICS_LAYOUT: error,
            }

        try:
            diagnostics = self._model_diagnostics.get_dashboard_renderable(
                step_time
            )
        except Exception as exc:
            self._log_card_error(MODEL_DIAGNOSTICS_LAYOUT, exc)
            diagnostics = LayoutError(str(exc))
        return {
            MODEL_COMBINED_LAYOUT: step_time,
            MODEL_DIAGNOSTICS_LAYOUT: diagnostics,
        }

    def staleness_text(self, now: Optional[float] = None) -> str:
        """Short 'stale Ns' label for the UI, or '' when data is fresh."""
        if self._last_data_monotonic is None:
            return ""
        current = time.monotonic() if now is None else now
        age = current - self._last_data_monotonic
        return format_staleness(age, self._staleness_threshold_sec)

    def release_display(self) -> None:
        """Clear internal state; safe to call multiple times."""
        if not self._ui_started:
            return

        self._ui_started = False
        self._ui_ready = False

        with self._latest_data_lock:
            self.latest_data.clear()

        self._layout_content_fns.clear()
        self._layout_subscribers.clear()
        self._timer_clients.clear()
        self._staleness_labels.clear()
        self._last_data_monotonic = None
        self._registered = False

    def _register_once(self) -> None:
        """Register layout -> renderer compute callback exactly once."""
        if self._registered:
            return

        for r in self._renderers:

            def register(rr: DashboardRenderer = r) -> None:
                fn = getattr(rr, "get_dashboard_renderable", None)
                if fn is None:
                    raise AttributeError(
                        f"{rr.__class__.__name__} missing get_dashboard_renderable()"
                    )
                self.register_layout_content(rr.layout_section_name, fn)

            _safe(
                self._logger,
                f"{r.__class__.__name__}.dashboard register failed",
                register,
            )

        self._registered = True
