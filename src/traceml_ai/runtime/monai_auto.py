"""Lazy attachment for MONAI SupervisedTrainer runs under the launcher."""

from __future__ import annotations

import sys
from contextlib import ExitStack
from functools import wraps

from traceml_ai.runtime import _import_hook


def _warn(error: Exception) -> None:
    try:
        print(
            f"[TraceML] MONAI automatic attachment unavailable: {error}",
            file=sys.stderr,
        )
    except Exception:
        pass


def _prepare_run(engine, cleanup: ExitStack) -> None:
    # An explicit handler already wraps the instance's run, including when
    # the user attached it after constructing the trainer.
    if getattr(engine, "_traceml_handler", None) is not None:
        return

    from traceml_ai.integrations import monai
    from traceml_ai.sdk.initial import _scoped_h2d_init, get_init_config

    if (
        monai._traceml_disabled()
        or monai._unsupported_reason(engine)
        or not hasattr(engine, "accumulation_steps")
    ):
        return
    config = get_init_config()
    if config is not None and config.disabled:
        return
    if monai._fetch_patch_installed() or (
        config is not None
        and (
            config.patch_dataloader
            or config.patch_forward
            or config.patch_backward
            or not config.patch_h2d
        )
    ):
        monai._warn(
            "automatic attachment skipped to preserve the existing TraceML "
            "configuration. Use the MONAI integration's init() for tracing."
        )
        return

    handler = monai.TraceMLHandler()
    # Register before arming process-wide H2D timing. A failed attach should
    # leave neither a partial set of Ignite callbacks nor an init config.
    handler._register_events(engine, cleanup)
    if config is None:
        config = cleanup.enter_context(_scoped_h2d_init())
        if config.disabled:
            cleanup.close()
            return
    cleanup.enter_context(handler._trace_run(engine))


def _activate(module, cleanup: ExitStack) -> None:
    try:
        trainer = module.SupervisedTrainer
        original = trainer.run
        if getattr(original, "_traceml_auto_attach", False):
            return

        @wraps(original)
        def run(self, *args, **kwargs):
            with ExitStack() as scope:
                try:
                    _prepare_run(self, scope)
                except Exception as error:
                    scope.close()
                    _warn(error)
                return original(self, *args, **kwargs)

        # SupervisedTrainer normally inherits run from Trainer. Restore
        # inheritance on exit and leave any later user replacement alone.
        inherited = "run" not in vars(trainer)

        def restore():
            if trainer.run is run:
                if inherited:
                    del trainer.run
                else:
                    trainer.run = original

        run._traceml_auto_attach = True
        trainer.run = run
        cleanup.callback(restore)
    except Exception as error:
        _warn(error)


def install():
    cleanup = ExitStack()
    finder = _import_hook.install(
        ("monai.engines",),
        lambda module: _activate(module, cleanup),
        ready_attribute="SupervisedTrainer",
    )
    cleanup.callback(_import_hook.uninstall, finder)
    return cleanup


def uninstall(cleanup):
    cleanup.close()
