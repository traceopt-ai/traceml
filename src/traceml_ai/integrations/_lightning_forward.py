"""Forward observation owned by the Lightning callback."""

import copy

from traceml_ai.instrumentation.step_events import TimeScope

_MISSING = object()


class _TrainingStep:
    """Mark the observer as active while the wrapped step runs.

    A deepcopy of the module also copies the wrapped callable, so the copy
    runs its own step.
    """

    def __init__(self, observer, step):
        self.observer = observer
        self.__wrapped__ = step  # Lightning reads the signature from here.

    def __call__(self, *args, **kwargs):
        previous = self.observer.training_step_active
        self.observer.training_step_active = True
        try:
            return self.__wrapped__(*args, **kwargs)
        finally:
            self.observer.training_step_active = previous

    def __deepcopy__(self, memo):
        step = copy.deepcopy(self.__wrapped__, memo)
        return type(self)(self.observer, step)


class ForwardObserver:
    """Observe common Lightning module calls during ``training_step``."""

    def __init__(self, *, disabled, on_error, region):
        self.disabled = disabled
        self.on_error = on_error
        self.region = region
        self.handles = []
        self.active_calls = {}
        self.depth = 0
        self.training_step_active = False
        # Set for one fit only: a copied module that outlives the fit still
        # refers to this observer.
        self.owner = None
        self.trainer = None
        self.training_module = None
        self.original_training_step_attr = _MISSING
        self.wrapped_training_step = None
        self.calls = 0

    def install(self, owner, trainer, pl_module, target) -> None:
        if self.wrapped_training_step is not None:
            return
        training_step = _TrainingStep(self, pl_module.training_step)
        self.owner = owner
        self.trainer = trainer
        self.training_module = pl_module
        self.original_training_step_attr = pl_module.__dict__.get(
            "training_step", _MISSING
        )

        def before(module, args):
            enabled = (
                self.training_step_active
                and not self.disabled()
                and getattr(self.trainer, "training", False)
                and self.owner._step_capture is not None
                and self.owner._backward_ctx is None
            )
            ctx = None
            if enabled:
                self.depth += 1
                if self.depth == 1:
                    self.owner._close_context("_optimizer_ctx")
                    try:
                        ctx = self.region(
                            "_traceml_internal:forward_time",
                            scope=TimeScope.STEP,
                            record_gpu_events=True,
                        )
                        ctx.__enter__()
                        self.calls += 1
                    except Exception as exc:
                        self.on_error("forward timing unavailable", exc)
            self.active_calls.setdefault(module, []).append((enabled, ctx))

        def after(module, args, output):
            calls = self.active_calls.get(module)
            if not calls:
                return
            enabled, ctx = calls.pop()
            if not calls:
                # Keep no reference to modules such as temporary copies.
                del self.active_calls[module]
            try:
                if ctx is not None:
                    ctx.__exit__(None, None, None)
            except Exception as exc:
                self.on_error("forward timing cleanup failed", exc)
            finally:
                if enabled:
                    self.depth -= 1

        try:
            for module in dict.fromkeys((target, *target.children())):
                self.handles.append(module.register_forward_pre_hook(before))
                self.handles.append(
                    module.register_forward_hook(after, always_call=True)
                )
            self.wrapped_training_step = training_step
            pl_module.training_step = training_step
        except Exception:
            self.restore()
            raise

    def restore(self) -> None:
        for handle in self.handles:
            try:
                handle.remove()
            except Exception as exc:
                self.on_error("forward hook removal failed", exc)
        self.handles.clear()
        for calls in self.active_calls.values():
            for _, ctx in reversed(calls):
                if ctx is not None:
                    try:
                        ctx.__exit__(None, None, None)
                    except Exception as exc:
                        self.on_error("forward timing cleanup failed", exc)
        self.active_calls.clear()

        module = self.training_module
        try:
            if (
                module is not None
                and module.__dict__.get("training_step")
                is self.wrapped_training_step
            ):
                if self.original_training_step_attr is _MISSING:
                    delattr(module, "training_step")
                else:
                    module.training_step = self.original_training_step_attr
        except Exception as exc:
            self.on_error("training_step restore failed", exc)
        finally:
            self.owner = None
            self.trainer = None
            self.training_module = None
            self.original_training_step_attr = _MISSING
            self.wrapped_training_step = None
            self.training_step_active = False
            self.depth = 0

    def reset_calls(self) -> int:
        calls, self.calls = self.calls, 0
        return calls
