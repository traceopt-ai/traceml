"""Unit tests for the fail-loud capability assertion (warn, never raise)."""

from traceml_ai.integrations._capability import warn_if_missing_streams
from traceml_ai.loggers.error_log import setup_error_logger
from traceml_ai.sdk.initial import TraceMLInitConfig

HF_REQUIRES = {"dataloader_fetch", "forward", "backward", "h2d"}


def _cfg(mode: str, **patches) -> TraceMLInitConfig:
    return TraceMLInitConfig(
        mode=mode,
        patch_dataloader=patches.get("patch_dataloader", False),
        patch_forward=patches.get("patch_forward", False),
        patch_backward=patches.get("patch_backward", False),
        patch_h2d=patches.get("patch_h2d", False),
    )


def test_warns_when_not_initialized(monkeypatch, capsys):
    monkeypatch.setattr("traceml_ai.sdk.initial.get_init_config", lambda: None)
    warn_if_missing_streams("HF", HF_REQUIRES)
    assert "dataloader_fetch" in capsys.readouterr().err


def test_warns_in_manual_mode_names_all_dark_streams(monkeypatch, capsys):
    monkeypatch.setattr(
        "traceml_ai.sdk.initial.get_init_config", lambda: _cfg("manual")
    )
    warn_if_missing_streams("HF", HF_REQUIRES)
    msg = capsys.readouterr().err
    assert msg.startswith("[TraceML] HF is active")
    for stream in ("dataloader_fetch", "forward", "backward", "h2d"):
        assert stream in msg, f"{stream} not named in warning: {msg!r}"


def test_warning_survives_the_rank_error_logger(monkeypatch, capsys, tmp_path):
    # init() builds the rank runtime, which sets the traceml_ai logger to
    # ERROR without propagation. The warning must still reach the user.
    setup_error_logger("rank", session_root=tmp_path)
    monkeypatch.setattr(
        "traceml_ai.sdk.initial.get_init_config", lambda: _cfg("manual")
    )
    warn_if_missing_streams("HF", HF_REQUIRES)
    assert "will NOT be captured" in capsys.readouterr().err


def test_silent_in_auto_mode(monkeypatch, capsys):
    monkeypatch.setattr(
        "traceml_ai.sdk.initial.get_init_config",
        lambda: _cfg(
            "auto",
            patch_dataloader=True,
            patch_forward=True,
            patch_backward=True,
            patch_h2d=True,
        ),
    )
    warn_if_missing_streams("HF", HF_REQUIRES)
    assert capsys.readouterr().err == ""


def test_disabled_env_is_silent(monkeypatch, capsys):
    monkeypatch.setenv("TRACEML_DISABLED", "1")
    monkeypatch.setattr("traceml_ai.sdk.initial.get_init_config", lambda: None)
    warn_if_missing_streams("HF", HF_REQUIRES)
    assert capsys.readouterr().err == ""


def test_never_raises_on_partial_config(monkeypatch, capsys):
    # selective mode with only dataloader on: forward/backward/h2d are dark.
    monkeypatch.setattr(
        "traceml_ai.sdk.initial.get_init_config",
        lambda: _cfg("selective", patch_dataloader=True),
    )
    warn_if_missing_streams("HF", HF_REQUIRES)
    msg = capsys.readouterr().err
    assert "dataloader_fetch" not in msg  # captured
    assert "forward" in msg and "backward" in msg and "h2d" in msg  # dark
