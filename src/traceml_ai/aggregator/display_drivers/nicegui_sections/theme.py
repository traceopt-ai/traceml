# Copyright 2026 OptAI UG (haftungsbeschraenkt)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# SPDX-License-Identifier: Apache-2.0

"""
Shared theme for the NiceGUI dashboard.

Solid white cards sit on a neutral background. The dashboard uses the
TraceOpt orange accent, Geist and Geist Mono. Severity colors carry
diagnostic meaning independently of the brand palette.

This module owns styling tokens, font registration, and shared dashboard
markup. Chart construction lives in ``charting``; value formatting lives in
``formatting``.
"""

from __future__ import annotations

import os
from typing import Any

# --- Dashboard colors ----------------------------------------------------
BG = "#f6f8fb"
CARD_BG = "#ffffff"
CARD_BORDER = "#dfe5ec"
INK = "#1f2937"
MUTED = "#6b7280"
ORANGE = "#FF8C00"
ORANGE_STRONG = "#D2691E"
ORANGE_TOP = "#FFAF38"
BORDER = "rgba(17,24,39,0.10)"

SEV = {
    "crit": "#c62828",
    "warn": "#ef6c00",
    "info": "#b45309",
    "healthy": "#2e7d32",
    "neutral": "#6b7280",
}
# CPU/GPU traces: GPU = brand orange (hero metric), CPU = clean blue.
C_CPU = "#2563eb"
C_GPU = ORANGE
# Trainer-process memory: purple, so its chart never reads as the CPU one.
C_MEM = "#7c3aed"

_FONT_DIR = os.path.join(os.path.dirname(__file__), "..", "assets", "fonts")
_FONT_ROUTE = "/_traceml_fonts"


def register_static_fonts(app: Any) -> None:
    """Serve the bundled Geist woff2 offline (idempotent, best-effort)."""
    try:
        path = os.path.normpath(_FONT_DIR)
        if os.path.isdir(path):
            app.add_static_files(_FONT_ROUTE, path)
    except Exception:
        pass  # best-effort: fonts fall back to the system stack


def head_html() -> str:
    """Full <style> block: offline @font-face + brand chrome + components."""
    return f"""
<style>
@font-face{{font-family:'Geist';font-style:normal;font-weight:100 900;
  src:url('{_FONT_ROUTE}/Geist.woff2') format('woff2');font-display:swap;}}
@font-face{{font-family:'Geist Mono';font-style:normal;font-weight:100 900;
  src:url('{_FONT_ROUTE}/GeistMono.woff2') format('woff2');font-display:swap;}}
:root{{
  --text-xs:12px; --text-sm:13px; --text-base:14px;
  --text-md:15px; --text-run:16px; --text-lg:17px; --text-metric:24px;
  --bg:{BG}; --ink:{INK}; --muted:{MUTED}; --orange:{ORANGE};
  --orange-strong:{ORANGE_STRONG}; --tint:rgba(255,140,0,0.10); --ring:rgba(255,140,0,0.20);
  --sans:'Geist',-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;
  --mono:'Geist Mono','SF Mono',Menlo,Consolas,monospace;
}}
html,body,.nicegui-content{{padding:0!important;margin:0!important;width:100%!important;max-width:100%!important;}}
body{{
  font-family:var(--sans); color:var(--ink); min-height:100vh; background-color:var(--bg);
}}
.glass{{
  background:{CARD_BG};
  border:1px solid {CARD_BORDER}; border-radius:14px;
  box-shadow:0 2px 4px rgba(23,41,69,0.016), 0 1px 2px rgba(23,41,69,0.012);
}}
.eyebrow{{font-family:var(--mono); font-style:italic; font-size:12px; color:var(--orange-strong); background:var(--tint); border:1px solid var(--ring); padding:3px 11px; border-radius:999px;}}
.wm-trace{{font-family:var(--sans); font-weight:700; font-size:25px; color:var(--ink); letter-spacing:-.015em;}}
.wm-ml{{font-family:var(--sans); font-weight:700; font-size:25px; color:var(--orange); letter-spacing:-.015em;}}
.meta-l{{font-family:var(--mono); font-size:9px; letter-spacing:.12em; color:var(--muted);}}
.meta-v{{font-family:var(--mono); font-size:14px; font-weight:600; color:var(--ink); font-variant-numeric:tabular-nums;}}
.livedot{{width:8px;height:8px;border-radius:999px;background:#16a34a;animation:tml-pulse 2.4s infinite;}}
@keyframes tml-pulse{{0%{{box-shadow:0 0 0 0 rgba(22,163,74,.5);}}70%{{box-shadow:0 0 0 6px rgba(22,163,74,0);}}100%{{box-shadow:0 0 0 0 rgba(22,163,74,0);}}}}
@keyframes tml-rise{{from{{opacity:0;transform:translateY(18px);}}to{{opacity:1;transform:none;}}}}
.reveal{{animation:tml-rise .7s cubic-bezier(.2,.7,.2,1) both;}}
.d1{{animation-delay:.07s;}} .d2{{animation-delay:.13s;}} .d3{{animation-delay:.19s;}} .d4{{animation-delay:.25s;}}
.ctitle{{font-family:var(--sans); font-weight:600; font-size:var(--text-lg); color:var(--ink);}}
.cmeta{{font-family:var(--sans); font-size:var(--text-sm); color:var(--muted);}}
/* Step Time card: summary and numeric phase tree */
.tml-tree{{width:100%; border-collapse:collapse; font-family:var(--mono); font-size:var(--text-base); color:var(--ink); font-variant-numeric:tabular-nums;}}
.tml-tree th{{font-size:var(--text-xs); font-weight:500; letter-spacing:.06em; text-transform:uppercase; color:var(--muted); padding:2px 0 4px; white-space:nowrap;}}
.tml-tree td{{padding:3px 0; white-space:pre;}}
/* Fixed numeric columns line up the summary and the tree. */
.tml-tree .tml-num{{text-align:right; padding-left:10px; width:7.5em;}}
.tml-tree-title{{font-family:var(--sans); font-size:var(--text-sm); color:var(--muted); margin:16px 0 6px;}}
.tml-tree-note{{font-family:var(--sans); font-size:var(--text-sm); color:var(--muted); margin-top:8px;}}
.sevpill{{font-family:var(--sans); font-size:var(--text-xs); font-weight:600; padding:3px 9px; border-radius:999px; text-transform:uppercase; letter-spacing:.06em;}}
/* KPI tiles */
/* Tile row: a grid, not a wrapping flex row. Four equal columns that
   become two equal columns when the card is narrow, so a tile can never
   wrap alone and stretch to its max width. */
.tilerow{{display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:9px; width:100%;}}
/* Two tiles to a row, for tile labels too long for a quarter of a card. */
.tilerow.tml-tiles-2{{grid-template-columns:repeat(2,minmax(0,1fr));}}
@media (max-width:1180px){{.tilerow{{grid-template-columns:repeat(2,minmax(0,1fr));}}}}
@media (max-width:560px){{.tilerow,.tilerow.tml-tiles-2{{grid-template-columns:minmax(0,1fr);}}}}
.kpi{{
  position:relative; background:{CARD_BG};
  border:1px solid {CARD_BORDER}; border-radius:12px;
  padding:11px 13px 10px; min-width:118px;
}}
.kpi::before{{content:''; position:absolute; left:0; top:0; height:100%; width:3px; background:var(--acc,var(--orange)); opacity:.85;}}
.klab{{font-family:var(--sans); font-size:var(--text-xs); text-transform:uppercase; color:var(--muted); font-weight:600;}}
.kq{{display:block; margin-top:2px; text-transform:none; letter-spacing:0; color:var(--muted); font-weight:500; font-size:9px;}}
.kval{{font-family:var(--sans); font-size:var(--text-metric); font-weight:600; color:var(--ink); font-variant-numeric:tabular-nums; margin-top:4px; line-height:1.2; letter-spacing:-.03em;}}
/* Allow a break before the unit but keep totals such as "/ 141 GiB" together. */
.kunit{{display:inline-block; font-size:var(--text-sm); letter-spacing:normal; white-space:nowrap; color:var(--muted); font-weight:500; margin-left:2px;}}
.ksub{{font-family:var(--sans); font-size:var(--text-xs); color:var(--muted); margin-top:2px; min-height:13px;}}
.diagrow{{display:flex; align-items:flex-start; gap:10px; padding:10px 0; border-top:1px solid rgba(17,24,39,0.07);}}
.diagdot{{width:9px; height:9px; border-radius:999px; margin-top:5px; flex:none;}}
.staleband{{font-family:var(--sans); font-size:var(--text-xs); color:#b45309; background:rgba(239,108,0,0.10); border:1px solid rgba(239,108,0,0.22); padding:2px 9px; border-radius:999px;}}
/* System block: estimator labels, per-GPU rows, disclosure header */
.estlabel{{font-family:var(--sans); font-size:var(--text-xs); letter-spacing:.06em; text-transform:uppercase; color:var(--muted);}}
.tml-gpus{{width:100%; border-collapse:collapse; font-family:var(--sans); font-size:var(--text-sm); color:var(--ink); font-variant-numeric:tabular-nums;}}
.tml-gpus th{{font-size:var(--text-xs); font-weight:500; text-transform:uppercase; color:var(--muted); text-align:left; padding:5px;}}
.tml-gpus td{{padding:5px; border-top:1px solid rgba(17,24,39,0.07); white-space:nowrap;}}
.tml-gpus td.tml-util{{font-weight:700;}}
.tml-gpus tr.tml-mark td{{background:rgba(255,140,0,0.08);}}
/* A rank that stopped reporting: kept in the table, dimmed, never coloured as a verdict. */
.tml-gpus tr.tml-stale td{{color:var(--muted); opacity:.72;}}
.tml-exp-title{{font-family:var(--sans); font-size:var(--text-sm); font-weight:600; color:var(--ink);}}
.tml-exp .q-item{{padding:4px 2px; min-height:0;}}
.tml-exp .q-expansion-item__content{{padding:0 0 4px;}}
.tml-exp-flush .nicegui-expansion-content{{padding-left:0; padding-right:0;}}
</style>
"""


# --- format helpers ------------------------------------------------------
def kval(num: str, unit: str = "") -> str:
    """KPI value HTML with de-emphasized unit (big number, small muted unit)."""
    u = f"<span class='kunit'>{unit}</span>" if unit else ""
    return f"{num}{u}"
