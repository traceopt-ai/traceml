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
ORANGE_TOP = "#FFAF38"
BORDER = "rgba(17,24,39,0.10)"

# CPU/GPU traces: GPU = brand orange (hero metric), CPU = clean blue.
C_CPU = "#2563eb"
C_GPU = ORANGE
C_STEP_TIME = "#3569ed"
# Trainer-process memory: purple, so its chart never reads as the CPU one.
C_MEM = "#7c3aed"

GPU_ICON = (
    "M2 5h20v13H2z M7 18v2h9v-2 M12.5 11.5a3 3 0 1 1-6 0 3 3 0 1 1 6 0 M17 9v5"
)
MEMORY_ICON = (
    "M2 6h20v11H2z M5 17v2m4-2v2m6-2v2m4-2v2 M6 10v3m4-3v3m4-3v3m4-3v3"
)
CPU_ICON = "M5 5h14v14H5z M9 9h6v6H9z M9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3"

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


# The bar spans the viewport. Its content, run facts and cards align.
_HEADER_CSS = """
.tml-wrap{max-width:1380px; margin:0 auto; padding:0 26px;}
.tml-header{color:#172338; line-height:1.45; font-variant-numeric:tabular-nums; overflow-wrap:anywhere; padding-bottom:6px;}
.tml-bar{background:white; border-bottom:1px solid #dfe5ec;}
.tml-toolbar,.tml-actions,.tml-heading,.tml-meta,.tml-fact,.tml-action,.tml-status{display:flex; align-items:center;}
.tml-toolbar{min-height:64px; flex-wrap:wrap; color:#596a82;}
.tml-actions{margin-left:auto; padding-block:10px; gap:10px; flex-wrap:wrap;}
.tml-brand{display:flex; margin-right:32px; font-size:23px; font-weight:745; letter-spacing:-1.1px; color:#172338;}
.tml-brand>:last-child{color:#f57818;}
.tml-nav{height:64px;}
.tml-nav .q-tabs__content{gap:18px;}
.tml-nav .q-tab{min-height:0; padding:0 6px; color:#53617a; opacity:1;}
.tml-nav .q-tab__label{font-size:var(--text-md);}
.tml-nav .q-tab__icon{width:17px; height:17px;}
.tml-nav .q-tab__icon svg{fill:none; stroke:currentColor; stroke-width:1.8; stroke-linecap:round; stroke-linejoin:round;}
.tml-nav .q-tab--active{color:#172338;}
.tml-nav .q-tab--active .q-tab__icon,.tml-nav .q-tab__indicator{color:#f57818;}
.tml-nav .q-tab__indicator{height:3px; border-radius:3px 3px 0 0;}
.tml-views,.tml-resource-views{background:transparent;}
.tml-views .tml-wrap{gap:16px; padding-bottom:22px;}
.tml-resource-tabs{align-self:flex-start; max-width:100%; background:#edf1f6; padding:3px; border-radius:9px;}
.tml-resource-tabs .q-tab{min-height:32px; padding:0 14px; border-radius:6px; color:#53617a; opacity:1;}
.tml-resource-tabs .q-tab__label{font-size:var(--text-sm);}
.tml-resource-tabs .q-tab--active{background:white; color:var(--ink); box-shadow:0 1px 3px #16233914;}
.tml-resource-tabs .q-tab__indicator{display:none;}
.tml-nav .q-tab:focus-visible,.tml-resource-tabs .q-tab:focus-visible{outline:2px solid #315ee7; outline-offset:-2px;}
/* Keep NiceGUI's disconnect notice clear of the last readings. */
#popup.nicegui-error-popup[aria-hidden="false"]{position:sticky; margin:0; flex-direction:row; flex-wrap:wrap; gap:0 6px; padding:8px 12px 8px 48px;}
body:has(#popup[aria-hidden="false"]) .tml-status{display:none;}
.tml-resource-views .q-tab-panel{padding:0;}
.tml-system-details{width:100%; padding:18px 20px; overflow:hidden;}
@media(max-width:440px){
  .tml-resource-tabs .q-tab{padding:0 7px;}
  .tml-resource-tabs .q-tab__label{font-size:var(--text-xs);}
}
.tml-action{min-height:38px; padding:0 14px; gap:12px; color:#172338; border:1px solid #d6dee8;
  border-radius:8px; background:white; box-shadow:0 1px 2px #14284609; font-weight:500;}
.tml-action:hover{border-color:#b9c7dd; box-shadow:0 2px 6px #1428460e;}
.tml-action[aria-expanded]::after{content:''; width:7px; height:7px; margin:0 4px 3px 0;
  border:solid #4d6079; border-width:0 1.5px 1.5px 0; transform:rotate(45deg);}
.tml-action[aria-expanded=true]::after{transform:rotate(225deg); margin-block:3px 0;}
.tml-header button:focus-visible{outline:2px solid #315ee7; outline-offset:3px;}
.tml-heading{padding-top:24px; flex-wrap:wrap; gap:8px 14px;}
.tml-name{font-size:28px; font-weight:660; letter-spacing:-1px; line-height:1.24; min-width:0;
  display:-webkit-box; -webkit-line-clamp:2; -webkit-box-orient:vertical; overflow:hidden;}
.tml-name.tml-muted{font-weight:510; color:#627389;}
.tml-status{padding:4px 9px; gap:6px; border-radius:8px; font-size:var(--text-xs); font-weight:560; color:#4f647f; background:#e6ecf4;}
.tml-status::before{content:''; width:7px; height:7px; border-radius:50%; background:currentColor;}
.tml-status.tml-live{color:#108462; background:#e2f5ee;}
.tml-status.tml-stale,.tml-delay{color:#925301; background:#fff0d6;}
.tml-header:not(.tml-delayed) .tml-delay,.tml-delayed .tml-status:not(.tml-delay),.tml-delayed .tml-step{display:none;}
.tml-meta{flex-wrap:wrap; color:#596a82;}
.tml-fact{gap:6px; margin-top:8px; min-width:0;}
.tml-fact svg{display:block; width:16px; height:16px;}
.tml-fact:not(.hidden) ~ .tml-fact::before{content:''; margin:0 9px 0 15px; height:3px; width:3px; background:#a0aabb; border-radius:50%;}
.tml-missing{color:#995106; font-weight:600;}
.tml-details{display:grid; gap:10px; margin-top:22px; background:white; padding:14px 20px; border:1px solid #dfe5ec; border-radius:12px;}
.tml-detail{display:grid; grid-template-columns:125px minmax(0,1fr); gap:12px;}
.tml-detail>:first-child{color:#607087;}
.tml-file{font:var(--text-sm)/1.5 var(--mono);}
button.tml-file{color:#2859ba; background:none; border:none; padding:0; text-align:left; overflow-wrap:anywhere; cursor:copy;}
button.tml-file:hover{text-decoration:underline;}
@media(max-width:780px){
  .tml-toolbar{min-height:57px;}
  .tml-actions{gap:7px;}
  .tml-brand{font-size:21px; margin-right:0;}
  .tml-nav{order:3; flex-basis:100%; height:43px;}
  .tml-nav .q-tab{padding:0 3px;}
  .tml-nav .q-tab__label{font-size:14px;}
  .tml-action{min-height:34px; padding:0 9px; font-size:var(--text-sm);}
  .tml-heading{padding-top:20px; gap:7px 10px;}
  .tml-name{font-size:25px; letter-spacing:-.7px;}
  .tml-meta{column-gap:16px;}
  .tml-fact:not(.hidden) ~ .tml-fact::before{display:none;}
  .tml-details{padding:14px;}
  .tml-detail{grid-template-columns:minmax(0,1fr); gap:3px;}
}
@media(max-width:515px){
  .tml-meta{display:grid; grid-template-columns:fit-content(53%) minmax(0,1fr); column-gap:20px; align-items:start;}
  .tml-fact{align-items:flex-start;}
  .tml-fact svg{margin-top:2px;}
}
@media(max-width:379px){
  .tml-name{font-size:23px;}
  .tml-action{padding-inline:6px;}
}
@media(max-width:351px){.tml-wrap{padding-inline:10px;}}
"""

_DIAGNOSTICS_CSS = """
.tml-diag{color:#172338; line-height:1.45; overflow-wrap:anywhere;}
.tml-diag .diag-info{--fg:#315ee7; --fill:#edf4ff; --edge:#d4e4ff; --badge:#dbe9ff;}
.tml-diag .diag-healthy{--fg:#108462; --fill:#edf9f5; --edge:#cfeee2; --badge:#d6f1e7;}
.tml-diag .diag-warn{--fg:#995106; --fill:#fff9ed; --edge:#f5dcad; --badge:#ffedc9;}
.tml-diag .diag-crit{--fg:#ac3029; --fill:#fff2f1; --edge:#f6c6c1; --badge:#ffdedb;}
.tml-diag .diag-neutral{--fg:#51647b; --fill:#f0f3f8; --edge:#dce4ee; --badge:#dfe7f1;}
.tml-diag summary{cursor:pointer; list-style:none; border-radius:12px;}
.tml-diag summary::-webkit-details-marker{display:none;}
.tml-diag summary:focus-visible{outline:2px solid #315ee7; outline-offset:3px;}
.tml-diag .diag-notice{display:flex; align-items:center; gap:14px; padding:16px 21px;
  background:var(--fill); border:1px solid var(--edge); border-radius:12px;}
.tml-diag .diag-notice+.diag-notice{margin-top:8px;}
.tml-diag .diag-badge{display:grid; place-items:center; width:36px; height:36px;
  border-radius:10px; flex:none; background:var(--badge); color:var(--fg);}
.tml-diag .diag-text{display:flex; align-items:baseline; gap:6px 15px; flex-wrap:wrap; min-width:0;}
.tml-diag .diag-text>span{color:#47566d;}
.tml-diag strong{font-size:var(--text-md); font-weight:630; letter-spacing:-.25px;}
.tml-diag .diag-toggle{margin-left:auto; color:var(--fg,#315ee7); font-weight:560; white-space:nowrap;}
.tml-diag .diag-toggle::after{content:''; display:inline-block; width:7px; height:7px;
  border:solid currentColor; border-width:0 1.5px 1.5px 0; transform:rotate(45deg); margin:0 4px 3px 10px;}
.tml-diag summary:hover .diag-toggle{text-decoration:underline; text-underline-offset:3px;}
.tml-diag .diag-open,.tml-diag details[open] .diag-summary{display:none;}
.tml-diag details[open]{background:white; border:1px solid #dfe5ec; border-radius:12px;}
.tml-diag details[open] .diag-open{display:flex; align-items:center; padding:15px 20px; gap:12px;}
.tml-diag .diag-open .ctitle{font-size:16px; letter-spacing:-.25px;}
.tml-diag .diag-open .diag-toggle::after{transform:rotate(225deg); margin-block:3px 0;}
.tml-diag .diag-items{display:grid; grid-template-columns:repeat(auto-fit,minmax(min(100%,385px),1fr));
  gap:1px; border-top:1px solid #e6ecf5; background:#e6ecf5; border-radius:0 0 12px 12px; overflow:hidden;}
.tml-diag .diagrow{position:relative; min-width:0; background:white; padding:16px 20px 20px 39px; color:#4b5563; line-height:1.4;}
.tml-diag .diagrow::before{content:''; position:absolute; top:21px; left:20px; width:9px; height:9px; border-radius:50%; background:var(--fg);}
.tml-diag .diag-source{display:flex; justify-content:space-between; align-items:center; gap:2px 8px; flex-wrap:wrap;
  color:var(--ink); font-size:var(--text-md); font-weight:600;}
.tml-diag .diag-source span{color:var(--muted); font-weight:500; font-size:var(--text-xs);}
.tml-diag .diag-status{font-size:var(--text-xs); font-weight:600; letter-spacing:.05em; color:var(--fg); margin:2px 0 3px;}
.tml-diag .diag-next{color:var(--ink); font-weight:500; margin-top:4px;}
.tml-diag .diag-note{color:var(--muted); font-size:var(--text-sm); margin-top:3px;}
.tml-diag .diag-evidence{display:flex; flex-wrap:wrap; gap:5px; margin-top:6px;}
.tml-diag .diag-evidence span{color:var(--muted); font-size:var(--text-xs); background:#1118270a; padding:1px 6px; border-radius:6px;}
@media(min-width:961px) and (max-height:820px){.tml-diag .diag-notice{padding:12px 17px;}}
@media(max-width:1130px){
  .tml-diag .diag-text{display:block;}
  .tml-diag .diag-text>span{display:block; margin-top:2px;}
}
@media(max-width:780px){
  .tml-diag .diag-notice{display:grid; grid-template-columns:32px minmax(0,1fr); align-items:start; gap:10px; padding:16px;}
  .tml-diag .diag-badge{width:32px; height:32px;}
  .tml-diag .diag-toggle{grid-column:2; margin-left:0;}
  .tml-diag .diag-open{justify-content:space-between;}
}
@media(max-width:550px){
  .tml-diag summary{font-size:var(--text-sm);}
  .tml-diag strong{font-size:var(--text-base);}
  .tml-diag .diagrow{padding:14px 14px 14px 33px;}
  .tml-diag .diagrow::before{top:19px; left:14px;}
  .tml-diag details[open] .diag-open{padding:13px 15px;}
}
@media(max-width:380px){
  .tml-diag .diag-notice{grid-template-columns:1fr;}
  .tml-diag .diag-badge{display:none;}
  .tml-diag .diag-toggle{grid-column:1;}
}
"""


_TIMING_CSS = """
.tml-timing{width:100%; min-width:0; color:#172338; font-variant-numeric:tabular-nums; --pad:24px;}
.tml-timing-head,.tml-phase-head,.tml-rank-average{display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:5px 12px;}
.tml-timing-head{padding:16px var(--pad);}
.tml-timing-head .ctitle{font-size:19px; font-weight:650; letter-spacing:-.03em;}
.tml-timing .cmeta{color:#556680;}
.tml-timing-head .cmeta{font-size:var(--text-base);}
.tml-timing-body{display:grid; grid-template-columns:minmax(0,1.67fr) minmax(340px,1fr); border-top:1px solid #dfe5ec;}
.tml-history,.tml-breakdown{min-width:0; padding:16px var(--pad) var(--pad);}
.tml-history{display:flex; flex-direction:column;}
.tml-step-mean{font-size:38px; font-weight:620; letter-spacing:-.04em; line-height:1.1; margin-bottom:6px; overflow-wrap:anywhere;}
.tml-step-mean small{font-size:.52em; color:#556680; font-weight:480; letter-spacing:normal;}
.tml-step-plot{width:100%; height:240px; flex:1 0 240px; margin:16px 0 8px; overflow:hidden;}
.tml-breakdown{grid-column:-2/-1; border-left:1px solid #dfe5ec;}
.tml-history.hidden + .tml-breakdown{grid-column:1/-1; border-left:none;}
.tml-phase-title{font-size:var(--text-lg); font-weight:620; letter-spacing:-.02em;}
.tml-rank{min-width:88px; max-width:100%; font-size:var(--text-sm);}
.tml-rank .q-field__control,.tml-rank .q-field__marginal{height:32px; min-height:32px; border-radius:8px;}
.tml-rank .q-field__control:before{border-color:#d6dee8;}
.tml-rank .q-field__native{min-height:32px; padding:0;}
.tml-phases{margin-top:12px; color:#34435a; overflow-wrap:anywhere;}
.tml-phases table{width:100%; border-collapse:separate; border-spacing:0;}
.tml-phases th,.tml-phases td{text-align:right; font-weight:460; padding:0;}
.tml-phases th:first-child{text-align:left;}
.tml-phases thead,.tml-phases td:last-child{color:#556680;}
.tml-phases thead{font-size:var(--text-sm);}
.tml-phases tbody th{font-weight:500;}
.tml-phases td:nth-child(2){font-weight:550; color:#172338; padding-inline:6px;}
.tml-phases td:last-child{width:60px;}
.tml-phases tbody tr{background:linear-gradient(to right,var(--phase) var(--share,0%),#edf1f6 var(--share,0%)) left bottom 7px / 100% 5px no-repeat;}
.tml-phases tbody :is(th,td){height:48px; padding-bottom:12px;}
.tml-backward{--phase:#3569ed;} .tml-forward{--phase:#0d9e91;} .tml-input_wait{--phase:#ed862b;}
.tml-optimizer_step{--phase:#8854da;} .tml-h2d{--phase:#39a1d9;} .tml-residual_proxy{--phase:#92a2bc;}
.tml-rank-average{border-top:1px solid #dfe5ec; margin-top:5px; padding-top:12px;}
.tml-rank-average strong{font-weight:600; color:#172338;}
.tml-rank-average small{font-size:inherit;}
@media(max-width:960px){
  .tml-timing{--pad:16px;}
  .tml-phases td:last-child{width:48px;}
  .tml-timing-head .ctitle{font-size:var(--text-lg);}
  .tml-timing-head .cmeta{font-size:var(--text-sm);}
  .tml-step-mean{font-size:32px;}
}
@media(max-width:780px){
  .tml-timing-body{grid-template-columns:minmax(0,1fr);}
  .tml-breakdown{border-left:none;}
  .tml-history:not(.hidden) + .tml-breakdown{border-top:1px solid #dfe5ec;}
  .tml-step-plot{height:196px; flex-basis:196px;}
}
@media(max-width:445px){
  .tml-phases{font-size:var(--text-sm);}
  .tml-timing-head .cmeta{font-size:var(--text-xs);}
}
"""


_SYSTEM_CSS = """
.tml-system-head,.tml-resource-title,.tml-reading{display:flex; align-items:center; gap:8px;}
.tml-system-head{flex-wrap:wrap; margin:4px 2px 12px;}
.tml-system-head .ctitle{margin-right:auto;}
.tml-system-head .cmeta{overflow-wrap:anywhere;}
.tml-system-window{display:flex; align-items:center; gap:6px;}
.tml-system-window:has(:last-child:empty){display:none;}
.tml-system-grid{display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:18px;}
.tml-system-grid.tml-two{grid-template-columns:repeat(2,minmax(0,1fr));}
.tml-resource{min-width:0; padding:17px 20px; container-type:inline-size;}
.tml-resource-title{font-size:14px; font-weight:500; color:#51637e;}
.tml-info{display:grid; place-items:center; flex-shrink:0; margin-left:auto; padding:4px 0 4px 4px;
  border:0; background:none; color:#7188ac; cursor:pointer;}
.tml-info:hover,.tml-info:focus-visible{color:#315ee7;}
.tml-resource-tip.q-tooltip{display:grid; grid-template-columns:auto 1fr; gap:5px 14px; padding:10px 14px;
  border-radius:9px; font:13px/1.45 var(--sans); background:#182338; color:white;}
.tml-resource-tip>:nth-child(odd){color:#bdcbe1;}
.tml-reading{justify-content:space-between; margin-top:15px; min-height:46px; font-variant-numeric:tabular-nums;}
.tml-reading .kval{flex-shrink:0; max-width:calc(100% - 50px); font-size:29px; margin:0; letter-spacing:-.045em;}
.tml-reading .kunit{font-size:16px; margin-left:5px; color:#60728f;}
.tml-trend{color:var(--trace); width:40%; min-width:0; height:46px; overflow:visible;}
.tml-resource-view{width:100%; min-width:0; padding:2px;}
.tml-resource-view>.tml-system-head{margin-top:0;}
.tml-resource-view .tml-system-window{margin-left:auto;}
.tml-metric-card{display:flex; flex-direction:column; cursor:pointer; text-align:left; font:inherit; color:var(--ink);}
.tml-metric-card:hover{border-color:var(--trace);}
.tml-metric-card[aria-pressed="true"]{border-color:var(--trace); box-shadow:0 0 0 1px var(--trace);}
.tml-metric-card:focus-visible{outline:2px solid var(--trace); outline-offset:2px;}
.tml-reading .kval .cmeta{font-weight:400; letter-spacing:normal; margin-top:6px; line-height:1.3;}
.tml-reading .kval:only-child{max-width:100%;}
.tml-resource-view>.tml-system-grid+.tml-system-details{margin-top:18px;}
.tml-resource-chart{width:100%; height:218px; overflow:hidden;}
.tml-resource-empty{display:grid; place-items:center;}
.tml-host-charts{display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:18px;}
.tml-host-charts .tml-system-details{min-width:0;}
.tml-host-charts .tml-host-value{color:#51637e; font-size:14px; font-variant-numeric:tabular-nums;}
@media(max-width:760px){
  .tml-host-charts{grid-template-columns:1fr; gap:12px;}
  .tml-host-charts .tml-host-value{font-size:13px;}
}
.tml-resource-legend{display:flex; flex-wrap:wrap; justify-content:center; gap:6px 18px; color:#51637e; font-size:var(--text-sm);}
.tml-resource-legend:not(:empty){margin-top:12px;}
.tml-resource-legend span{display:flex; align-items:center; gap:6px;}
.tml-resource-legend span::before,.tml-device-summary tbody th::before{content:""; display:inline-block; background:var(--trace); width:9px; height:9px; border-radius:50%;}
.tml-device-summary{margin-top:18px; overflow-x:auto; padding-bottom:6px;}
.tml-device-summary table{width:100%; border-collapse:collapse; text-align:right; font-size:var(--text-base); font-variant-numeric:tabular-nums;}
.tml-device-summary caption{text-align:left; padding:16px 20px 14px;}
.tml-device-summary :is(th,td){padding:11px 15px; border-top:1px solid #e6ebf2; white-space:nowrap;}
.tml-device-summary th{font-weight:550; text-align:inherit;}
.tml-device-summary thead{background:#f8fafd; font-size:var(--text-sm); color:#53647c;}
.tml-device-summary th:first-child{text-align:left; padding-left:20px;}
.tml-device-summary :is(th,td):last-child{padding-right:20px;}
.tml-device-summary tbody th::before{margin-right:7px;}
.tml-device-summary tbody tr:hover{background:#f6f9fd;}
@media(max-width:680px){
  .tml-device-summary th span{display:none;}
  .tml-device-summary :is(th,td){padding:10px 4px; font-size:var(--text-xs);}
  .tml-device-summary th{white-space:normal; line-height:1.25;}
  .tml-device-summary th:first-child{padding-left:12px;}
  .tml-device-summary :is(th,td):last-child{padding-right:12px;}
  .tml-device-summary tbody th::before{width:7px; height:7px; margin-right:5px;}
}
@media(max-width:380px){
  .tml-device-summary :is(th,td){font-size:11px; padding-inline:2px;}
  .tml-device-summary th:first-child{padding-left:8px;}
  .tml-device-summary :is(th,td):last-child{padding-right:8px;}
}
@media(max-width:960px){.tml-system-grid{grid-template-columns:repeat(2,minmax(0,1fr)); gap:12px;}}
@media(max-width:1120px){.tml-resource{padding:13px 12px;}}
@container(max-width:210px){
  .tml-reading .kval{font-size:25px;}
  .tml-reading .kunit{font-size:14px;}
  .tml-resource-title{font-size:12px; gap:4px;}
}
@container(max-width:180px){
  .tml-resource-title>div:first-child{display:none;}
  .tml-reading{flex-direction:column; align-items:stretch; margin-top:8px;}
  .tml-reading .kval{max-width:100%;}
  .tml-trend{width:100%; height:34px;}
}
@container(max-width:136px){
  .tml-reading .kval{font-size:22px;}
  .tml-reading .kunit{font-size:12px;}
}
"""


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
  --text-md:15px; --text-lg:17px; --text-metric:24px;
  --bg:{BG}; --ink:{INK}; --muted:{MUTED}; --orange:{ORANGE};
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
{_HEADER_CSS}
{_DIAGNOSTICS_CSS}
{_SYSTEM_CSS}
.meta-l{{font-family:var(--mono); font-size:9px; letter-spacing:.12em; color:var(--muted);}}
.meta-v{{font-family:var(--mono); font-size:14px; font-weight:600; color:var(--ink); font-variant-numeric:tabular-nums;}}
@keyframes tml-rise{{from{{opacity:0;transform:translateY(18px);}}to{{opacity:1;transform:none;}}}}
.reveal{{animation:tml-rise .7s cubic-bezier(.2,.7,.2,1) both;}}
.d1{{animation-delay:.07s;}} .d2{{animation-delay:.13s;}} .d3{{animation-delay:.19s;}} .d4{{animation-delay:.25s;}}
.ctitle{{font-family:var(--sans); font-weight:600; font-size:var(--text-lg); color:var(--ink);}}
.cmeta{{font-family:var(--sans); font-size:var(--text-sm); color:var(--muted);}}
{_TIMING_CSS}
/* KPI tiles */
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
/* Trainer process rows and collapsible headers */
.tml-gpus{{width:100%; border-collapse:collapse; font-family:var(--sans); font-size:var(--text-sm); color:var(--ink); font-variant-numeric:tabular-nums;}}
.tml-gpus th{{font-size:var(--text-xs); font-weight:500; text-transform:uppercase; color:var(--muted); text-align:left; padding:5px;}}
.tml-gpus td{{padding:5px; border-top:1px solid rgba(17,24,39,0.07); white-space:nowrap;}}
/* A rank that stopped reporting: kept in the table, dimmed, never coloured as a verdict. */
.tml-gpus tr.tml-stale td{{color:var(--muted); opacity:.72;}}
.tml-exp-title{{font-family:var(--sans); font-size:var(--text-sm); font-weight:600; color:var(--ink);}}
.tml-exp-hint{{flex:1; min-width:0; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;}}
.tml-exp-hint::after{{content:"click to open";}}
.tml-exp [aria-expanded="true"] .tml-exp-hint::after{{content:"click to close";}}
.tml-exp .q-item{{padding:4px 2px; min-height:0;}}
.tml-exp .q-expansion-item__content{{padding:0 0 4px;}}
</style>
"""


# --- format helpers ------------------------------------------------------
def kval(num: str, unit: str = "") -> str:
    """KPI value HTML with de-emphasized unit (big number, small muted unit)."""
    u = f"<span class='kunit'>{unit}</span>" if unit else ""
    return f"{num}{u}"


def resource_icon(path: str, color: str) -> str:
    """Inline icon for a resource card title."""
    return (
        '<svg aria-hidden="true" width="18" height="18" viewBox="0 0 24 24" '
        f'fill="none" stroke="{color}" stroke-width="1.7"><path d="{path}"/></svg>'
    )


def resource_value(number: str, unit: str, caption: str = "") -> str:
    """Shared value, unit and optional aggregation label for resource cards."""
    label = f'<div class="cmeta">{caption}</div>' if caption else ""
    return f'<div class="kval">{kval(number, unit)}{label}</div>'
