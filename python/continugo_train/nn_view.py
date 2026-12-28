"""Self-contained, offline neural game microscope (authoritative Rust SGF replay).

This is a checkpoint replay, not a capture of the live MCTS tree. Exact policy
covers complete top-ranked cells plus cells containing recorded visits/the move.
"""

import argparse
import base64
import hashlib
import html
import json
import math
import os
import re
import struct
import sys
import tempfile
import zlib
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

from .features import (
    PASS,
    SCHEMA_VERSION,
    FeatureClient,
    coarse_planes,
    inspect_game,
    move_features,
)
from .model import NetworkConfig, PolicyValueNet, cell_ids, local_log_probs, validate_feature_config
from .selfplay import DEFAULT_TOP_CELLS
from .train import feature_spec
from .utility import head_utility


def json_safe(value):
    return json.dumps(value, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")


def png_uri(rgba):
    """Tiny dependency-free RGBA PNG encoder; every image travels inside the HTML."""
    rgba = np.asarray(rgba, dtype=np.uint8)
    height, width, channels = rgba.shape
    if channels != 4:
        raise ValueError("expected RGBA")

    def chunk(tag, payload):
        return (
            struct.pack(">I", len(payload))
            + tag
            + payload
            + struct.pack(">I", zlib.crc32(tag + payload))
        )

    scanlines = b"".join(b"\0" + row.tobytes() for row in rgba)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">2I5B", width, height, 8, 6, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(scanlines, 6)) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png).decode()


def heatmap(name, values, *, signed=False, limits=None, log=False, note=""):
    values = np.asarray(values, dtype=np.float64)
    valid = np.isfinite(values)
    low, high = limits or (
        (float(values[valid].min()), float(values[valid].max())) if valid.any() else (0.0, 1.0)
    )
    if signed:
        extent = max(abs(low), abs(high), 1e-12)
        low, high = -extent, extent
    safe = np.where(valid, values, 0)
    if log:
        scaled = np.log1p(np.maximum(safe, 0) / max(high, 1e-12) * 1000) / math.log(1001)
    else:
        scaled = (safe - low) / max(high - low, 1e-12)
    scaled = np.clip(scaled, 0, 1)
    if signed:
        # Negative blue, neutral dark, positive orange.
        a = np.maximum(1 - 2 * scaled, 0)[..., None]
        b = np.maximum(2 * scaled - 1, 0)[..., None]
        rgb = 24 + a * np.array([35, 120, 225]) + b * np.array([230, 125, 30])
    else:
        rgb = np.stack((30 + 220 * scaled, 25 + 180 * scaled, 55 + 40 * scaled), axis=-1)
    rgba = np.concatenate((rgb, (255 * valid)[..., None]), axis=-1).astype(np.uint8)
    return {
        "name": name,
        "src": png_uri(rgba),
        "low": low,
        "high": high,
        "note": note + (" · log intensity" if log else ""),
    }


def placement_map(actions, probabilities):
    values = raster(actions, probabilities, mode="sum")
    image = heatmap("Redistributed P(move)", values, log=True)
    high = max(image["high"], 1e-12)
    intensity = np.log1p(np.nan_to_num(values, nan=0) / high * 1000) / math.log(1001)
    rgba = np.zeros((*values.shape, 4), dtype=np.uint8)
    intensity = np.clip(intensity, 0, 1)
    rgba[..., :3] = np.stack(
        (30 + 220 * intensity, 25 + 180 * intensity, 55 + 40 * intensity), axis=-1
    ).astype(np.uint8)
    rgba[..., 3] = (intensity * 255).astype(np.uint8)
    image["src"] = png_uri(rgba)
    return image


def raster(actions, values, *, mode="mean", width=256):
    """Display-only binning: probability/visits sum; input features/logits average."""
    actions = np.asarray(actions)
    values = np.asarray(values)
    bins = (actions % 1000 * width // 1000) + width * (actions // 1000 * width // 1000)
    finite = np.isfinite(values)
    counts = np.bincount(bins[finite], minlength=width**2)
    sums = np.bincount(bins[finite], weights=values[finite], minlength=width**2).astype(np.float64)
    if mode == "mean":
        sums /= np.maximum(counts, 1)
    sums[counts == 0] = np.nan
    return sums.reshape(width, width)


def load_checkpoint(path):
    path = Path(path)
    identity = hashlib.sha256(path.read_bytes()).hexdigest()
    saved = torch.load(path, map_location="cpu", weights_only=True)
    spec = saved["feature_spec"]
    expected = feature_spec(spec["samples_per_diameter"], schema=spec["schema"])
    legacy = spec["schema"] in (4, 5, 6) and "trunk" not in spec and "value" not in spec
    if legacy:
        from .legacy_model import LegacyConfig, LegacyPolicyValueNet

        expected = {key: value for key, value in expected.items() if key not in ("trunk", "value")}
        if spec != expected:
            raise ValueError(f"{path}: incompatible legacy feature schema")
        config = LegacyConfig(**saved["config"])
        if config.input_planes != len(spec["coarse"]) or config.move_features != len(spec["moves"]):
            raise ValueError(f"{path}: incompatible legacy feature widths")
        model = LegacyPolicyValueNet(config).eval()
    else:
        if spec != expected:
            raise ValueError(f"{path}: incompatible feature schema")
        config = NetworkConfig.from_checkpoint(saved["config"])
        validate_feature_config(config, spec)
        model = PolicyValueNet(config).eval()
    model.load_state_dict(saved["model"])
    model.feature_schema = spec["schema"]
    return model, spec["samples_per_diameter"], identity


def coarse_plane_image(name, values, index, schema):
    schema4_area = schema == 4 and index in (4, 5)
    limits = (0, max(1.0, float(values.max()))) if schema4_area else (0, 1)
    if schema == 4:
        note = "Point-sampled" if index < 2 else ("Raw area; not clipped" if schema4_area else "")
    elif schema == 5:
        notes = (
            "Area-antialiased",
            "Connected groups; uncapped log size; bridge radius 0.30 stone radii",
            "Liberty-center union coverage",
            "Liberty-footprint union coverage",
        )
        note = notes[index // 2] if index < 8 else ""
    elif schema >= 7 and 2 <= index < 5:
        owner = "Friendly" if index == 3 else "Enemy"
        note = f"{owner} move {index - 1} ago; area-antialiased physical disc; pass/absent history blank"
    else:
        if schema >= 7 and index >= 5:
            index -= 3
        notes = (
            "Area-antialiased",
            "Connected groups; log size; saturates at 100; bridge radius 0.40 stone radii",
            "Connected groups; log liberty area in stone-discs; saturates at 100; bridge radius 0.40 stone radii",
            "Liberty-center union coverage",
            "Liberty-footprint union coverage",
        )
        note = notes[index // 2] if index < 10 else ""
    return heatmap(name, values, limits=limits, note=note)


def exact_feature_image(name, actions, values):
    splitting = name == "splits_friendly_region"
    return heatmap(
        name,
        raster(actions, values),
        limits=(0, 1),
        note=(
            "Binary friendly-region split; actual captures; mean / display pixel"
            if splitting
            else "Mean / display pixel"
        ),
    )


def action_name(action):
    return "pass" if action == PASS else f"({action % 1000}, {action // 1000})"


@torch.inference_mode()
def frame(client, sgf, ply, loaded, info):
    model, density, identity = loaded
    schema = getattr(model, "feature_schema", SCHEMA_VERSION)
    sample = client.load(
        sgf,
        ply,
        density=density,
        cells=[],
        view=True,
        file_sha256=info["file_sha256"],
        feature_schema=schema,
    )
    view = client.last_view
    coarse = sample.coarse[None]
    komi = coarse.new_tensor([sample.komi])
    trunk, pooled, spatial, pass_logit, value = model._encode(coarse, komi)
    score = model.score_head(pooled).item()
    stdev = model.score_stdev(pooled).item()
    relative_komi = (1 if sample.player else -1) * info.get("komi", 0) / sample.board_size**2
    if schema != 7:
        score += relative_komi
    ownership = model.ownership_head(trunk)[0, 0].numpy()
    logits = model.coarse_logits(spatial, pass_logit)[0]
    coarse_probs = logits.softmax(0)
    resolution = sample.resolution
    # Complete cells only. Diagnostic scope is explicit, not falsely presented
    # as the live search's independently seeded exploration-cell selection.
    selected = set(
        torch.argsort(logits[:-1], descending=True, stable=True)[: DEFAULT_TOP_CELLS].tolist()
    )
    bearing = sample.target_actions[(sample.visits > 0) & (sample.target_actions != PASS)]
    if view["action"] != PASS:
        bearing = torch.cat((bearing, torch.tensor([view["action"]])))
    selected.update(cell_ids(bearing, resolution, schema).tolist())
    sample = client.load(
        sgf,
        ply,
        density=density,
        cells=sorted(selected),
        file_sha256=info["file_sha256"],
        feature_schema=schema,
    )
    actions, exact, legal = sample.actions, sample.exact, sample.legal
    cells = cell_ids(actions, resolution, schema)
    raw = (
        torch.cat(
            [
                model.score_chunk(
                    spatial,
                    exact[None, start : start + model.config.chunk_size],
                    actions[start : start + model.config.chunk_size],
                )[0]
                for start in range(0, len(actions), model.config.chunk_size)
            ]
        )
        if len(actions)
        else torch.empty(0)
    )
    local = local_log_probs(raw[None], actions, legal[None], resolution, schema)[0].exp()
    # Same normalization as native inference: redistribute placement mass only
    # over selected nonempty cells, retaining global coarse P(pass).
    nonempty = torch.zeros(resolution**2, dtype=torch.bool)
    nonempty[cells[legal]] = True
    placement = torch.zeros(resolution**2)
    pass_prob = float(coarse_probs[-1])
    if nonempty.any():
        placement[nonempty] = logits[:-1][nonempty].softmax(0) * (1 - coarse_probs[-1])
    else:
        pass_prob = 1.0
    policy = local * placement[cells]
    mask = np.zeros(resolution**2)
    mask[list(selected)] = 1
    policy_maps = [
        heatmap("Coarse logits", logits[:-1].reshape(resolution, resolution).numpy(), signed=True),
        heatmap(
            "Coarse P(cell)", coarse_probs[:-1].reshape(resolution, resolution).numpy(), log=True
        ),
        heatmap("Diagnostic selected cells", mask.reshape(resolution, resolution), limits=(0, 1)),
        placement_map(actions[legal], policy[legal]),
    ]
    output_maps = [heatmap("Ownership prediction (STM)", ownership, signed=True, limits=(-1, 1))]
    if sample.ownership is not None:
        output_maps.extend(
            [
                heatmap(
                    "Final ownership target (STM)", sample.ownership, signed=True, limits=(-1, 1)
                ),
                heatmap(
                    "Ownership prediction − target",
                    ownership - sample.ownership.numpy(),
                    signed=True,
                    limits=(-2, 2),
                ),
            ]
        )
    # Actual shared spatial features and dense representation of both critics.
    output_maps.extend(
        [
            heatmap(
                "Trunk pooled (separate legacy critics)"
                if getattr(model, "legacy_separate_heads", False)
                else "Value & score shared hidden",
                pooled.numpy(),
                signed=True,
            ),
            heatmap("Value & score spatial RMS", trunk.square().mean(1).sqrt()[0].numpy()),
            heatmap("Policy spatial context RMS", spatial.square().mean(1).sqrt()[0].numpy()),
        ]
    )
    top = torch.argsort(policy, descending=True)[:12]
    candidates = [
        {
            "action": action_name(int(actions[i])),
            "p": float(policy[i]),
            "logit": float(raw[i]),
            "local": float(local[i]),
            "features": exact[i].tolist(),
        }
        for i in top
        if legal[i]
    ]
    candidates.append(
        {
            "action": "pass",
            "p": pass_prob,
            "logit": float(pass_logit.item()),
            "local": None,
            "features": None,
        }
    )
    candidates.sort(key=lambda row: -row["p"])
    pass_visits = sample.visits[sample.target_actions == PASS].sum().item()
    root = info.get("root_comment") or {}
    actor = root.get("model" if sample.player == 0 else "opponent", root.get("model"))
    player_name = info.get("black_player" if sample.player == 0 else "white_player")
    counterfactual = bool(
        (actor and actor != identity)
        or (not actor and player_name and not player_name.startswith("neural-"))
    )
    utility_settings = root.get("search") or {}
    return {
        "ply": ply,
        "player": sample.player,
        "model": identity,
        "board_size": sample.board_size,
        "diameter": sample.diameter,
        "resolution": resolution,
        "feature_schema": schema,
        "features": move_features(schema),
        "globals": [
            {"name": name, "value": float(scalar)}
            for name, scalar in zip(
                feature_spec(density, schema=schema).get("globals", []),
                model.global_features(coarse, komi)[0] if model.config.global_inputs else [],
                strict=True,
            )
        ],
        "view": view,
        "move": action_name(view["action"]),
        "counterfactual": counterfactual,
        "actor": actor,
        "train_policy": ply in info["policy_training_plies"],
        "utility": head_utility(value.item(), score, stdev, sample.board_size, utility_settings),
        "utility_settings": utility_settings,
        "value": value.item(),
        "points_pct": 50 * (value.item() + 1),
        "score": score,
        "score_stdev": stdev,
        "score_points": score * sample.board_size**2,
        "outcome": sample.outcome,
        "score_target": (
            sample.score if schema >= 7 or sample.score is None else sample.score + relative_komi
        ),
        "coarse_pass": float(coarse_probs[-1]),
        "pass": pass_prob,
        "policy_mass": float(policy.sum()) + pass_prob,
        "pass_visits": pass_visits,
        "visits": int(sample.visits.sum()),
        "cells": len(selected),
        "coordinates": len(actions),
        "legal": int(legal.sum()),
        "policy": policy_maps,
        "heads": output_maps,
        "coarse": [
            coarse_plane_image(name, values, i, schema)
            for i, (name, values) in enumerate(
                zip(coarse_planes(schema), sample.coarse, strict=True)
            )
        ],
        "exact": [
            exact_feature_image(name, actions, exact[:, i])
            for i, name in enumerate(move_features(schema))
        ],
        "context": [
            heatmap(f"Policy spatial channel {i}", channel.numpy(), signed=True)
            for i, channel in enumerate(spatial[0])
        ],
        "candidates": candidates,
    }


PAGE = r"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ContinuGo · NN microscope</title>
<style>
[hidden]{display:none!important}:root{color-scheme:dark;font:14px system-ui;background:#0d1420;color:#dbe4f3}*{box-sizing:border-box}
body{margin:0}header{position:sticky;top:0;z-index:2;background:#172134;padding:10px 16px;display:flex;gap:12px;align-items:center;flex-wrap:wrap}
button,a,select{color:#edf4ff;background:#293950;border:1px solid #58718d;padding:5px 10px;border-radius:5px}input{flex:1;min-width:100px}button:disabled{opacity:.4}
main{padding:12px;display:grid;grid-template-columns:290px 1fr;gap:12px}.panel,section{background:#141f30;border:1px solid #2e4056;border-radius:8px;padding:10px;min-width:0}
aside{grid-row:span 3}#turn,#stats{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}.board-stack{position:relative;aspect-ratio:1}#played-overlay{position:absolute;inset:0;width:100%;height:100%;pointer-events:none}h2{font-size:15px;margin:0 0 8px}p{line-height:1.4}.muted,small{color:#9fadc2}#board{width:100%;background:#b99563;border-radius:6px}
.gallery{display:grid;grid-template-columns:repeat(auto-fit,minmax(115px,1fr));gap:6px}figure{margin:0;min-width:0;background:#101826;border-radius:4px;padding:5px}
figure img{width:100%;max-height:155px;object-fit:contain;image-rendering:pixelated;background:repeating-conic-gradient(#243044 0% 25%,#172134 0% 50%) 50%/8px 8px}
#policy{display:contents}#visits-board,#move-board{width:100%;aspect-ratio:1}.move-map-stack{position:relative;aspect-ratio:1}#policy-gallery #move-overlay{position:absolute;inset:0;width:100%;height:100%;max-height:none;background:none;pointer-events:none}#policy-gallery{grid-template-columns:repeat(auto-fit,minmax(min(160px,100%),1fr))}#policy img{max-height:none;aspect-ratio:1}
#players{margin:12px 0;line-height:1.4}.player-row+.player-row{margin-top:4px}.player-name{display:block;font-size:12px;overflow-wrap:anywhere}#turn{margin-top:12px}aside small{overflow-wrap:anywhere}figcaption{font-size:11px;overflow-wrap:anywhere}figure small{font-size:10px}#stats{font-variant-numeric:tabular-nums;line-height:1.7}.stat-row{display:flex;justify-content:space-between;gap:1ch}.stat-number{white-space:nowrap;text-align:right}
#inputs{grid-column:2;display:grid;grid-template-columns:1fr 1fr;gap:12px}#inputs .gallery{grid-template-columns:repeat(6,minmax(0,1fr))}
#inputs .global-inputs figcaption{margin-bottom:8px}#inputs .global-inputs small{display:block;overflow-wrap:anywhere;margin-bottom:8px}#inputs .global-inputs strong{display:block;color:#dbe4f3;font-size:14px;font-variant-numeric:tabular-nums}
#inputs img{max-height:125px}details{grid-column:1/-1}table{border-collapse:collapse;width:100%;font-size:12px}th,td{text-align:right;padding:5px;border-bottom:1px solid #304159}th:first-child,td:first-child{text-align:left}
dialog{max-width:94vw;max-height:94vh;background:#172134;color:#fff;border:1px solid #62758d}dialog::backdrop{background:#000b}
.image-zoom{display:block;width:100%;padding:0;border:0;background:none}.image-zoom img{display:block}.image-zoom,.move-map-stack{cursor:zoom-in}
#image-preview{inset:0;margin:0;width:100vw;height:100dvh;max-width:none;max-height:none;padding:12px;border:0;background:none;overflow:hidden}
#image-preview[open]{display:grid;place-items:center}#image-preview button{position:absolute;top:12px;right:12px}
#image-preview img{width:min(100%,calc((100dvh - 24px) * var(--image-ratio,1)));height:auto;max-height:100%;object-fit:contain;image-rendering:pixelated;background:repeating-conic-gradient(#243044 0% 25%,#172134 0% 50%) 50%/8px 8px}
@media(min-width:2100px){figure img{max-height:195px}#inputs img{max-height:160px}}@media(max-width:1200px){main{grid-template-columns:240px 1fr}#inputs{grid-template-columns:1fr}#inputs .gallery{grid-template-columns:repeat(6,1fr)}}@media(max-width:750px){main{display:block}aside,section,#inputs{margin-bottom:12px}#inputs{display:block}#inputs .gallery{grid-template-columns:repeat(3,1fr)}}
</style>
<header><strong>ContinuGo · NN microscope</strong><button id="prev">←</button><span id="position"></span><button id="next">→</button><input id="slider" type="range" min="0" value="0"><button id="sgf" type="button" aria-live="polite" title="Copy the complete original SGF, including all annotations">Copy SGF</button></header>
<p id="notice" class="panel" style="margin:12px" role="status" hidden></p>
<details id="skipped" class="panel" style="margin:12px" hidden><summary id="skippedtitle"></summary><ul id="skiplist"></ul></details>
<main><aside class="panel"><div class="board-stack"><div id="board"></div><svg id="played-overlay" viewBox="0 0 1000 1000" aria-label="Move played"><path id="played" fill="none" stroke="#ff701f" stroke-width="5"/></svg></div><h2 id="turn"></h2><div id="stats"></div><div id="players" class="muted" hidden></div><p class="muted">Pre-move position. Orange cross = move played. All network quantities are side-to-move relative, not always Black.</p><p class="muted">Diagnostic checkpoint replay, not a live tree trace. Complete top-ranked cells + recorded visit/move cells; live search also uses seeded exploration and independent proposals.</p><p class="muted">Blue = negative, orange = positive for signed maps. Other maps: dark → bright. Transparent checkerboard = not evaluated. Probability/visit pixels sum; exact features/logits average.</p><small id="provenance"></small></aside>
<section><h2>Hierarchical policy · coarse → exact → search</h2><div id="policy-gallery" class="gallery"><div id="policy"></div><figure><div id="move-map-stack" class="move-map-stack" role="button" tabindex="0" aria-label="Enlarge placement probability image"><div id="move-board"></div><img id="move-overlay" alt="Redistributed P(move)"></div><figcaption>Redistributed P(move)</figcaption><small id="move-range"></small></figure><figure><div id="visits-board"></div><figcaption>MCTS visits (recorded)</figcaption></figure></div></section>
<section><h2>Critics & ownership · shared trunk input, separate heads</h2><div id="heads" class="gallery"></div></section>
<div id="inputs"><section><h2 id="coarsetitle">Every coarse input plane</h2><div id="coarse" class="gallery"></div></section><section><h2>Every exact move input feature</h2><div id="exact" class="gallery"></div></section></div>
<details class="panel"><summary>All projected policy-context input channels</summary><p>These shared spatial channels feed the coarse cell head and are bilinearly sampled at each exact coordinate before adding the exact-feature projection. RMS above is only a summary; these are the individual channel values.</p><div id="context" class="gallery"></div></details>
<details class="panel"><summary>Top diagnostic policy actions · exact feature values & methodology</summary><p>Local softmax uses all legal coordinates in each complete selected cell. Final policy redistributes placement mass over nonempty selected cells, preserving global coarse pass probability (or pass=1 if none). Input planes use fixed [0,1] scales except uncapped liberty areas; every map shows its range. Value is expected win/draw/loss outcome; “points” counts draws as half, not strict win probability. Score is the expected final margin. ±1σ is the predicted spread of final margins, not an error bar on win percentage. Stone units divide by stone-disc area. Ownership is auxiliary, not used in search. This report does not recompute ratings or change SGF training labels.</p><div style="overflow:auto"><table id="candidates"></table></div></details></main>
<dialog id="sgfcopy"><button id="copyclose" type="button">Close</button><h2>Copy the complete annotated SGF</h2><p>Automatic clipboard access was blocked. Press Ctrl+C or ⌘C to copy the selected text.</p><textarea id="sgftext" readonly aria-label="Complete original SGF" style="width:75vw;height:45vh;box-sizing:border-box"></textarea></dialog>
<dialog id="image-preview" aria-label="Enlarged image"><img id="preview-image" alt=""><button id="preview-close" type="button" aria-label="Close enlarged image" autofocus>✕</button></dialog>
"""

SCRIPT = r"""
<script>
'use strict';
const data=JSON.parse(document.getElementById('data').textContent), frames=data.frames;
const $=id=>document.getElementById(id), fmt=(v,n=3)=>v==null?'unk':Number(v).toFixed(n);
const signed=(v,n=2)=>v==null?'unk':(Number(v)<0?'-':'+')+Math.abs(Number(v)).toFixed(n);
let index=0, viewer=null, visitsViewer=null, moveViewer=null, copyFeedbackTimer=null;
const sgfText=new TextDecoder().decode(Uint8Array.from(atob(data.sgf.split(',')[1]),c=>c.charCodeAt(0)));
function legacyCopySGF(){
const previous=document.activeElement,field=document.createElement('textarea');
field.value=sgfText;field.readOnly=true;field.style.cssText='position:fixed;left:0;top:0;opacity:0';document.body.append(field);
try{field.focus();field.select();field.setSelectionRange(0,field.value.length);return document.execCommand('copy')}
finally{field.remove();if(previous)previous.focus()}
}
async function copySGF(){
const button=$('sgf');clearTimeout(copyFeedbackTimer);button.textContent='Copy SGF';button.disabled=true;
try{
let copied=false;
if(window.isSecureContext&&navigator.clipboard&&typeof navigator.clipboard.writeText==='function'){
try{await navigator.clipboard.writeText(sgfText);copied=true}catch(error){}
}
if(!copied){try{copied=legacyCopySGF()}catch(error){}}
if(copied){button.textContent='Copied ✓';copyFeedbackTimer=setTimeout(()=>{button.textContent='Copy SGF'},1200)}
else{$('sgftext').value=sgfText;$('sgfcopy').showModal();$('sgftext').focus();$('sgftext').select();$('sgftext').setSelectionRange(0,sgfText.length)}
}finally{button.disabled=false}
}
function enlargeImage(img){
const dialog=$('image-preview'),preview=$('preview-image');
preview.style.setProperty('--image-ratio',img.naturalHeight?img.naturalWidth/img.naturalHeight:1);
preview.alt=img.alt;preview.src=img.src;dialog.showModal();
}
function gallery(id,images){$(id).replaceChildren(...images.map(image=>{const f=document.createElement('figure'),img=document.createElement('img'),c=document.createElement('figcaption'),s=document.createElement('small'),zoom=document.createElement('button');img.src=image.src;img.alt=image.name;c.textContent=image.name;const compact=id==='coarse'||id==='exact';s.textContent=compact?`${fmt(image.low,2)} … ${fmt(image.high,2)}`:`${fmt(image.low)} … ${fmt(image.high)} ${image.note}`;img.title=compact?`${s.textContent} ${image.note}`:s.textContent;zoom.type='button';zoom.className='image-zoom';zoom.setAttribute('aria-label',`Enlarge ${image.name}`);zoom.onclick=()=>enlargeImage(img);zoom.append(img);f.append(zoom,c,s);return f}))}
function board(f){
if(moveViewer)moveViewer.update({move:f.ply});
else moveViewer=ContinugoViewer.mount($('move-board'),{sgf:sgfText,move:f.ply,showPolicy:false,hover:true,backgroundColor:'#1e1937',blackColor:'#000'});
const placement=f.policy.find(image=>image.name==='Redistributed P(move)');
$('move-overlay').src=placement.src;$('move-range').textContent=`${fmt(placement.low)} … ${fmt(placement.high)} · log intensity`;
if(visitsViewer)visitsViewer.update({move:f.ply});
else visitsViewer=ContinugoViewer.mount($('visits-board'),{sgf:sgfText,move:f.ply,showPolicy:true,hover:true});
if(viewer)viewer.update({move:f.ply});
else viewer=ContinugoViewer.mount($('board'),{sgf:sgfText,move:f.ply,showPolicy:false,hover:true});
const action=f.view.action,x=action%1000,y=Math.floor(action/1000);
$('played').setAttribute('d',action===1000000?'':`M${x-15} ${y}h30 M${x} ${y-15}v30`);
}
function moveCode(action){
if(action===1000000)return '[]';
const alphabet='abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ',x=action%1000,y=Math.floor(action/1000);
return '['+alphabet[Math.floor(x/52)]+alphabet[x%52]+alphabet[Math.floor(y/52)]+alphabet[y%52]+']';
}
function show(i){if(!frames.length)return;index=Math.max(0,Math.min(frames.length-1,i));const f=frames[index];$('slider').value=index;$('prev').disabled=!index;$('next').disabled=index===frames.length-1;$('position').textContent=`Move ${f.ply+1} / ${data.moves||frames.length} · view ${index+1}/${frames.length}`;$('turn').textContent=`${f.player?'White':'Black'} to play ${moveCode(f.view.action)}${f.counterfactual?' · counterfactual NN':''}`;
$('stats').replaceChildren();
const scoreSigma=f.score_stdev*f.board_size**2;
for(const [label,value] of [
  [`Value ${signed(f.value)}`,`${fmt(f.points_pct,1)}%`],
  [`Score ${signed(f.score)}`,signed(f.score_points,2)],
  ...(scoreSigma>0?[['Score σ',fmt(scoreSigma,2)]]:[]),
  ['Head utility',signed(f.utility)],
  [`Final Score ${signed(f.score_target)}`,signed(f.score_target==null?null:f.score_target*f.board_size**2)],
  [`P(pass) ${fmt(f.coarse_pass,2)} / final ${fmt(f.pass,2)}`,null],
  [`Playouts ${f.visits}`,`${f.pass_visits} pass`],
]){
if(value===null){const row=document.createElement('div');row.textContent=label;$('stats').append(row);continue}
const row=document.createElement('div'),left=document.createElement('span'),right=document.createElement('span');
row.className='stat-row';right.className='stat-number';left.textContent=label;right.textContent=value;row.append(left,right);$('stats').append(row);
}
for(const text of [`${f.board_size}x${f.board_size} · ${f.resolution}² coarse · input v${f.feature_schema||4}`,`${f.cells} cells`,`${f.legal} legal / ${f.coordinates} evaluated`]){const d=document.createElement('div');d.textContent=text;$('stats').append(d)}
$('coarsetitle').textContent=`Every coarse input plane (${f.coarse.length})`;$('provenance').textContent=`Checkpoint SHA256 ${f.model} · SGF SHA256 ${data.sgf_sha256}`;board(f);for(const name of ['policy','heads','coarse','exact','context'])gallery(name,name==='policy'?f[name].filter(image=>image.name!=='Redistributed P(move)'):f[name]);
if((f.globals||[]).length){const tile=document.createElement('figure'),caption=document.createElement('figcaption');tile.className='global-inputs';caption.textContent='Global scalar inputs';tile.append(caption);for(const g of f.globals){const row=document.createElement('small'),value=document.createElement('strong');row.textContent=g.name;value.textContent=fmt(g.value,2);row.append(value);tile.append(row)}$('coarse').prepend(tile)}
const features=f.features||data.features,table=$('candidates');table.replaceChildren();let tr=document.createElement('tr');for(const name of ['Action','P(move)','Raw logit','P(move|cell)',...features]){const th=document.createElement('th');th.textContent=name;tr.append(th)}table.append(tr);for(const row of f.candidates){tr=document.createElement('tr');for(const value of [row.action,fmt(row.p,6),fmt(row.logit),fmt(row.local,6),...(row.features||features.map(()=>null)).map(v=>fmt(v))]){const td=document.createElement('td');td.textContent=value;tr.append(td)}table.append(tr)}}
for(const [color,name] of Object.entries(data.players||{})){
  if(!name)continue;
  const row=document.createElement('div'),label=document.createElement('span'),player=document.createElement('span');
  row.className='player-row';label.textContent=`${color}:`;player.className='player-name';player.textContent=name;
  row.append(label,player);$('players').append(row);$('players').hidden=false;
}
const skipped=data.skipped||[];if(skipped.length){$('skipped').hidden=false;$('skippedtitle').textContent=`${skipped.length} moves skipped (random or unsupported network)`;for(const s of skipped){const li=document.createElement('li');li.textContent=`Move ${s.ply+1} · ${s.player?'White':'Black'}: ${s.reason}`;$('skiplist').append(li)}}
if(!frames.length){document.querySelector('main').hidden=true;$('notice').hidden=false;$('notice').textContent='No moves can be visualized with the available supported checkpoints. See the skipped-move reasons below; the original annotated game is available through Copy SGF.';$('position').textContent=`0 visualizable / ${data.moves||0} moves`;for(const id of ['slider','prev','next'])$(id).disabled=true}
$('slider').max=Math.max(0,frames.length-1);$('slider').oninput=e=>show(+e.target.value);$('prev').onclick=()=>show(index-1);$('next').onclick=()=>show(index+1);$('copyclose').onclick=()=>$('sgfcopy').close();$('sgf').onclick=copySGF;
$('preview-image').onload=e=>{const img=e.target;img.style.setProperty('--image-ratio',img.naturalWidth/img.naturalHeight)};
$('preview-close').onclick=()=>$('image-preview').close();
$('image-preview').onclick=e=>{if(e.target===e.currentTarget)e.currentTarget.close()};
$('move-map-stack').onclick=()=>enlargeImage($('move-overlay'));
$('move-map-stack').onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();e.currentTarget.click()}};
document.addEventListener('keydown',e=>{if($('sgfcopy').open||$('image-preview').open||['INPUT','SELECT','TEXTAREA'].includes(e.target.tagName))return;if(['ArrowLeft','ArrowRight','Home','End'].includes(e.key)){e.preventDefault();show(e.key==='Home'?0:e.key==='End'?frames.length-1:index+(e.key==='ArrowRight'?1:-1))}});show(0);
</script></html>
"""


RATED_MODE = "rated-own-actor-v2"


def viewer_script(bundle=None):
    """Inline the shared viewer so reports remain usable offline and movable."""
    path = Path(
        bundle
        or os.environ.get("CONTINUGO_VIEWER_BUNDLE")
        or (
            Path(__file__).resolve().parents[3]
            / "continugo/frontend/viewer/dist/continugo-viewer.js"
        )
    )
    try:
        source = path.read_text(encoding="utf-8")
    except OSError as error:
        raise OSError(
            f"Cannot read viewer bundle {path}. Build it in ../continugo with "
            "`mise run //frontend:build-viewer`, or set CONTINUGO_VIEWER_BUNDLE "
            "(or --viewer-bundle)."
        ) from error
    return (
        "<script>\n"
        + re.sub(r"</script", r"<\\/script", source, flags=re.IGNORECASE)
        + "\n</script>"
    )


def _write_report(
    sgf, output, info, players, reasons, *, binary=None, rated=False, viewer_bundle=None
):
    """Keep unsupported/random plies out of navigation, never substitute another net."""
    bundle = viewer_script(viewer_bundle)
    output.parent.mkdir(parents=True, exist_ok=True)
    skipped = []
    with output.open("x", encoding="utf-8") as stream:
        try:
            stream.write(PAGE)
            stream.write(bundle)
            stream.write('<script id="data" type="application/json">')
            schema = next(
                (
                    getattr(player[0], "feature_schema", SCHEMA_VERSION)
                    for player in players
                    if player
                ),
                SCHEMA_VERSION,
            )
            metadata = {
                "features": move_features(schema),
                "sgf_sha256": info["file_sha256"],
                "moves": info["moves"],
                "players": {"Black": info.get("black_player"), "White": info.get("white_player")},
                "mode": RATED_MODE if rated else "checkpoint-replay",
                "actors": [
                    (info.get("root_comment") or {}).get(key) for key in ("model", "opponent")
                ],
                "sgf": "data:application/x-go-sgf;base64,"
                + base64.b64encode(sgf.read_bytes()).decode(),
            }
            stream.write(json_safe(metadata)[:-1] + ',"frames":[')
            count = 0
            with FeatureClient(binary) if any(players) else nullcontext() as client:
                for ply in range(info["moves"]):
                    loaded = players[ply % 2]
                    reason = reasons[ply % 2]
                    result = None
                    if loaded is not None:
                        try:
                            result = frame(client, sgf, ply, loaded, info)
                        except (ValueError, RuntimeError) as error:
                            if not rated:
                                raise
                            reason = f"Visualization unavailable: {error}"
                    if result is None:
                        skipped.append({"ply": ply, "player": ply % 2, "reason": reason})
                        continue
                    if rated and result["counterfactual"]:
                        raise ValueError("rated visualization must use the mover's own network")
                    if count:
                        stream.write(",")
                    stream.write(json_safe(result))
                    count += 1
                    print(
                        f"NN viewer: {html.escape(sgf.name)} move {ply + 1}/{info['moves']}",
                        file=sys.stderr,
                    )
            stream.write('],"skipped":' + json_safe(skipped) + "}</script>" + SCRIPT)
        except BaseException:
            output.unlink(missing_ok=True)
            raise
    return output


def generate_rated(sgf, output, info, checkpoints, *, binary=None, viewer_bundle=None):
    """Best-effort visualizable turns, strict identity, explicit omissions otherwise.

    `info` must already be validated with the game's matching frozen rules runtime.
    Unsupported historic architectures remain unsupported, not migrated or padded
    with invented score/ownership heads.
    """
    players, reasons = [], []
    root = info["root_comment"]
    for actor in (root["model"], root["opponent"]):
        loaded = None
        if actor == "random-no-eye-fill-v1":
            reason = "Random bot has no neural network"
        elif not checkpoints.get(actor):
            reason = f"Matching checkpoint unavailable ({actor})"
        else:
            path = Path(checkpoints[actor])
            if hashlib.sha256(path.read_bytes()).hexdigest() != actor:
                raise ValueError(f"rated checkpoint SHA256 mismatch: {path}")
            try:
                loaded = load_checkpoint(path)
                reason = ""
            except (ValueError, RuntimeError, KeyError, TypeError) as error:
                reason = f"Unsupported checkpoint architecture/features: {error}"
        players.append(loaded)
        reasons.append(reason)
    return _write_report(
        Path(sgf), Path(output), info, players, reasons, binary=binary, rated=True,
        viewer_bundle=viewer_bundle,
    )


def generate(sgf, checkpoint, output, *, white_checkpoint=None, binary=None, viewer_bundle=None):
    sgf, output = Path(sgf), Path(output)
    black = load_checkpoint(checkpoint)
    white = (
        black
        if white_checkpoint is None or Path(white_checkpoint) == Path(checkpoint)
        else load_checkpoint(white_checkpoint)
    )
    info = inspect_game(sgf, black[1], binary)
    if not info["moves"]:
        raise ValueError("game has no moves")
    root = info.get("root_comment") or {}
    for loaded, key in [(black, "model"), (white, "opponent")]:
        expected = root.get(key)
        if expected and len(expected) == 64 and expected != loaded[2]:
            raise ValueError(f"checkpoint SHA256 does not match SGF {key}: {expected}")
    # Self-play records have one identity, arena records have color-specific ones.
    if not root.get("opponent") and root.get("model") == black[2] and white[2] != black[2]:
        raise ValueError("self-play requires the same checkpoint for both colors")
    players, reasons = [black, white], ["", ""]
    for color, key in enumerate(("model", "opponent")):
        if root.get(key) == "random-no-eye-fill-v1":
            players[color] = None
            reasons[color] = "Random bot has no neural network"
    return _write_report(
        sgf, output, info, players, reasons, binary=binary, viewer_bundle=viewer_bundle
    )


def generate_saved(sgf, output, *, model_store=None, binary=None, viewer_bundle=None):
    """Render one archived rated SGF using its recorded checkpoint identities."""
    from . import archive
    from .rating_store import GAME_NAME

    sgf, output = Path(sgf).resolve(), Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"output already exists: {output}")
    match = GAME_NAME.fullmatch(sgf.name)
    if match is None:
        raise ValueError("expected a rated Black-vs-White-seedN.sgf, or supply --checkpoint")
    archive_root = Path(__file__).resolve().parents[2] / "artifacts"
    stores = [Path(model_store).resolve()] if model_store else [
        *(p.parent for p in sgf.parents if p.name == "sgfs"),
        archive_root,
        *(p.parent for p in sorted(archive_root.glob("*/models"))),
    ]
    info = inspect_game(sgf, binary=binary)
    root = info.get("root_comment") or {}
    checkpoints = {}
    for color, key in (("black", "model"), ("white", "opponent")):
        identity = root.get(key)
        if identity == "random-no-eye-fill-v1":
            continue
        player = re.fullmatch(r"([A-Za-z0-9_-]+)-(r\d+)", match[color])
        if not player or not isinstance(identity, str) or not re.fullmatch(r"[0-9a-f]{64}", identity):
            raise ValueError(f"missing saved checkpoint identity for {match[color]}")
        for store in dict.fromkeys(stores):
            path = store / "models" / player[1] / player[2] / "checkpoint.pt"
            if path.is_file() and archive.digest(path) == identity:
                checkpoints[identity] = path
                break
    if not checkpoints:
        raise ValueError("no matching saved checkpoints; try --model-store or --checkpoint")

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".nn-", dir=output.parent) as tmp:
        draft = Path(tmp) / "report.html"
        generate_rated(sgf, draft, info, checkpoints, binary=binary, viewer_bundle=viewer_bundle)
        archive.seal_file(draft)
        os.link(draft, output)  # Atomic publication without overwriting an existing report.
        archive.sync_directory(output.parent)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("game", type=Path, nargs="?", metavar="SGF")
    source.add_argument("--sgf", type=Path, help="alternative to positional SGF")
    parser.add_argument("--checkpoint", type=Path, help="Black checkpoint; both colors by default")
    parser.add_argument("--model-store", type=Path, help="search this saved-model store only")
    parser.add_argument("--white-checkpoint", type=Path)
    parser.add_argument("--output", type=Path, help="default: SGF path with .nn.html suffix")
    parser.add_argument("--feature-binary", type=Path)
    parser.add_argument("--viewer-bundle", type=Path, help="built continugo-viewer.js")
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args(argv)
    if args.threads < 1:
        parser.error("--threads must be positive")
    if args.white_checkpoint is not None and args.checkpoint is None:
        parser.error("--white-checkpoint requires --checkpoint")
    if args.model_store is not None and args.checkpoint is not None:
        parser.error("--model-store cannot be used with --checkpoint")
    torch.set_num_threads(args.threads)
    sgf = args.game or args.sgf
    output = args.output or sgf.with_suffix(".nn.html")
    options = dict(binary=args.feature_binary, viewer_bundle=args.viewer_bundle)
    try:
        if args.checkpoint is None:
            path = generate_saved(sgf, output, model_store=args.model_store, **options)
        else:
            path = generate(sgf, args.checkpoint, output,
                            white_checkpoint=args.white_checkpoint, **options)
    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(1, f"NN viewer: {error}\n")
    print(path)


if __name__ == "__main__":
    main()
