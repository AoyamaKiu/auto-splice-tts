"""Offline Developer QA Studio for Huozi TTS (port 8766)."""

from __future__ import annotations

import argparse
import base64
import io
import json
import random
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import numpy as np
import soundfile as sf

from ..aligner.slice_aligner import _normalize_slice
from .build_tonal_bank import (
    DEFAULT_APPROVED_PATH,
    DEFAULT_BLACKLIST_PATH,
    DEFAULT_CUSTOM_TRIMS_PATH,
)
from .synthesize import DEFAULT_INDEX_PATH, DEFAULT_PHRASE_INDEX_PATH

DEFAULT_REVIEWED_PATH = Path("output/huozi_bank/reviewed.json")

HTML_STUDIO = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>开发者质检前端 · Huozi Dev Studio</title>
<style>
  :root { --bg:#0b1120; --panel:#1e293b; --border:#334155; --text:#f1f5f9; --muted:#94a3b8; --accent:#38bdf8; --green:#22c55e; --red:#ef4444; --amber:#f59e0b; }
  * { box-sizing:border-box; }
  body { font-family:system-ui,-apple-system,"Microsoft YaHei",sans-serif; background:var(--bg); color:var(--text); margin:0; display:flex; flex-direction:column; height:100vh; }
  header { background:var(--panel); border-bottom:1px solid var(--border); padding:10px 18px; display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px; }
  header h1 { font-size:1.1rem; margin:0; }
  .stats { display:flex; gap:14px; font-size:0.85rem; color:var(--muted); }
  .stats b { color:var(--text); }
  .main { display:flex; flex:1; min-height:0; }
  .sidebar { width:370px; border-right:1px solid var(--border); display:flex; flex-direction:column; background:#0f172a; }
  .view-tabs { display:flex; border-bottom:1px solid var(--border); background:#111827; }
  .view-tab { flex:1; text-align:center; padding:8px; font-size:0.84rem; font-weight:600; cursor:pointer; color:var(--muted); border-bottom:2px solid transparent; }
  .view-tab.active { color:var(--accent); border-bottom-color:var(--accent); background:#0f172a; }
  .filters { padding:10px; border-bottom:1px solid var(--border); display:grid; grid-template-columns:1fr 1fr; gap:6px; }
  .filters input, .filters select { background:var(--panel); color:var(--text); border:1px solid var(--border); border-radius:6px; padding:5px 8px; font-size:0.82rem; width:100%; }
  .filters .span2 { grid-column:span 2; }
  .syl-bar { padding:8px 10px; border-bottom:1px solid var(--border); display:none; flex-direction:column; gap:6px; background:#0b1324; }
  .syl-bar.show { display:flex; }
  .syl-mode-row { display:flex; gap:6px; align-items:center; justify-content:space-between; flex-wrap:wrap; font-size:0.8rem; }
  .syl-mode-row button { padding:4px 8px; font-size:0.76rem; }
  .syl-mode-row button.active { background:var(--accent); color:#0f172a; }
  .az-bar { display:flex; flex-wrap:wrap; gap:3px; }
  .az-btn { padding:2px 5px; font-size:0.72rem; border-radius:4px; background:#1e293b; color:var(--muted); cursor:pointer; border:0; }
  .az-btn.active { background:var(--accent); color:#0f172a; font-weight:700; }
  .syl-card { padding:9px 12px; border-bottom:1px solid #1e293b; cursor:pointer; display:flex; justify-content:space-between; align-items:center; font-size:0.84rem; }
  .syl-card:hover { background:#1e293b; }
  .syl-card .syl-name { font-weight:700; font-size:0.95rem; color:#e2e8f0; }
  .syl-card .syl-counts { display:flex; gap:6px; font-size:0.74rem; color:var(--muted); }
  .syl-back { padding:7px 10px; background:#172554; border-bottom:1px solid var(--border); display:flex; justify-content:space-between; align-items:center; font-size:0.82rem; }
  .syl-back button { padding:4px 8px; font-size:0.76rem; }
  .list { flex:1; overflow-y:auto; }
  .item { padding:8px 12px; border-bottom:1px solid #1e293b; cursor:pointer; display:flex; justify-content:space-between; align-items:center; font-size:0.84rem; gap:6px; }
  .item:hover { background:#1e293b; }
  .item.reviewed { opacity: 0.72; }
  .item.active { background:#1d4ed8; opacity: 1; }
  .tag { font-size:0.72rem; padding:2px 6px; border-radius:4px; margin-left:4px; }
  .tag.approved { background:#14532d; color:#bbf7d0; }
  .tag.blacklisted { background:#7f1d1d; color:#fecaca; }
  .tag.custom_trimmed { background:#78350f; color:#fde68a; }
  .tag.reviewed { background:#334155; color:#cbd5e1; }
  .tag.src { background:#1e293b; color:#93c5fd; }
  .pager { padding:8px; border-top:1px solid var(--border); display:flex; justify-content:space-between; align-items:center; font-size:0.82rem; }
  .editor { flex:1; padding:18px; display:flex; flex-direction:column; gap:14px; overflow-y:auto; }
  .card { background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:14px; }
  .rand-bar { display:flex; gap:10px; align-items:center; flex-wrap:wrap; padding-bottom:10px; margin-bottom:10px; border-bottom:1px solid var(--border); }
  .rand-bar select { background:#0f172a; color:var(--text); border:1px solid var(--border); border-radius:6px; padding:6px 10px; font-size:0.84rem; }
  .toast { padding:8px 12px; border-radius:6px; font-size:0.84rem; display:none; }
  .toast.show { display:block; }
  .toast.info { background:#1e3a8a; color:#dbeafe; }
  .toast.warn { background:#78350f; color:#fef3c7; }
  canvas { width:100%; height:200px; background:#090d16; border-radius:8px; border:1px solid var(--border); cursor:ew-resize; display:block; }
  .controls { display:flex; gap:10px; flex-wrap:wrap; align-items:center; }
  button { border:0; border-radius:6px; padding:8px 14px; font-weight:600; cursor:pointer; font-size:0.85rem; background:#334155; color:var(--text); }
  button.primary { background:var(--accent); color:#0f172a; }
  button.ok { background:var(--green); color:#052e16; }
  button.bad { background:var(--red); color:#fff; }
  button.warn { background:var(--amber); color:#451a03; }
  .kbd { font-size:0.75rem; color:var(--muted); margin-top:6px; }
  .meta { display:flex; gap:16px; flex-wrap:wrap; font-size:0.88rem; color:var(--muted); }
  .meta b { color:var(--text); }
</style>
</head>
<body>
<header>
  <h1>籽岷活字质检工作台 · Dev Studio (8766)</h1>
  <div class="stats" id="statsBar">加载中...</div>
</header>
<div class="main">
  <div class="sidebar">
    <div class="view-tabs">
      <div class="view-tab active" id="tabList" onclick="switchView('list')">列表视图</div>
      <div class="view-tab" id="tabSyllable" onclick="switchView('syllable')">按音节分类</div>
    </div>
    <div class="filters">
      <select id="fBank" onchange="onFilterChanged(true)">
        <option value="single">单字库 (tonal)</option>
        <option value="phrase">词组库 (phrase)</option>
      </select>
      <select id="fStatus" onchange="onFilterChanged(false)">
        <option value="all">全部状态</option>
        <option value="unseen">未看过（待审查）</option>
        <option value="reviewed">已看过</option>
        <option value="unreviewed">未审核（未通过/未拉黑）</option>
        <option value="approved">已通过</option>
        <option value="blacklisted">已拉黑</option>
        <option value="custom_trimmed">已手修</option>
      </select>
      <input class="span2" id="fQuery" placeholder="检索: 拼音(men/men5) / 汉字 / 原句 / 来源(EP1,SU)" onkeydown="if(event.key==='Enter'){onFilterChanged(false)}">
      <select id="fSort" onchange="onFilterChanged(false)">
        <option value="priority">排序: 合成优先级</option>
        <option value="expressiveness">排序: 夸张度</option>
        <option value="duration">排序: 时长(长→短)</option>
        <option value="duration_asc">排序: 时长(短→长)</option>
      </select>
      <input id="fTone" placeholder="声调 (1-5)" onkeydown="if(event.key==='Enter'){onFilterChanged(false)}">
      <input id="fMinDur" placeholder="最小时长 ms" type="number" onkeydown="if(event.key==='Enter'){onFilterChanged(false)}">
      <input id="fMaxDur" placeholder="最大时长 ms" type="number" onkeydown="if(event.key==='Enter'){onFilterChanged(false)}">
      <input id="fMinExpr" placeholder="最小夸张度 0-1" type="number" step="0.05" onkeydown="if(event.key==='Enter'){onFilterChanged(false)}">
      <button class="primary" onclick="onFilterChanged(false)">筛选</button>
    </div>
    <div class="syl-bar" id="sylBar">
      <div class="syl-mode-row">
        <div>
          <button id="btnSylBase" class="active" onclick="setSylMode('base')">无调音节</button>
          <button id="btnSylTone" onclick="setSylMode('tone')">带调音节</button>
        </div>
        <label style="display:flex;align-items:center;gap:4px;cursor:pointer;">
          <input type="checkbox" id="chkOnlyUnseenSyl" onchange="loadSyllableGroups()"> 仅看尚有未看项
        </label>
      </div>
      <div class="az-bar" id="azBar"></div>
    </div>
    <div class="syl-back" id="sylBackBar" style="display:none;">
      <span id="sylBackTitle">音节: -</span>
      <button onclick="backToSyllableDir()">← 返回音节目录</button>
    </div>
    <div class="list" id="itemList"></div>
    <div class="pager" id="pagerBar">
      <button onclick="if(page>1){page--;loadItems()}">上一页</button>
      <span id="pageInfo">1 / 1</span>
      <button onclick="if(page<totalPages){page++;loadItems()}">下一页</button>
    </div>
  </div>
  <div class="editor">
    <div class="card">
      <div class="rand-bar">
        <button class="primary" onclick="randomUnseen()">🎲 随机抽查 (R)</button>
        <select id="randScope">
          <option value="top3">主力优先抽查 (各音节 Top-3 未看)</option>
          <option value="all">全库随机抽查 (全部未看)</option>
        </select>
        <label style="font-size:0.82rem;color:var(--muted);display:flex;align-items:center;gap:4px;cursor:pointer;">
          <input type="checkbox" id="chkAutoReview" checked> 抽完自动标已看
        </label>
        <span id="randPoolInfo" style="font-size:0.8rem;color:var(--muted);"></span>
      </div>
      <div class="toast" id="toastMsg"></div>
      <div class="meta" id="itemMeta">请从左侧选择切片，或按 R 进行随机抽查</div>
    </div>
    <div class="card">
      <canvas id="waveCanvas" width="960" height="200"></canvas>
      <div class="controls" style="margin-top:12px;">
        <button class="primary" onclick="playTrim()">试听选区 (Space)</button>
        <button onclick="playContext()">试听上下文 ±150ms (C)</button>
        <button class="warn" onclick="saveTrim()">保存裁剪 (S)</button>
        <button class="ok" onclick="approveNext()">通过置顶 → 下一条 (A)</button>
        <button class="bad" onclick="blacklistNext()">拉黑排除 → 下一条 (D)</button>
        <button onclick="markReviewedNext()">标为已看 → 下一条 (V)</button>
        <button onclick="toggleUnreview()">取消已看</button>
        <button onclick="stepItem(-1)">← 上一条</button>
        <button onclick="stepItem(1)">下一条 →</button>
      </div>
      <div class="kbd" id="trimReadout">选区：-</div>
      <div class="kbd">快捷键：R=随机抽查 | Space=试听选区 | C=试听上下文 | S=保存裁剪 | A=通过并下一条 | D=拉黑并下一条 | V=标为已看并下一条 | ←/→=切换 | 鼠标拖拽左右绿线微调边界</div>
    </div>
    <audio id="audioCtx" style="display:none"></audio>
  </div>
</div>
<script>
let page = 1, totalPages = 1, items = [], curIdx = -1, curItem = null, curCtx = null, dragHandle = null;
let viewMode = 'list', sylMode = 'base', sylInitial = '', activeSyllable = '';
const canvas = document.getElementById('waveCanvas');
const ctx2d = canvas.getContext('2d');

function showToast(msg, kind = 'info') {
  const el = document.getElementById('toastMsg');
  if (!msg) { el.className = 'toast'; el.textContent = ''; return; }
  el.className = `toast show ${kind}`;
  el.textContent = msg;
}

function buildFilterParams(extra = {}) {
  const p = new URLSearchParams({
    bank: document.getElementById('fBank').value,
    status: document.getElementById('fStatus').value,
    q: document.getElementById('fQuery').value,
    sort: document.getElementById('fSort').value,
    tone: document.getElementById('fTone').value,
    min_dur: document.getElementById('fMinDur').value,
    max_dur: document.getElementById('fMaxDur').value,
    min_expr: document.getElementById('fMinExpr').value,
  });
  if (activeSyllable) {
    p.set('syllable', activeSyllable);
    p.set('syllable_mode', sylMode);
  }
  for (const [k, v] of Object.entries(extra)) {
    if (v !== undefined && v !== null) p.set(k, String(v));
  }
  return p;
}

function renderAzBar() {
  const bar = document.getElementById('azBar');
  const letters = [''].concat('ABCDEFGHIJKLMNOPQRSTUVWXYZ'.split(''));
  bar.innerHTML = '';
  letters.forEach(ch => {
    const btn = document.createElement('button');
    btn.className = 'az-btn' + (sylInitial === ch ? ' active' : '');
    btn.textContent = ch || '全部';
    btn.onclick = () => { sylInitial = ch; loadSyllableGroups(); };
    bar.appendChild(btn);
  });
}

function switchView(mode) {
  viewMode = mode;
  document.getElementById('tabList').classList.toggle('active', mode === 'list');
  document.getElementById('tabSyllable').classList.toggle('active', mode === 'syllable');
  document.getElementById('sylBar').classList.toggle('show', mode === 'syllable' && !activeSyllable);
  if (mode === 'list') {
    activeSyllable = '';
    document.getElementById('sylBackBar').style.display = 'none';
    document.getElementById('pagerBar').style.display = 'flex';
    page = 1;
    loadItems();
  } else {
    activeSyllable = '';
    document.getElementById('sylBackBar').style.display = 'none';
    loadSyllableGroups();
  }
}

function setSylMode(m) {
  sylMode = m;
  document.getElementById('btnSylBase').classList.toggle('active', m === 'base');
  document.getElementById('btnSylTone').classList.toggle('active', m === 'tone');
  loadSyllableGroups();
}

function onFilterChanged(resetSyllable) {
  page = 1;
  if (resetSyllable) activeSyllable = '';
  if (viewMode === 'syllable' && !activeSyllable) {
    loadSyllableGroups();
  } else {
    loadItems();
  }
}

async function loadSyllableGroups() {
  document.getElementById('sylBar').classList.add('show');
  document.getElementById('sylBackBar').style.display = 'none';
  document.getElementById('pagerBar').style.display = 'none';
  const p = buildFilterParams({
    mode: sylMode,
    initial: sylInitial,
    only_unseen: document.getElementById('chkOnlyUnseenSyl').checked ? '1' : '0',
  });
  const data = await (await fetch('/api/syllable_groups?' + p)).json();
  document.getElementById('btnSylBase').textContent = `无调音节${data.base_count !== undefined ? ' (' + data.base_count + '组)' : ''}`;
  document.getElementById('btnSylTone').textContent = `带调音节${data.tone_count !== undefined ? ' (' + data.tone_count + '组)' : ''}`;
  const list = document.getElementById('itemList');
  list.innerHTML = '';
  if (!data.groups.length) {
    list.innerHTML = '<div style="padding:16px;color:var(--muted);font-size:0.84rem;">无符合条件的音节分组</div>';
    return;
  }
  data.groups.forEach(g => {
    const div = document.createElement('div');
    div.className = 'syl-card';
    div.innerHTML = `
      <div>
        <span class="syl-name">${g.syllable}</span>
        <span style="font-size:0.78rem;color:var(--muted);margin-left:6px;">已看 ${g.reviewed}/${g.total}</span>
      </div>
      <div class="syl-counts">
        <span class="tag approved">通过 ${g.approved}</span>
        <span class="tag blacklisted">拉黑 ${g.blacklisted}</span>
      </div>`;
    div.onclick = () => openSyllable(g.syllable);
    list.appendChild(div);
  });
}

function openSyllable(syl) {
  activeSyllable = syl;
  page = 1;
  document.getElementById('sylBar').classList.remove('show');
  document.getElementById('sylBackBar').style.display = 'flex';
  document.getElementById('sylBackTitle').textContent = `当前音节: ${syl} (${sylMode === 'base' ? '无调' : '带调'})`;
  document.getElementById('pagerBar').style.display = 'flex';
  loadItems();
}

function backToSyllableDir() {
  activeSyllable = '';
  loadSyllableGroups();
}

async function loadStats() {
  const s = await (await fetch('/api/stats')).json();
  const totalAll = s.total_single + s.total_phrase;
  const revPct = totalAll > 0 ? ((s.reviewed_count / totalAll) * 100).toFixed(1) : '0.0';
  document.getElementById('statsBar').innerHTML =
    `已看进度: <b style="color:#38bdf8">${s.reviewed_count} / ${totalAll} (${revPct}%)</b> | 单字: <b>${s.total_single}</b> | 词组: <b>${s.total_phrase}</b> | 已通过: <b style="color:#22c55e">${s.approved_count}</b> | 已拉黑: <b style="color:#ef4444">${s.blacklisted_count}</b> | 已手修: <b style="color:#f59e0b">${s.custom_trimmed_count}</b>`;
}

async function loadItems() {
  const params = buildFilterParams({ page: String(page), page_size: '50' });
  const data = await (await fetch('/api/items?' + params)).json();
  items = data.items;
  totalPages = Math.max(1, Math.ceil(data.total / 50));
  document.getElementById('pageInfo').textContent = `${page} / ${totalPages} (${data.total}条)`;
  const list = document.getElementById('itemList');
  list.innerHTML = '';
  items.forEach((it, idx) => {
    const div = document.createElement('div');
    div.className = 'item' + (it.reviewed ? ' reviewed' : '') + (idx === curIdx ? ' active' : '');
    const stTag = it.status !== 'unreviewed' ? `<span class="tag ${it.status}">${it.status}</span>` : '';
    const revTag = it.reviewed ? `<span class="tag reviewed">已看</span>` : '';
    const srcTag = it.source_tag ? `<span class="tag src">${it.source_tag}</span>` : '';
    div.innerHTML = `<span><b>${it.label}</b> (${it.pinyin}) · ${it.duration_ms}ms · s=${it.score} · e=${it.expressiveness}</span><span>${srcTag}${revTag}${stTag}</span>`;
    div.onclick = () => selectItem(idx);
    list.appendChild(div);
  });
  if (items.length > 0 && (curIdx < 0 || curIdx >= items.length)) selectItem(0);
}

async function loadItemToEditor(it, idx = -1, badge = '') {
  curItem = it;
  curIdx = idx;
  Array.from(document.getElementById('itemList').children).forEach((el, i) => el.classList.toggle('active', i === idx));
  const bank = document.getElementById('fBank').value;
  curCtx = await (await fetch(`/api/context_audio?bank=${bank}&id=${encodeURIComponent(it.id)}`)).json();
  document.getElementById('itemMeta').innerHTML =
    `${badge}ID: <b>${it.id}</b> | 字/词: <b>${it.label}</b> | 拼音: <b>${it.pinyin}</b> | 来源: <b>${it.source_tag || '-'}</b> | 评分: <b>${it.score}</b> | 夸张度: <b>${it.expressiveness}</b> | 原句: <b>${it.context_zh || '-'}</b> | 状态: <b>${it.status}</b>`;
  drawWave();
}

async function selectItem(idx) {
  if (idx < 0 || idx >= items.length) return;
  showToast('');
  await loadItemToEditor(items[idx], idx, '');
}

async function randomUnseen() {
  const scope = document.getElementById('randScope').value;
  const autoRev = document.getElementById('chkAutoReview').checked ? '1' : '0';
  const params = buildFilterParams({ scope, auto_review: autoRev });
  const data = await (await fetch('/api/random_unseen?' + params)).json();
  if (!data.item) {
    document.getElementById('randPoolInfo').textContent = '剩余池: 0 条';
    showToast(data.message || '当前抽查池已全部抽完！', 'warn');
    return;
  }
  document.getElementById('randPoolInfo').textContent = `剩余池: ${data.pool_remaining} 条`;
  showToast('');
  const listIdx = items.findIndex(x => x.id === data.item.id);
  if (listIdx >= 0) items[listIdx].reviewed = data.item.reviewed;
  await loadItemToEditor(data.item, listIdx, `<span class="tag" style="background:#1d4ed8;color:#fff;">🎲 随机抽查</span> `);
  loadStats();
}

function drawWave() {
  if (!curCtx) return;
  const w = canvas.width, h = canvas.height;
  ctx2d.clearRect(0, 0, w, h);
  const peaks = curCtx.peaks;
  const span = curCtx.ctx_end_ms - curCtx.ctx_start_ms;
  const x1 = ((curCtx.slice_start_ms - curCtx.ctx_start_ms) / span) * w;
  const x2 = ((curCtx.slice_end_ms - curCtx.ctx_start_ms) / span) * w;

  ctx2d.fillStyle = 'rgba(34, 197, 94, 0.16)';
  ctx2d.fillRect(x1, 0, Math.max(2, x2 - x1), h);

  ctx2d.strokeStyle = '#38bdf8';
  ctx2d.lineWidth = 1.5;
  ctx2d.beginPath();
  for (let i = 0; i < peaks.length; i++) {
    const x = (i / Math.max(1, peaks.length - 1)) * w;
    const amp = peaks[i] * (h * 0.44);
    ctx2d.moveTo(x, h / 2 - amp);
    ctx2d.lineTo(x, h / 2 + amp);
  }
  ctx2d.stroke();

  ctx2d.strokeStyle = '#22c55e';
  ctx2d.lineWidth = 3;
  ctx2d.beginPath();
  ctx2d.moveTo(x1, 0); ctx2d.lineTo(x1, h);
  ctx2d.moveTo(x2, 0); ctx2d.lineTo(x2, h);
  ctx2d.stroke();

  const dur = (curCtx.slice_end_ms - curCtx.slice_start_ms).toFixed(2);
  document.getElementById('trimReadout').textContent =
    `选区：${curCtx.slice_start_ms.toFixed(2)}ms ~ ${curCtx.slice_end_ms.toFixed(2)}ms (时长 ${dur}ms) | 上下文：${curCtx.ctx_start_ms.toFixed(1)}ms ~ ${curCtx.ctx_end_ms.toFixed(1)}ms`;
}

canvas.addEventListener('mousedown', e => {
  if (!curCtx) return;
  const rect = canvas.getBoundingClientRect();
  const x = (e.clientX - rect.left) / rect.width;
  const span = curCtx.ctx_end_ms - curCtx.ctx_start_ms;
  const ms = curCtx.ctx_start_ms + x * span;
  dragHandle = Math.abs(ms - curCtx.slice_start_ms) < Math.abs(ms - curCtx.slice_end_ms) ? 'start' : 'end';
});
window.addEventListener('mousemove', e => {
  if (!dragHandle || !curCtx) return;
  const rect = canvas.getBoundingClientRect();
  const x = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
  const ms = curCtx.ctx_start_ms + x * (curCtx.ctx_end_ms - curCtx.ctx_start_ms);
  if (dragHandle === 'start') curCtx.slice_start_ms = Math.min(ms, curCtx.slice_end_ms - 20);
  else curCtx.slice_end_ms = Math.max(ms, curCtx.slice_start_ms + 20);
  drawWave();
});
window.addEventListener('mouseup', () => { dragHandle = null; });

function syncCurrentItemState(patch) {
  if (curItem) Object.assign(curItem, patch);
  if (curIdx >= 0 && items[curIdx] && curItem && items[curIdx].id === curItem.id) {
    Object.assign(items[curIdx], patch);
    const el = document.getElementById('itemList').children[curIdx];
    if (el && patch.reviewed !== undefined) el.classList.toggle('reviewed', patch.reviewed);
  }
}

async function setReviewed(val) {
  if (!curCtx) return;
  const bank = document.getElementById('fBank').value;
  await fetch('/api/review', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ id: curCtx.id, is_phrase: bank === 'phrase', reviewed: val })
  });
  syncCurrentItemState({ reviewed: val });
  loadStats();
}
async function playTrim() {
  if (!curCtx) return;
  const bank = document.getElementById('fBank').value;
  const url = `/api/preview_trim?bank=${bank}&id=${encodeURIComponent(curCtx.id)}&start_ms=${curCtx.slice_start_ms}&end_ms=${curCtx.slice_end_ms}&t=${Date.now()}`;
  const a = document.getElementById('audioCtx');
  a.src = url;
  a.play();
  setReviewed(true);
}
function playContext() {
  if (!curCtx) return;
  const a = document.getElementById('audioCtx');
  a.src = 'data:audio/wav;base64,' + curCtx.ctx_wav_b64;
  a.play();
  setReviewed(true);
}
async function saveTrim() {
  if (!curCtx) return;
  const bank = document.getElementById('fBank').value;
  await fetch('/api/save_trim', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ id: curCtx.id, is_phrase: bank === 'phrase', start_ms: curCtx.slice_start_ms, end_ms: curCtx.slice_end_ms })
  });
  syncCurrentItemState({
    status: 'custom_trimmed',
    reviewed: true,
    duration_ms: Number((curCtx.slice_end_ms - curCtx.slice_start_ms).toFixed(2)),
  });
  loadStats();
}
async function approveNext() {
  if (!curCtx) return;
  const bank = document.getElementById('fBank').value;
  await fetch('/api/approve', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ id: curCtx.id, is_phrase: bank === 'phrase' })
  });
  syncCurrentItemState({ status: 'approved', reviewed: true });
  loadStats();
  if (curIdx >= 0) stepItem(1); else randomUnseen();
}
async function blacklistNext() {
  if (!curCtx) return;
  const bank = document.getElementById('fBank').value;
  await fetch('/api/blacklist', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ id: curCtx.id, is_phrase: bank === 'phrase' })
  });
  syncCurrentItemState({ status: 'blacklisted', reviewed: true });
  loadStats();
  if (curIdx >= 0) stepItem(1); else randomUnseen();
}
async function markReviewedNext() {
  await setReviewed(true);
  if (curIdx >= 0) stepItem(1); else randomUnseen();
}
async function toggleUnreview() {
  await setReviewed(false);
}
function stepItem(delta) {
  const nxt = curIdx + delta;
  if (nxt >= 0 && nxt < items.length) selectItem(nxt);
}
window.addEventListener('keydown', e => {
  if (['INPUT', 'SELECT', 'TEXTAREA'].includes(document.activeElement.tagName)) return;
  if (e.code === 'Space') { e.preventDefault(); playTrim(); }
  else if (e.key === 'r' || e.key === 'R') { e.preventDefault(); randomUnseen(); }
  else if (e.key === 'c' || e.key === 'C') playContext();
  else if (e.key === 's' || e.key === 'S') saveTrim();
  else if (e.key === 'a' || e.key === 'A') approveNext();
  else if (e.key === 'd' || e.key === 'D') blacklistNext();
  else if (e.key === 'v' || e.key === 'V') markReviewedNext();
  else if (e.key === 'ArrowLeft') stepItem(-1);
  else if (e.key === 'ArrowRight') stepItem(1);
});
renderAzBar();
loadStats();
loadItems();
</script>
</body>
</html>
"""


class StudioStore:
    """In-memory index + persistent feedback store for Dev Studio."""

    def __init__(
        self,
        tonal_path: Path,
        phrase_path: Path,
        blacklist_path: Path,
        approved_path: Path,
        trims_path: Path,
        reviewed_path: Path = DEFAULT_REVIEWED_PATH,
    ) -> None:
        self.tonal_path = tonal_path
        self.phrase_path = phrase_path
        self.blacklist_path = blacklist_path
        self.approved_path = approved_path
        self.trims_path = trims_path
        self.reviewed_path = reviewed_path
        self._audio_cache: dict[str, tuple[np.ndarray, int]] = {}

        self.single_items: dict[str, dict[str, Any]] = {}
        self.phrase_items: dict[str, dict[str, Any]] = {}
        self._load_indices()

    def _load_indices(self) -> None:
        if self.tonal_path.exists():
            td = json.loads(self.tonal_path.read_text(encoding="utf-8"))
            for lst in td.get("by_pinyin_tone", {}).values():
                for c in lst:
                    cid = c["candidate_id"]
                    if cid not in self.single_items:
                        pt = c.get("pinyin_tone", "")
                        pb = c.get("pinyin_base") or re.sub(r"[1-5]", "", pt)
                        self.single_items[cid] = {
                            "id": cid,
                            "label": c.get("char", ""),
                            "pinyin": pt,
                            "pinyin_base": pb,
                            "score": round(float(c.get("score", 0.0)), 2),
                            "duration_ms": c.get("duration_ms", 0.0),
                            "expressiveness": c.get("expressiveness", 0.0),
                            "context_zh": c.get("context_zh", ""),
                            "source_tag": Path(c["wav_path"]).parent.name,
                            "wav_path": c["wav_path"],
                            "start_ms": c.get("start_ms", 0.0),
                            "end_ms": c.get("end_ms", c.get("duration_ms", 0.0)),
                        }
        if self.phrase_path.exists():
            pd = json.loads(self.phrase_path.read_text(encoding="utf-8"))
            for lst in pd.get("by_pinyin_tone", {}).values():
                for p in lst:
                    pid = p["phrase_id"]
                    if pid not in self.phrase_items:
                        pt = p.get("pinyin_tone", "")
                        pb = p.get("pinyin_base") or re.sub(r"[1-5]", "", pt)
                        self.phrase_items[pid] = {
                            "id": pid,
                            "label": p.get("source_zh", ""),
                            "pinyin": pt,
                            "pinyin_base": pb,
                            "score": round(float(p.get("score", 0.0)), 2),
                            "duration_ms": round(p.get("end_ms", 0.0) - p.get("start_ms", 0.0), 2),
                            "expressiveness": p.get("expressiveness", 0.0),
                            "context_zh": p.get("source_zh", ""),
                            "source_tag": Path(p["wav_path"]).parent.name,
                            "wav_path": p["wav_path"],
                            "start_ms": p.get("start_ms", 0.0),
                            "end_ms": p.get("end_ms", 0.0),
                        }

    def _read_feedback(self) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
        bl = json.loads(self.blacklist_path.read_text(encoding="utf-8")) if self.blacklist_path.exists() else {"candidate_ids": [], "phrase_ids": []}
        ap = json.loads(self.approved_path.read_text(encoding="utf-8")) if self.approved_path.exists() else {"candidate_ids": [], "phrase_ids": []}
        tr = json.loads(self.trims_path.read_text(encoding="utf-8")) if self.trims_path.exists() else {}
        rv = json.loads(self.reviewed_path.read_text(encoding="utf-8")) if self.reviewed_path.exists() else {"candidate_ids": [], "phrase_ids": []}
        return bl, ap, tr, rv

    def _item_status(self, item_id: str, is_phrase: bool, bl: dict[str, Any], ap: dict[str, Any], tr: dict[str, Any]) -> str:
        key = "phrase_ids" if is_phrase else "candidate_ids"
        if item_id in bl.get(key, []):
            return "blacklisted"
        if item_id in tr:
            return "custom_trimmed"
        if item_id in ap.get(key, []):
            return "approved"
        return "unreviewed"

    def stats(self) -> dict[str, Any]:
        bl, ap, tr, rv = self._read_feedback()
        return {
            "total_single": len(self.single_items),
            "total_phrase": len(self.phrase_items),
            "approved_count": len(ap.get("candidate_ids", [])) + len(ap.get("phrase_ids", [])),
            "blacklisted_count": len(bl.get("candidate_ids", [])) + len(bl.get("phrase_ids", [])),
            "custom_trimmed_count": len(tr),
            "reviewed_count": len(rv.get("candidate_ids", [])) + len(rv.get("phrase_ids", [])),
        }

    @staticmethod
    def _match_token(it: dict[str, Any], tok: str) -> bool:
        pt = it["pinyin"].lower()
        pb = it["pinyin_base"].lower()
        if pb == tok or pt.startswith(tok):
            return True
        if any(seg == tok or seg.startswith(tok) for seg in pt.split("_")):
            return True
        if any(seg == tok or seg.startswith(tok) for seg in pb.split("_")):
            return True
        if tok in it["label"].lower() or tok in it["context_zh"].lower():
            return True
        src = it.get("source_tag", "").lower()
        if src == tok or (tok and not tok[-1].isdigit() and src.startswith(tok)):
            return True
        return False

    def _filter_items(
        self,
        qs: dict[str, list[str]],
        ignore_status: bool = False,
        force_unseen: bool = False,
    ) -> tuple[list[dict[str, Any]], bool, dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
        bank = qs.get("bank", ["single"])[0]
        is_phrase = bank == "phrase"
        pool = self.phrase_items if is_phrase else self.single_items
        q = qs.get("q", [""])[0].strip().lower()
        tokens = [t for t in q.split() if t]
        tone = qs.get("tone", [""])[0].strip()
        status_f = qs.get("status", ["all"])[0]
        syllable = qs.get("syllable", [""])[0].strip().lower()
        syllable_mode = qs.get("syllable_mode", ["base"])[0]
        source_f = qs.get("source", [""])[0].strip().lower()
        min_dur = float(qs["min_dur"][0]) if qs.get("min_dur", [""])[0] else None
        max_dur = float(qs["max_dur"][0]) if qs.get("max_dur", [""])[0] else None
        min_expr = float(qs["min_expr"][0]) if qs.get("min_expr", [""])[0] else None

        bl, ap, tr, rv = self._read_feedback()
        rv_set = set(rv.get("phrase_ids" if is_phrase else "candidate_ids", []))
        filtered = []
        for it in pool.values():
            st = self._item_status(it["id"], is_phrase, bl, ap, tr)
            is_rev = it["id"] in rv_set
            if force_unseen and is_rev:
                continue
            if not ignore_status:
                if status_f == "unseen" and is_rev:
                    continue
                elif status_f == "reviewed" and not is_rev:
                    continue
                elif status_f not in ("all", "unseen", "reviewed") and st != status_f:
                    continue
            if syllable:
                target_syl = it["pinyin_base"].lower() if syllable_mode == "base" else it["pinyin"].lower()
                if target_syl != syllable:
                    continue
            if source_f and it.get("source_tag", "").lower() != source_f:
                continue
            if tokens and not all(self._match_token(it, t) for t in tokens):
                continue
            if tone and not any(seg.endswith(tone) for seg in it["pinyin"].split("_")):
                continue
            dur = it["duration_ms"]
            if it["id"] in tr:
                dur = round(float(tr[it["id"]]["end_ms"]) - float(tr[it["id"]]["start_ms"]), 2)
            if min_dur is not None and dur < min_dur:
                continue
            if max_dur is not None and dur > max_dur:
                continue
            if min_expr is not None and it["expressiveness"] < min_expr:
                continue
            filtered.append({**it, "duration_ms": dur, "status": st, "reviewed": is_rev})
        return filtered, is_phrase, bl, ap, tr, rv

    @staticmethod
    def _sort_items(items: list[dict[str, Any]], sort_by: str) -> None:
        if sort_by == "expressiveness":
            items.sort(key=lambda x: (x["expressiveness"], x["score"]), reverse=True)
        elif sort_by == "duration":
            items.sort(key=lambda x: x["duration_ms"], reverse=True)
        elif sort_by == "duration_asc":
            items.sort(key=lambda x: x["duration_ms"])
        else:  # "priority": synthesis priority (approved first, then score, then expressiveness)
            items.sort(key=lambda x: (1 if x["status"] == "approved" else 0, x["score"], x["expressiveness"]), reverse=True)

    def query_items(self, qs: dict[str, list[str]]) -> dict[str, Any]:
        page = max(1, int(qs.get("page", ["1"])[0]))
        page_size = max(1, min(200, int(qs.get("page_size", ["50"])[0])))
        sort_by = qs.get("sort", ["priority"])[0]
        filtered, _, _, _, _, _ = self._filter_items(qs)
        self._sort_items(filtered, sort_by)
        total = len(filtered)
        start = (page - 1) * page_size
        return {"total": total, "page": page, "items": filtered[start : start + page_size]}

    def syllable_groups(self, qs: dict[str, list[str]]) -> dict[str, Any]:
        bank = qs.get("bank", ["single"])[0]
        mode = qs.get("mode", ["base"])[0]
        initial = qs.get("initial", [""])[0].strip().upper()
        only_unseen = qs.get("only_unseen", ["0"])[0] in ("1", "true", "True")

        filtered, _, _, _, _, _ = self._filter_items(qs, ignore_status=True)
        base_keys: set[str] = set()
        tone_keys: set[str] = set()
        groups_map: dict[str, dict[str, Any]] = {}

        for it in filtered:
            base_keys.add(it["pinyin_base"])
            tone_keys.add(it["pinyin"])
            key = it["pinyin_base"] if mode == "base" else it["pinyin"]
            if not key:
                continue
            g = groups_map.get(key)
            if g is None:
                g = {
                    "syllable": key,
                    "initial": key[0].upper(),
                    "total": 0,
                    "reviewed": 0,
                    "unseen": 0,
                    "approved": 0,
                    "blacklisted": 0,
                    "custom_trimmed": 0,
                }
                groups_map[key] = g
            g["total"] += 1
            if it["reviewed"]:
                g["reviewed"] += 1
            else:
                g["unseen"] += 1
            if it["status"] == "approved":
                g["approved"] += 1
            elif it["status"] == "blacklisted":
                g["blacklisted"] += 1
            elif it["status"] == "custom_trimmed":
                g["custom_trimmed"] += 1

        groups = list(groups_map.values())
        if initial:
            groups = [g for g in groups if g["initial"] == initial]
        if only_unseen:
            groups = [g for g in groups if g["unseen"] > 0]
        groups.sort(key=lambda g: g["syllable"])
        return {
            "bank": bank,
            "mode": mode,
            "base_count": len(base_keys),
            "tone_count": len(tone_keys),
            "total_groups": len(groups),
            "groups": groups,
        }

    def random_unseen(self, qs: dict[str, list[str]]) -> dict[str, Any]:
        scope = qs.get("scope", ["top3"])[0]
        auto_review = qs.get("auto_review", ["1"])[0] in ("1", "true", "True")
        status_f = qs.get("status", ["all"])[0]
        filtered, is_phrase, bl, ap, tr, _ = self._filter_items(qs, force_unseen=True)

        if scope == "top3":
            pool_src = self.phrase_items if is_phrase else self.single_items
            by_syl: dict[str, list[tuple[tuple[int, float, float], str]]] = {}
            for it in pool_src.values():
                st = self._item_status(it["id"], is_phrase, bl, ap, tr)
                if st == "blacklisted" and status_f != "blacklisted":
                    continue
                prio = (1 if st == "approved" else 0, it["score"], it["expressiveness"])
                by_syl.setdefault(it["pinyin"], []).append((prio, it["id"]))
            top3_ids: set[str] = set()
            for lst in by_syl.values():
                lst.sort(key=lambda x: x[0], reverse=True)
                for _, item_id in lst[:3]:
                    top3_ids.add(item_id)
            filtered = [it for it in filtered if it["id"] in top3_ids]

        if not filtered:
            return {"item": None, "pool_remaining": 0, "message": "当前抽查池已全部抽完！"}

        chosen = dict(random.choice(filtered))
        if auto_review:
            self.mark_reviewed(chosen["id"], is_phrase, reviewed=True)
            chosen["reviewed"] = True
        return {
            "item": chosen,
            "pool_remaining": len(filtered) - (1 if auto_review else 0),
        }

    def _load_audio(self, path: str) -> tuple[np.ndarray, int]:
        if path not in self._audio_cache:
            a, sr = sf.read(path, dtype="float32", always_2d=True)
            self._audio_cache[path] = (a.mean(axis=1), sr)
        return self._audio_cache[path]

    def context_audio(self, bank: str, item_id: str) -> dict[str, Any]:
        pool = self.phrase_items if bank == "phrase" else self.single_items
        it = pool[item_id]
        _, _, tr, _ = self._read_feedback()
        s_ms = float(tr[item_id]["start_ms"]) if item_id in tr else float(it["start_ms"])
        e_ms = float(tr[item_id]["end_ms"]) if item_id in tr else float(it["end_ms"])

        mono, sr = self._load_audio(it["wav_path"])
        total_ms = len(mono) / sr * 1000.0
        ctx_s = max(0.0, s_ms - 150.0)
        ctx_e = min(total_ms, e_ms + 150.0)

        i0 = int(round(ctx_s / 1000.0 * sr))
        i1 = int(round(ctx_e / 1000.0 * sr))
        seg = mono[i0:i1]

        # Downsample to ~300 peaks for Canvas
        n_bins = min(300, max(20, len(seg)))
        chunks = np.array_split(np.abs(seg), n_bins)
        peaks = [round(float(np.max(c)) if len(c) else 0.0, 4) for c in chunks]
        max_p = max(peaks) or 1.0
        peaks = [round(p / max_p, 4) for p in peaks]

        buf = io.BytesIO()
        sf.write(buf, seg, sr, format="WAV", subtype="PCM_16")
        return {
            "id": item_id,
            "ctx_start_ms": round(ctx_s, 2),
            "ctx_end_ms": round(ctx_e, 2),
            "slice_start_ms": round(s_ms, 2),
            "slice_end_ms": round(e_ms, 2),
            "peaks": peaks,
            "ctx_wav_b64": base64.b64encode(buf.getvalue()).decode("ascii"),
        }

    def preview_trim(self, bank: str, item_id: str, start_ms: float, end_ms: float) -> bytes:
        pool = self.phrase_items if bank == "phrase" else self.single_items
        it = pool[item_id]
        mono, sr = self._load_audio(it["wav_path"])
        i0 = max(0, int(round(start_ms / 1000.0 * sr)))
        i1 = min(len(mono), int(round(end_ms / 1000.0 * sr)))
        norm_wav, _, _ = _normalize_slice(mono[i0:i1], sr, fade_in_ms=5.0, fade_out_ms=12.0)
        buf = io.BytesIO()
        sf.write(buf, norm_wav, sr, format="WAV", subtype="PCM_16")
        return buf.getvalue()

    def mark_reviewed(self, item_id: str, is_phrase: bool, reviewed: bool = True) -> None:
        _, _, _, rv = self._read_feedback()
        key = "phrase_ids" if is_phrase else "candidate_ids"
        rv_set = set(rv.get(key, []))
        if reviewed:
            rv_set.add(item_id)
        else:
            rv_set.discard(item_id)
        rv[key] = sorted(rv_set)
        self.reviewed_path.parent.mkdir(parents=True, exist_ok=True)
        self.reviewed_path.write_text(json.dumps(rv, ensure_ascii=False, indent=2), encoding="utf-8")

    def save_trim(self, item_id: str, start_ms: float, end_ms: float, is_phrase: bool = False) -> None:
        _, _, tr, _ = self._read_feedback()
        tr[item_id] = {"start_ms": round(start_ms, 2), "end_ms": round(end_ms, 2)}
        self.trims_path.parent.mkdir(parents=True, exist_ok=True)
        self.trims_path.write_text(json.dumps(tr, ensure_ascii=False, indent=2), encoding="utf-8")
        self.mark_reviewed(item_id, is_phrase, reviewed=True)

    def mark_status(self, item_id: str, is_phrase: bool, approve: bool) -> None:
        bl, ap, _, _ = self._read_feedback()
        key = "phrase_ids" if is_phrase else "candidate_ids"
        bl_set = set(bl.get(key, []))
        ap_set = set(ap.get(key, []))
        if approve:
            ap_set.add(item_id)
            bl_set.discard(item_id)
        else:
            bl_set.add(item_id)
            ap_set.discard(item_id)
        bl[key] = sorted(bl_set)
        ap[key] = sorted(ap_set)
        self.blacklist_path.write_text(json.dumps(bl, ensure_ascii=False, indent=2), encoding="utf-8")
        self.approved_path.write_text(json.dumps(ap, ensure_ascii=False, indent=2), encoding="utf-8")
        self.mark_reviewed(item_id, is_phrase, reviewed=True)


def make_studio_handler(store: StudioStore) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, obj: Any) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/":
                raw = HTML_STUDIO.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            elif parsed.path == "/api/stats":
                self._send_json(200, store.stats())
            elif parsed.path == "/api/items":
                self._send_json(200, store.query_items(parse_qs(parsed.query)))
            elif parsed.path == "/api/syllable_groups":
                self._send_json(200, store.syllable_groups(parse_qs(parsed.query)))
            elif parsed.path == "/api/random_unseen":
                self._send_json(200, store.random_unseen(parse_qs(parsed.query)))
            elif parsed.path == "/api/context_audio":
                qs = parse_qs(parsed.query)
                self._send_json(200, store.context_audio(qs["bank"][0], qs["id"][0]))
            elif parsed.path == "/api/preview_trim":
                qs = parse_qs(parsed.query)
                wav_bytes = store.preview_trim(
                    qs["bank"][0], qs["id"][0], float(qs["start_ms"][0]), float(qs["end_ms"][0])
                )
                self.send_response(200)
                self.send_header("Content-Type", "audio/wav")
                self.send_header("Content-Length", str(len(wav_bytes)))
                self.end_headers()
                self.wfile.write(wav_bytes)
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            if self.path == "/api/save_trim":
                store.save_trim(req["id"], float(req["start_ms"]), float(req["end_ms"]), bool(req.get("is_phrase", False)))
                self._send_json(200, {"status": "ok"})
            elif self.path == "/api/approve":
                store.mark_status(req["id"], bool(req.get("is_phrase", False)), approve=True)
                self._send_json(200, {"status": "ok"})
            elif self.path == "/api/blacklist":
                store.mark_status(req["id"], bool(req.get("is_phrase", False)), approve=False)
                self._send_json(200, {"status": "ok"})
            elif self.path == "/api/review":
                store.mark_reviewed(req["id"], bool(req.get("is_phrase", False)), bool(req.get("reviewed", True)))
                self._send_json(200, {"status": "ok"})
            else:
                self._send_json(404, {"error": "not found"})

        def log_message(self, format: str, *args: Any) -> None:
            pass

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="Start Huozi Developer QA Studio (port 8766).")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--tonal-index", type=Path, default=DEFAULT_INDEX_PATH)
    parser.add_argument("--phrase-index", type=Path, default=DEFAULT_PHRASE_INDEX_PATH)
    parser.add_argument("--blacklist", type=Path, default=DEFAULT_BLACKLIST_PATH)
    parser.add_argument("--approved", type=Path, default=DEFAULT_APPROVED_PATH)
    parser.add_argument("--trims", type=Path, default=DEFAULT_CUSTOM_TRIMS_PATH)
    parser.add_argument("--reviewed", type=Path, default=DEFAULT_REVIEWED_PATH)
    args = parser.parse_args()

    store = StudioStore(args.tonal_index, args.phrase_index, args.blacklist, args.approved, args.trims, args.reviewed)
    server = ThreadingHTTPServer((args.host, args.port), make_studio_handler(store))
    print(f"Huozi Dev Studio running at http://{args.host}:{args.port} (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
