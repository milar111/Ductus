// webui.h -- the single-page control UI, served from flash.
//
// No frameworks, no CDN: the plotter is often its own WiFi access point with
// no internet, so everything is inline. SVG files and freehand drawings are
// converted to "x,y,pen" lines HERE, in the browser. Handwriting cannot be
// generated here (the model needs PyTorch on a computer): the Write tab hands
// the text to the writing engine (tools/plot_station.py), which announces its
// address to the plotter every few seconds.
#pragma once
#include <pgmspace.h>

static const char INDEX_HTML[] PROGMEM = R"HTML(<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Ductus Plotter</title><style>
:root{--bg:#11141a;--fg:#e8edf5;--dim:#8b95a7;--ln:#2a3140;--ac:#4da3ff;--ok:#3ecf8e;--wr:#ffb020;--er:#ff5c5c;--cd:#161a22}
*{box-sizing:border-box}body{margin:0;font:14px/1.45 system-ui,-apple-system,Segoe UI,sans-serif;background:var(--bg);color:var(--fg)}
header{padding:10px 16px;border-bottom:1px solid var(--ln);display:flex;align-items:center;gap:10px;flex-wrap:wrap}
h1{font-size:15px;margin:0;font-weight:600}
.pill{font-size:12px;padding:2px 9px;border-radius:99px;border:1px solid var(--ln);color:var(--dim);white-space:nowrap}
.g{color:var(--ok);border-color:var(--ok)}.b{color:var(--ac);border-color:var(--ac)}.y{color:var(--wr);border-color:var(--wr)}.r{color:var(--er);border-color:var(--er)}
main{display:grid;grid-template-columns:1fr 350px;gap:14px;padding:14px;max-width:1260px;margin:0 auto}
@media(max-width:880px){main{grid-template-columns:1fr}}
.card{border:1px solid var(--ln);border-radius:10px;padding:12px;background:var(--cd);margin-bottom:14px}
.card h2{font-size:11px;text-transform:uppercase;letter-spacing:.08em;color:var(--dim);margin:0 0 9px}
canvas{width:100%;background:#0c0e13;border-radius:6px;display:block;border:1px solid var(--ln);touch-action:none}
button{font:inherit;padding:6px 11px;border-radius:7px;border:1px solid var(--ln);background:#1e242e;color:var(--fg);cursor:pointer}
button:hover{border-color:var(--ac)}button:disabled{opacity:.4;cursor:default}
.p{background:var(--ac);border-color:var(--ac);color:#07101d;font-weight:600}.d{background:#3a1717;border-color:#6b2a2a}
.on{border-color:var(--ac);color:var(--ac)}
.row{display:flex;gap:7px;flex-wrap:wrap;align-items:center}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:7px}
label{font-size:12px;color:var(--dim);display:block}
input,select,textarea{width:100%;font:inherit;padding:5px 7px;border-radius:6px;border:1px solid var(--ln);background:#0f131a;color:var(--fg)}
input[type=checkbox]{width:auto}textarea{height:130px;resize:vertical}
.jog{display:grid;grid-template-columns:repeat(3,50px);gap:5px}.jog button{padding:8px 0}
.mono{font-family:ui-monospace,Menlo,monospace;font-size:12px;color:var(--dim)}
.bar{height:5px;background:#0c0e13;border-radius:99px;overflow:hidden;margin-top:7px}.bar>div{height:100%;background:var(--ac);width:0}
#msg{font-size:12px;margin-top:7px;min-height:16px}
.tabs button{border-radius:7px 7px 0 0}
.sec{font-size:11px;color:var(--ac);margin:10px 0 4px;text-transform:uppercase;letter-spacing:.06em}
.hint{font-size:12px;color:var(--dim);margin:6px 0 0}
.corners{display:grid;grid-template-columns:1fr 1fr;gap:6px}.corner{border:1px solid var(--ln);border-radius:7px;padding:6px}
.corner.set{border-color:var(--ok)}.corner b{font-size:12px}
.pages img{width:100%;background:#fff;border-radius:6px;margin-top:6px}
</style></head><body>
<header><h1>Ductus Plotter</h1><span id="st" class="pill">connecting</span><span id="hm" class="pill"></span>
<span class="mono" id="pos"></span><span id="drv" class="row"></span><span id="sw" class="row"></span></header>
<main><div>
<div class="card"><h2>Preview <span class="mono" id="jobi"></span></h2><canvas id="cv" height="440"></canvas>
<div class="mono" id="jinfo" style="margin-top:6px"></div><div class="bar"><div id="pb"></div></div>
<div class="row" style="margin-top:10px">
<button class="p" id="bStart">Start</button><button id="bPause">Pause</button><button id="bStop">Stop</button>
<button class="d" id="bE">E-STOP</button><button id="bFrame" title="pen up around where the job will be drawn">Frame</button>
<label style="margin:0;display:flex;gap:4px;align-items:center">from point<input id="from" type="number" value="0" min="0" style="width:80px"></label><span style="flex:1"></span>
<button id="bHome">Home</button><button id="bOrg">Set origin</button><button id="bOff">Motors off</button></div>
<div id="msg"></div></div>

<div class="card"><h2>Job</h2>
<div class="row tabs"><button data-t="write" class="on">Write</button><button data-t="file">File / SVG</button><button data-t="draw">Draw</button></div>
<div id="t_write" style="margin-top:9px">
<div class="mono" id="eng">writing engine: looking...</div>
<textarea id="wt" style="margin-top:7px" placeholder="Type the whole text. Lines wrap by themselves; press Enter only for a new paragraph."></textarea>
<div class="grid" style="margin-top:7px">
<div><label>Paper</label><select id="wp"><option value="marked">the marked paper</option><option>A6</option><option selected>A5</option><option>A4</option><option>letter</option></select></div>
<div><label>Margin mm</label><input id="wm" type="number" value="15"></div>
<div><label>Letter size (line height) mm</label><input id="wh" type="number" value="12"></div>
<div><label>Line spacing (x size)</label><input id="ws2" type="number" value="1.4" step="0.1"></div>
<div><label>Seed (new drawing: +32)</label><input id="wsd" type="number" value="0" step="32"></div></div>
<div class="row" style="margin-top:8px"><button class="p" id="bWrite">Write in my hand</button><span class="mono" id="wst"></span></div>
<pre class="mono" id="wlog" style="white-space:pre-wrap;max-height:80px;overflow:auto;margin:6px 0 0"></pre>
<div id="wpages" class="pages"></div></div>
<div id="t_file" style="display:none;margin-top:9px">
<input type="file" id="f" accept=".txt,.svg">
<div class="grid" style="margin-top:7px"><div><label>SVG: width on paper (mm)</label><input id="svgW" type="number" value="120"></div>
<div><label>SVG: curve step (mm)</label><input id="svgS" type="number" value="0.4" step="0.1"></div></div>
<div class="row" style="margin-top:8px"><button class="p" id="bUp">Upload</button><button id="bTest">Test pattern</button><span class="mono" id="fi"></span></div>
<p class="hint">Test pattern: a 100 mm square with 1 mm ticks (measure it to calibrate distance), circles (roundness = both axes equal) and a comb drawn in both directions (doubled lines = backlash / loose belt).<br>.txt = handwriting from tools/write.py. .svg = any drawing (Inkscape, Illustrator, online generators); converted here into pen moves, outlines only.</p></div>
<div id="t_draw" style="display:none;margin-top:9px">
<p class="hint" style="margin-top:0">Draw in the preview above with mouse or finger: it is the work area, to scale.</p>
<div class="row" style="margin-top:7px"><button id="dClr">Clear</button><button id="dUndo">Undo</button><button class="p" id="dUp">Upload drawing</button></div></div>
</div></div>

<div>
<div class="card"><h2>Control</h2><div class="row" style="align-items:flex-start;gap:12px">
<div class="jog"><span></span><button data-j="0,1">Y+</button><span></span><button data-j="-1,0">X-</button>
<button id="bGo0" title="go to origin">0,0</button><button data-j="1,0">X+</button><span></span><button data-j="0,-1">Y-</button><span></span></div>
<div><label>step mm</label><div class="row" id="steps">
<button data-s="0.1">0.1</button><button data-s="1">1</button><button data-s="10" class="on">10</button><button data-s="50">50</button></div>
<p class="hint">Arrow keys jog (Shift = x5). PageDown / PageUp = pen down / up.</p></div></div>
<div class="sec">Z (pen)</div>
<div class="row"><button id="zD">Pen DOWN</button><button id="zU">Pen UP</button><span class="mono" id="zv"></span></div>
<div class="row" style="margin-top:7px"><label style="margin:0"><input type="checkbox" id="aLift"> lift the pen before every move</label>
<label style="margin:0"><input type="checkbox" id="aRel"> and put it back down after</label></div>
<div class="sec">Calibrate Z</div>
<div class="row"><button data-z="-50">-50</button><button data-z="-10">-10</button><button data-z="10">+10</button><button data-z="50">+50</button><span class="mono">us</span></div>
<div class="row" style="margin-top:6px"><button id="zSetD">Set DOWN here</button><button id="zSetU">Set UP here</button><button id="zLock">Lock range</button></div>
<div class="mono" id="zr" style="margin-top:5px"></div>
<p class="hint">1. Paper under the pen. 2. Nudge until the tip just touches the paper, press Set DOWN. 3. Nudge until it is 2-3 mm clear, press Set UP. 4. Lock range: the servo can then never move outside those two positions (Unlock to redo it).</p></div>

<div class="card"><h2>Usable area</h2>
<div class="row"><button id="aBL">Mark bottom-left (origin)</button><button id="aTR">Mark top-right (size)</button></div>
<div class="mono" id="ainfo" style="margin-top:6px"></div>
<p class="hint">Jog to the lowest-left point the pen can reach on the bed (Pen DOWN shows exactly where it touches), Mark; then to the highest-right, Mark. That sets the origin and the work size; nothing will be drawn outside it. With switch or StallGuard homing it is remembered relative to home.</p></div>

<div class="card"><h2>Paper</h2>
<div class="corners">
<div class="corner" id="k3"><b>top-left</b><div class="mono" id="kv3">-</div><div class="row"><button data-m="3">Mark</button><button data-g="3">Go</button></div></div>
<div class="corner" id="k2"><b>top-right</b><div class="mono" id="kv2">-</div><div class="row"><button data-m="2">Mark</button><button data-g="2">Go</button></div></div>
<div class="corner" id="k0"><b>bottom-left</b><div class="mono" id="kv0">-</div><div class="row"><button data-m="0">Mark</button><button data-g="0">Go</button></div></div>
<div class="corner" id="k1"><b>bottom-right</b><div class="mono" id="kv1">-</div><div class="row"><button data-m="1">Mark</button><button data-g="1">Go</button></div></div></div>
<div class="mono" id="pinfo" style="margin-top:7px"></div>
<div class="row" style="margin-top:7px"><label style="margin:0"><input type="checkbox" id="pUse"> place jobs on this paper</label></div>
<div class="row" style="margin-top:7px"><button id="pTrace">Trace outline</button><button id="pClr">Clear marks</button></div>
<p class="hint">Jog the pen tip onto each corner (pen down helps to see it), press Mark. A tilted sheet is fine: everything is rotated with it. Marks are kept after power-off when homing uses switches or StallGuard.</p></div>

<div class="card"><h2>Settings</h2><div id="cfg"></div>
<div class="row" style="margin-top:10px"><button class="p" id="bCfg">Save</button><button id="bSG">StallGuard test</button><span class="mono" id="cm"></span></div>
<p class="hint">StallGuard test: put the head in the middle first. It moves each axis 30 mm back and forth and reports the load reading; set the threshold to about the suggested value.</p></div>

<div class="card"><h2>Diagnostics</h2>
<div class="mono" id="dinfo"></div>
<pre class="mono" id="dlog" style="white-space:pre-wrap;max-height:220px;overflow:auto;margin:8px 0 0;background:#0c0e13;padding:6px;border-radius:6px"></pre>
<div class="row" style="margin-top:8px"><button id="dRep">Download report</button><button id="dBak">Backup settings</button>
<label class="mono" style="margin:0"><input type="file" id="dRes" accept=".json" style="display:none"><span style="cursor:pointer;text-decoration:underline">Restore settings</span></label>
<button class="d" id="dFac">Factory reset</button></div>
<div class="sec">Update firmware</div>
<div class="row"><input type="file" id="dBin" accept=".bin" style="flex:1"><button id="dUpd">Update</button></div>
<div class="bar"><div id="dpb"></div></div>
<p class="hint">Report = status, settings and this log in one file: attach it when asking for help. The .bin comes from: arduino-cli compile --fqbn esp32:esp32:esp32 --output-dir build firmware/vbsm_plotter (vbsm_plotter.ino.bin). USB recovery: serial monitor at 115200, type help.</p></div>

<div class="card"><h2>WiFi</h2><div class="grid"><div><label>network</label><input id="wss"></div><div><label>password</label><input id="wpw" type="password"></div></div>
<div class="row" style="margin-top:8px"><button id="bW">Save &amp; reboot</button></div>
<p class="hint">Empty network = its own access point "vbsm-plotter" (password plotter123). On your network it is http://vbsm.local</p></div>
</div></main>
<script>
const $=i=>document.getElementById(i);
let pts=[],cfg={},S={},drawing=[],tab='write',cur=null,mnx=0,mny=0,fpaper=null,step=10,eng='',wpShown='';
const F=[['Machine'],['maxX','Work width','mm'],['maxY','Work height','mm'],['mmPerRevX','X travel per motor turn','mm'],['mmPerRevY','Y travel per motor turn','mm'],
['microsteps','Microsteps','',[1,2,4,8,16,32,64,128,256]],['motorSteps','Motor full steps/turn',''],['coreXY','CoreXY','b'],['motor3','Motor 3','',{0:'unused',1:'second Y motor'}],
['invX','Invert X','b'],['invY','Invert Y','b'],['inv3','Invert motor 3','b'],
['Motion'],['drawSpeed','Draw speed','mm/s'],['travelSpeed','Travel speed','mm/s'],['accel','Acceleration','mm/s2'],['junctionDev','Corner deviation','mm'],
['Job'],['keepCoords','Use file coordinates','b'],['autoFit','Shrink jobs that do not fit','b'],['offX','Offset X','mm'],['offY','Offset Y','mm'],
['Pen'],['park','After a job','',{0:'stay where it ends',1:'go to the origin',2:'go to the far corner'}],['penUpUs','Pen up','us'],['penDownUs','Pen down','us'],['penSettleMs','Pen settle','ms'],
['Drivers'],['runCurrent','Run current','A rms'],['holdFrac','Hold current','x run'],['idleOffS','Motors off when idle','s (0=never)'],
['Homing'],['homeMode','Homing','',{0:'manual (Set origin)',1:'endstop switches',2:'StallGuard (sensorless)'}],['homeSpeed','Homing speed','mm/s'],
['homeBackoff','Back-off','mm'],['switchNC','Switches normally-closed','b'],['homeCurrent','Homing current (StallGuard)','A rms'],['sgThreshold','StallGuard threshold','0-510']];
function say(m,c){$('msg').textContent=m||'';$('msg').style.color=c||'var(--dim)'}
async function j(u,o){const r=await fetch(u,o);const t=await r.text();if(!r.ok)throw new Error(t);try{return JSON.parse(t)}catch(e){return t}}
const post=u=>j(u,{method:'POST'}).then(r=>r&&r.msg&&say(r.msg)).catch(e=>say(e.message==='busy'?'busy -- wait until it stops':e.message,'var(--er)'));
const P=()=>S.paper||{};const pOn=()=>P().ok&&P().use;
function toM(x,y){const p=P();return pOn()?[p.tx+p.c*x-p.s*y,p.ty+p.s*x+p.c*y]:[x,y]}
// ---- preview
function geom(){const c=$('cv'),mx=cfg.maxX||200,my=cfg.maxY||200,s=Math.min(c.width/mx,c.height/my)*.94;
  return{c,mx,my,s,ox:(c.width-mx*s)/2,oy:(c.height-my*s)/2}}
function T(g,x,y){return[g.ox+x*g.s,g.c.height-g.oy-y*g.s]}
function poly(x,g,q,close){x.beginPath();q.forEach((p,i)=>{const[a,b]=T(g,p[0],p[1]);i?x.lineTo(a,b):x.moveTo(a,b)});if(close)x.closePath();x.stroke()}
function strokes(x,list,g,col){x.strokeStyle=col;x.beginPath();let dn=false;
  for(const p of list){const[a,b]=T(g,p[0],p[1]);if(p[2]===1&&dn)x.lineTo(a,b);else x.moveTo(a,b);dn=true}x.stroke()}
function draw(){const g=geom(),x=g.c.getContext('2d'),d=devicePixelRatio;x.clearRect(0,0,g.c.width,g.c.height);
  x.strokeStyle='#2a3140';x.lineWidth=1;x.strokeRect(...T(g,0,g.my),g.mx*g.s,g.my*g.s);
  const p=P();
  if(p.ok){x.strokeStyle=p.use?'#e8edf5':'#59606e';x.lineWidth=1.2*d;
    poly(x,g,[[0,0],[p.W,0],[p.W,p.H],[0,p.H]].map(q=>[p.tx+p.c*q[0]-p.s*q[1],p.ty+p.s*q[0]+p.c*q[1]]),true)}
  else if(p.corners)p.corners.forEach((q,i)=>{if(p.mask>>i&1){const[a,b]=T(g,q[0],q[1]);x.fillStyle='#3ecf8e';x.fillRect(a-3*d,b-3*d,6*d,6*d)}});
  x.lineWidth=Math.max(1,1.4*d);x.lineJoin=x.lineCap='round';
  if(tab==='draw'){for(const s of drawing)strokes(x,s.map((q,i)=>[q[0],q[1],i?1:0]),g,'#e8edf5')}
  else if(pts.length){const sc=S.scale||1,kx=cfg.keepCoords?0:mnx,ky=cfg.keepCoords?0:mny,ox=+cfg.offX||0,oy=+cfg.offY||0;
    if(fpaper&&!pOn()){x.setLineDash([4*d,4*d]);x.strokeStyle='#8b95a7';x.lineWidth=1;
      x.strokeRect(...T(g,ox,oy+fpaper[1]*sc),fpaper[0]*sc*g.s,fpaper[1]*sc*g.s);x.setLineDash([]);x.lineWidth=Math.max(1,1.4*d)}
    const m=pts.map(q=>[...toM((q[0]-kx)*sc+ox,(q[1]-ky)*sc+oy),q[2]]);
    strokes(x,m,g,'#4da3ff');const k=S.done||0;if(k>1)strokes(x,m.slice(0,k),g,'#3ecf8e')}
  if(S.x!==undefined){const[a,b]=T(g,S.x,S.y);x.fillStyle=S.pen?'#ff5c5c':'#ffb020';x.beginPath();x.arc(a,b,4*d,0,7);x.fill()}}
function fit(){const c=$('cv');c.width=c.getBoundingClientRect().width*devicePixelRatio;c.height=440*devicePixelRatio;draw()}
function parse(t){const o=[];for(const L of t.split('\n')){const l=L.trim();if(!l||l[0]==='#')continue;const a=l.split(',');if(a.length>=3)o.push([+a[0],+a[1],+a[2]|0])}return o}
async function loadJob(){let t='';try{t=await j('/job');pts=parse(t)}catch(e){pts=[]}
  const pm=/# paper: ([\d.]+)x([\d.]+)/.exec(t);fpaper=pm?pm.slice(1).map(Number):null;
  mnx=pts.reduce((m,q)=>Math.min(m,q[0]),1e9);mny=pts.reduce((m,q)=>Math.min(m,q[1]),1e9);draw()}
// ---- status
async function poll(){try{S=await j('/status');const st=S.state,p=$('st');p.textContent=st;
  p.className='pill '+({idle:'g',done:'g',running:'b',moving:'b',homing:'b',paused:'y',pausing:'y',stopping:'y',error:'r'}[st]||'');
  $('hm').textContent=S.homed?'origin set':'origin NOT set';$('hm').className='pill '+(S.homed?'g':'y');
  $('pos').textContent=`X ${S.x.toFixed(1)}  Y ${S.y.toFixed(1)}  pen ${S.pen?'DOWN':'up'}  motors ${S.motors?'on':'off'}`;
  $('drv').innerHTML=['X','Y','3'].map((n,i)=>{const d=S.drv[i];if(d==='unused')return'';const c=d.startsWith('ok')?'g':(d==='?'?'':'r');return`<span class="pill ${c}">drv ${n}: ${d}</span>`}).join('');
  $('sw').innerHTML=['X','Y','spare'].map((n,i)=>`<span class="pill ${S.sw[i]?'y':''}">sw ${n} ${S.sw[i]?'PRESSED':'open'}</span>`).join('');
  $('pb').style.width=(S.total?100*S.done/S.total:0)+'%';
  const mm=s=>s>=60?`${Math.floor(s/60)} min ${Math.round(s%60)} s`:`${Math.round(s)} s`;
  if(S.total){const run=['running','pausing','paused','stopping'].includes(st),f=S.total?(S.done-S.from)/Math.max(1,S.total-S.from):0;
    $('jinfo').innerHTML=`${S.drawMm} mm of ink, ${S.lifts} strokes, about ${mm(S.est)}`+(run?` &middot; ${mm(S.elapsed)} elapsed, ~${mm(Math.max(0,S.est*(1-S.done/S.total)))} left`:'')+
      (S.outside?` &middot; <span style="color:var(--er)">${S.outside} points OUTSIDE the work area</span>`:'')+(S.scale<.999?` &middot; scaled to ${Math.round(S.scale*100)}%`:'')}
  else $('jinfo').textContent='';$('jobi').textContent=S.total?`${S.done}/${S.total} points`:'';
  $('zD').className=S.pen?'p':'';$('zU').className=S.pen?'':'p';$('bPause').textContent=st==='paused'?'Resume':'Pause';
  $('bStart').disabled=!['idle','done','error'].includes(st);
  const pa=P();for(let i=0;i<4;i++){const set=pa.mask>>i&1;$('k'+i).className='corner'+(set?' set':'');
    $('kv'+i).textContent=set?pa.corners[i].map(v=>v.toFixed(1)).join(', '):'-'}
  $('pinfo').textContent=pa.ok?`${pa.W} x ${pa.H} mm, tilted ${pa.deg} deg, marks within ${pa.rms} mm of a rectangle`+(pa.rms>1.5?' -- re-mark a corner':''):`${[0,1,2,3].filter(i=>pa.mask>>i&1).length}/4 corners marked`;
  $('pUse').checked=!!pa.use;
  $('zv').textContent=`servo ${S.servo} us`;const dn=+cfg.penDownUs,up=+cfg.penUpUs,dir=Math.sign(dn-up);
  document.querySelectorAll('[data-z]').forEach(b=>{const v=+b.dataset.z;b.textContent=dir?(Math.sign(v)===dir?'lower ':'raise ')+Math.abs(v):(v>0?'+':'')+v});
  $('zr').textContent=`down ${dn} us, up ${up} us`+(cfg.zLock?`, LOCKED to ${cfg.zMin}..${cfg.zMax}`:', not locked');
  $('zLock').textContent=cfg.zLock?'Unlock':'Lock range';$('aLift').checked=!!cfg.autoLift;$('aRel').checked=!!cfg.relower;
  $('ainfo').textContent=`work area ${(+cfg.maxX).toFixed(1)} x ${(+cfg.maxY).toFixed(1)} mm`;
  if(S.station!==eng){eng=S.station;$('eng').textContent=eng?`writing engine: ${eng} (online)`:'writing engine: OFFLINE -- on the Mac, double-click tools/VBSM Writing Station.command once (it then starts by itself at login)';$('eng').style.color=eng?'var(--ok)':'var(--wr)'}
  say(S.msg,st==='error'?'var(--er)':null);draw()}
catch(e){$('st').textContent='offline';$('st').className='pill r'}}
// ---- settings
function buildCfg(){let h='',open=false;for(const f of F){if(f.length===1){h+=(open?'</div>':'')+`<div class="sec">${f[0]}</div><div class="grid">`;open=true;continue}
  const[k,l,u,opt]=f,v=cfg[k];let inp;
  if(u==='b')inp=`<label><input type="checkbox" id="c_${k}" ${v?'checked':''}> ${l}</label>`;
  else if(opt){const o=Array.isArray(opt)?opt.map(x=>[x,x]):Object.entries(opt);inp=`<label>${l}</label><select id="c_${k}">${o.map(([a,b])=>`<option value="${a}" ${a==v?'selected':''}>${b}</option>`).join('')}</select>`}
  else inp=`<label>${l} <span class="mono">${u}</span></label><input id="c_${k}" type="number" step="any" value="${v}">`;
  h+=`<div>${inp}</div>`}$('cfg').innerHTML=h+'</div>'+`<p class="hint">steps/mm now: X ${(+cfg.stepsPerMmX).toFixed(2)}, Y ${(+cfg.stepsPerMmY).toFixed(2)}. Calibrate: jog 100 mm, measure, new travel-per-turn = old x measured / 100.</p>`}
async function loadCfg(){cfg=await j('/config');buildCfg();draw()}
async function saveCfg(b){await j('/config',{method:'POST',body:JSON.stringify(b)});await loadCfg()}
$('bCfg').onclick=async()=>{const b={};for(const f of F){if(f.length===1)continue;const e=$('c_'+f[0]);b[f[0]]=f[2]==='b'?e.checked:+e.value}
  try{await saveCfg(b);$('cm').textContent='saved';setTimeout(()=>$('cm').textContent='',1500)}catch(e){$('cm').textContent=e.message}};
// ---- upload
async function upload(text,name){const d=new FormData();d.append('f',new Blob([text],{type:'text/plain'}),name);
  say('uploading '+name+'...');try{const r=await j('/upload',{method:'POST',body:d});say(r.msg,'var(--ok)');await loadJob()}catch(e){say('upload failed: '+e.message,'var(--er)')}}
function svgToPoints(src,widthMm,stepMm){const box=document.createElement('div');box.style.cssText='position:absolute;left:-9999px;top:0';
  box.innerHTML=src;document.body.appendChild(box);const svg=box.querySelector('svg');if(!svg){box.remove();throw new Error('no <svg> in file')}
  const els=[...svg.querySelectorAll('path,line,polyline,polygon,rect,circle,ellipse')];const raw=[];
  const root=svg.getScreenCTM().inverse();
  for(const e of els){if(e.closest('defs,clipPath,mask,symbol'))continue;let L;try{L=e.getTotalLength()}catch(x){continue}if(!(L>0))continue;
    const m=root.multiply(e.getScreenCTM());const pt=p=>{const q=new DOMPoint(p.x,p.y).matrixTransform(m);return[q.x,q.y]};
    const n=Math.max(2,Math.ceil(L/Math.max(.05,stepMm*.5)));let prev=null,s=[];
    for(let i=0;i<=n;i++){const q=pt(e.getPointAtLength(L*i/n));
      if(prev&&Math.hypot(q[0]-prev[0],q[1]-prev[1])>4*L/n+1e-6){if(s.length>1)raw.push(s);s=[]}s.push(q);prev=q}
    if(['polygon','rect','circle','ellipse'].includes(e.tagName)&&s.length)s.push(s[0]);if(s.length>1)raw.push(s)}
  box.remove();if(!raw.length)throw new Error('no drawable shapes found');
  let a=1e9,b=1e9,c=-1e9,d=-1e9;for(const s of raw)for(const[x,y]of s){a=Math.min(a,x);b=Math.min(b,y);c=Math.max(c,x);d=Math.max(d,y)}
  const k=widthMm/Math.max(c-a,1e-9),out=[];
  for(const s of raw){let last=null;s.forEach((q,i)=>{const p=[(q[0]-a)*k,(d-q[1])*k];
    if(i&&last&&Math.hypot(p[0]-last[0],p[1]-last[1])<stepMm&&i<s.length-1)return;out.push([p[0],p[1],i?1:0]);last=p})}
  return out}
const toTxt=(p,title)=>`# ${title}\n# format: x,y,pen\n`+p.map(q=>`${q[0].toFixed(2)},${q[1].toFixed(2)},${q[2]}`).join('\n')+'\n';
$('bUp').onclick=async()=>{const f=$('f').files[0];if(!f)return say('pick a file first','var(--wr)');const t=await f.text();
  if(/\.svg$/i.test(f.name)||t.trimStart().startsWith('<')){try{const p=svgToPoints(t,+$('svgW').value||100,+$('svgS').value||.4);
    $('fi').textContent=p.length+' points from SVG';await upload(toTxt(p,'svg '+f.name),f.name.replace(/\.svg$/i,'')+'.txt')}catch(e){say('SVG: '+e.message,'var(--er)')}}
  else{$('fi').textContent=(f.size/1024).toFixed(1)+' kB';await upload(t,f.name)}};
// ---- write in my hand (the engine on the computer does the work)
$('bWrite').onclick=async()=>{if(!eng)return say('the writing engine is offline','var(--er)');if(!$('wt').value.trim())return say('type something first','var(--wr)');
  let paper=$('wp').value;if(paper==='marked'){const p=P();if(!p.ok)return say('mark all 4 paper corners first, or pick a paper size','var(--wr)');paper=`${p.W}x${p.H}`}
  const b=new URLSearchParams({text:$('wt').value,paper,margin:$('wm').value,height:$('wh').value,spacing:$('ws2').value,seed:$('wsd').value});
  try{await j(eng+'/write',{method:'POST',body:b});wpShown='';$('wst').textContent='writing...'}catch(e){say('engine: '+e.message,'var(--er)')}};
async function plotPage(f){$('wst').textContent='sending '+f+'...';try{if($('wp').value==='marked'&&P().ok&&!P().use)await saveCfg({usePaper:true});const r=await j(eng+'/send',{method:'POST',body:new URLSearchParams({file:f})});$('wst').textContent=r.msg;await loadJob()}catch(e){$('wst').textContent=e.message}}
async function pollEngine(){if(!eng||tab!=='write')return;try{const s=await j(eng+'/state');$('bWrite').disabled=s.running;
  if(s.running)$('wst').textContent=`writing... ${Math.round(s.elapsed)} s`;else if(s.error)$('wst').textContent=s.error;
  $('wlog').textContent=s.log.split('\n').filter(l=>l.trim()).slice(-3).join('\n');
  const key=s.pages.join();if(key!==wpShown){wpShown=key;const box=$('wpages');box.textContent='';
    s.pages.filter(f=>/^[\w.-]+\.txt$/.test(f)).forEach((f,i)=>{const d=document.createElement('div'),r=document.createElement('div'),b=document.createElement('b'),bt=document.createElement('button'),im=document.createElement('img');
      d.style.marginTop='10px';r.className='row';b.textContent='page '+(i+1);bt.className='p';bt.textContent='Plot this page';bt.onclick=()=>plotPage(f);
      im.src=eng+'/file/'+encodeURIComponent(f.replace(/\.txt$/,'.png'))+'?t='+Date.now();r.append(b,bt);d.append(r,im);box.append(d)});if(s.pages.length&&!s.running)$('wst').textContent='done'}}catch(e){}}
// ---- draw pad (in work-area millimetres)
function cvMm(ev){const g=geom(),r=g.c.getBoundingClientRect(),px=(ev.clientX-r.left)*devicePixelRatio,py=(ev.clientY-r.top)*devicePixelRatio;
  return[Math.min(g.mx,Math.max(0,(px-g.ox)/g.s)),Math.min(g.my,Math.max(0,(g.c.height-g.oy-py)/g.s))]}
$('cv').onpointerdown=e=>{if(tab!=='draw')return;$('cv').setPointerCapture(e.pointerId);cur=[cvMm(e)];drawing.push(cur);draw()};
$('cv').onpointermove=e=>{if(!cur)return;const p=cvMm(e),l=cur[cur.length-1];if(Math.hypot(p[0]-l[0],p[1]-l[1])>=.4){cur.push(p);draw()}};
$('cv').onpointerup=()=>{cur=null};
$('dClr').onclick=()=>{drawing=[];draw()};$('dUndo').onclick=()=>{drawing.pop();draw()};
$('dUp').onclick=async()=>{if(!drawing.length)return say('draw something first','var(--wr)');
  const p=[];for(const s of drawing)s.forEach((q,i)=>p.push([q[0],q[1],i?1:0]));
  // drawn on the work area itself: plot it there, not on the marked sheet
  if(P().use&&P().ok){await saveCfg({usePaper:false});say('"place jobs on this paper" switched off for the drawing','var(--wr)')}
  upload(toTxt([[0,0,0],...p],'freehand'),'drawing.txt')};
document.querySelectorAll('.tabs button').forEach(b=>b.onclick=()=>{tab=b.dataset.t;
  document.querySelectorAll('.tabs button').forEach(x=>x.classList.toggle('on',x===b));
  for(const t of['write','file','draw'])$('t_'+t).style.display=t===tab?'':'none';draw()});
// ---- control
async function start(force){const f=+$('from').value||0;try{const r=await j(`/start?from=${f}${force?'&force=1':''}`,{method:'POST'});say(r.msg)}
  catch(e){if(e.message.startsWith('confirm:')){if(confirm(e.message.slice(8)))start(true)}else say(e.message==='busy'?'busy -- wait until it stops':e.message,'var(--er)')}}
$('bStart').onclick=()=>start(false);$('bFrame').onclick=()=>post('/frame');$('bStop').onclick=()=>post('/stop');$('bE').onclick=()=>post('/estop');
$('bPause').onclick=()=>post(S.state==='paused'?'/resume':'/pause');$('bHome').onclick=()=>post('/home');
$('bOrg').onclick=()=>post('/origin');$('bOff').onclick=()=>post('/motors_off');$('bSG').onclick=()=>post('/sgtest');
$('bGo0').onclick=()=>post('/goto?x=0&y=0');
const after=p=>p.then(()=>setTimeout(loadCfg,400));
$('zD').onclick=()=>post('/pen_set?down=1');$('zU').onclick=()=>post('/pen_set?down=0');
document.querySelectorAll('[data-z]').forEach(b=>b.onclick=()=>post('/servo?d='+b.dataset.z));
$('zSetD').onclick=()=>after(post('/zset?down=1'));$('zSetU').onclick=()=>after(post('/zset?down=0'));
$('zLock').onclick=()=>after(post('/zlock?on='+(cfg.zLock?0:1)));
$('aLift').onchange=e=>saveCfg({autoLift:e.target.checked});$('aRel').onchange=e=>saveCfg({relower:e.target.checked});
$('aBL').onclick=()=>after(post('/area?c=0'));$('aTR').onclick=()=>after(post('/area?c=1'));
const jog=(a,c,k)=>post(`/jog?dx=${a*step*k}&dy=${c*step*k}`);
document.querySelectorAll('[data-j]').forEach(b=>b.onclick=()=>{const[a,c]=b.dataset.j.split(',').map(Number);jog(a,c,1)});
document.querySelectorAll('[data-s]').forEach(b=>b.onclick=()=>{step=+b.dataset.s;document.querySelectorAll('[data-s]').forEach(x=>x.classList.toggle('on',x===b))});
addEventListener('keydown',e=>{if(/INPUT|TEXTAREA|SELECT/.test(document.activeElement.tagName))return;
  if(e.key==='PageDown'||e.key==='PageUp'){e.preventDefault();return post('/pen_set?down='+(e.key==='PageDown'?1:0))}
  const m={ArrowLeft:[-1,0],ArrowRight:[1,0],ArrowUp:[0,1],ArrowDown:[0,-1]}[e.key];if(!m)return;e.preventDefault();jog(m[0],m[1],e.shiftKey?5:1)});
document.querySelectorAll('[data-m]').forEach(b=>b.onclick=()=>post('/mark?i='+b.dataset.m));
document.querySelectorAll('[data-g]').forEach(b=>b.onclick=()=>{const q=(P().corners||[])[+b.dataset.g];if(q&&P().mask>>b.dataset.g&1)post(`/goto?x=${q[0]}&y=${q[1]}`);else say('that corner is not marked yet','var(--wr)')});
$('pTrace').onclick=()=>post('/trace');$('pClr').onclick=()=>{if(confirm('Forget the marked paper?'))post('/paper_clear')};
$('pUse').onchange=e=>saveCfg({usePaper:e.target.checked}).catch(x=>say(x.message,'var(--er)'));
$('bW').onclick=async()=>{if(!confirm('Save WiFi and reboot the plotter?'))return;const b=new URLSearchParams({ssid:$('wss').value,pass:$('wpw').value});
  try{const r=await j('/wifi',{method:'POST',body:b});say(r.msg)}catch(e){say('rebooting...')}};
// ---- diagnostics
let D={};
async function diag(){try{D=await j('/diag');const up=D.uptime,h=Math.floor(up/3600),m=Math.floor(up%3600/60);
  $('dinfo').innerHTML=`firmware ${D.fw}<br>up ${h} h ${m} min &middot; last reset: <span style="color:${/CRASH|BROWNOUT/.test(D.reset)?'var(--er)':'inherit'}">${D.reset}</span><br>`+
    `${D.wifi} &middot; ${D.ip}`+(D.rssi?` &middot; signal ${D.rssi} dBm${D.rssi<-75?' (weak)':''}`:'')+`<br>memory free ${Math.round(D.heap/1024)} kB (lowest ${Math.round(D.heapMin/1024)} kB) &middot; storage ${D.fs}`;
  const L=$('dlog'),end=L.scrollTop+L.clientHeight>=L.scrollHeight-4;
  L.textContent=D.log.map(e=>`${String(Math.floor(e[0]/60)).padStart(4)}:${String(e[0]%60).padStart(2,'0')}  ${e[1]}`).join('\n');if(end)L.scrollTop=L.scrollHeight}catch(e){}}
function save(name,obj){const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(obj,null,1)],{type:'application/json'}));a.download=name;a.click()}
const stamp=()=>new Date().toISOString().slice(0,16).replace(/[:T]/g,'-');
$('dRep').onclick=async()=>save(`vbsm-report-${stamp()}.json`,{status:await j('/status'),diag:await j('/diag'),config:await j('/config'),page:location.href});
$('dBak').onclick=async()=>save(`vbsm-settings-${stamp()}.json`,await j('/config'));
$('dRes').onchange=async e=>{const f=e.target.files[0];if(!f)return;try{const c=JSON.parse(await f.text());if(!confirm(`Restore ${Object.keys(c).length} settings from ${f.name}?`))return;
  await saveCfg(c);say('settings restored','var(--ok)')}catch(x){say('restore failed: '+x.message,'var(--er)')}};
$('dFac').onclick=()=>{if(confirm('Reset ALL settings to defaults (calibration, paper, homing...)? WiFi is kept. Download a backup first if unsure.'))post('/factory')};
$('dUpd').onclick=()=>{const f=$('dBin').files[0];if(!f)return say('pick the .bin first','var(--wr)');if(!confirm(`Flash ${f.name} (${Math.round(f.size/1024)} kB)? The plotter reboots.`))return;
  const x=new XMLHttpRequest(),d=new FormData();d.append('f',f);x.upload.onprogress=e=>$('dpb').style.width=(100*e.loaded/e.total)+'%';
  x.onload=()=>say(x.status===200?'updated -- rebooting, the page reconnects by itself':'update failed: '+x.responseText,x.status===200?'var(--ok)':'var(--er)');
  x.onerror=()=>say('update: connection lost (it may still have worked; wait 20 s)','var(--wr)');x.open('POST','/update');x.send(d)};
// ---- test pattern (generated here, uploaded as a job)
$('bTest').onclick=()=>{const p=[],L=(pts)=>pts.forEach((q,i)=>p.push([q[0],q[1],i?1:0])),o=10,S=100;
  L([[o,o],[o+S,o],[o+S,o+S],[o,o+S],[o,o]]);
  for(let i=1;i<S;i++){const t=i%10?(i%5?1.5:2.5):4;L([[o+i,o],[o+i,o+t]]);L([[o,o+i],[o+t,o+i]])}
  const C=(cx,cy,r)=>{const n=Math.max(24,Math.ceil(2*Math.PI*r/0.5)),q=[];for(let k=0;k<=n;k++){const a=2*Math.PI*k/n;q.push([cx+r*Math.cos(a),cy+r*Math.sin(a)])}L(q)};
  C(o+S/2,o+S/2,40);C(o+S/2,o+S/2,20);C(o+S/2,o+S/2,5);
  for(let k=0;k<6;k++){const x=o+20+k*12;L([[x,o+S-20],[x,o+S-8]]);L([[x+0.5,o+S-8],[x+0.5,o+S-20]])}
  upload(toTxt(p,'test pattern: 100 mm square, 1 mm ticks'),'test_pattern.txt')};
addEventListener('resize',fit);fit();loadCfg().then(loadJob);setInterval(poll,500);setInterval(pollEngine,1500);setInterval(diag,3000);poll();diag();
</script></body></html>)HTML";
