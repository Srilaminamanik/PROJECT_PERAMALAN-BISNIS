const $=id=>document.getElementById(id);
const MN=['Jan','Feb','Mar','Apr','Mei','Jun','Jul','Agu','Sep','Okt','Nov','Des'];
const SAMPLE=[182,177.1,187.9,220.4,227.5,198.5,188.5,192.5,189.5,195.5,201,216.3,209.6,200,205.3,239.2,234.1,206.6,200.2,201.8,198.1,202.7,203.5,217.8,208.2,201.2,215.3,242.9,223.5,222.9,203.3,204.1,201.1,207.5,207.9,218.1,210.5,214.1,235.4,236.3,228.1,229,212.4,215.9,210.6,210.6,209.7,222,211.5,218.5,248.3,235.5,232.4,231.9,222.3,223.6,218.3,219.7,222.9,229.8,223.6,232.7,256.7,226.9,223.4,225,224.9,226.5,219.5,221.8];
const DEF={eta:0.3,lambda:1,gamma:0,mcw:3,rounds:10,depth:1,hold:0,h:14};
const FIELDS=[
 ['eta','Learning rate (η)',0.01,1,0.05,'Besar tiap koreksi'],
 ['lambda','Lambda (λ)',0,50,0.5,'Peredam bobot daun'],
 ['gamma','Gamma (γ)',0,100,0.5,'Gain minimum untuk memecah'],
 ['mcw','Min child weight',1,30,1,'Data minimum per cabang'],
 ['rounds','Jumlah ronde',1,300,1,'Jumlah pohon'],
 ['depth','Kedalaman pohon',1,5,1,'1 = satu aturan per ronde'],
 ['hold','Data uji (bulan terakhir)',0,24,1,'0 = semua data untuk latih'],
 ['h','Horizon ramalan (bulan)',1,36,1,'Berapa bulan ke depan']
];
const FN=['Bulan','Indeks bulan lalu'];
const nf=(x,d=2)=>x.toLocaleString('id-ID',{minimumFractionDigits:d,maximumFractionDigits:d});
const pc=x=>nf(x*100,2)+'%';
const sg=x=>(x>=0?'+':'−')+nf(Math.abs(x));

// ---- tema terang/gelap ----
const root=document.documentElement;
try{const t=localStorage.getItem('tema');if(t==='light'||t==='dark')root.dataset.theme=t}catch(e){}
const isDark=()=>root.dataset.theme?root.dataset.theme==='dark':matchMedia('(prefers-color-scheme: dark)').matches;
const syncTheme=()=>{$('theme').classList.toggle('is-dark',isDark())};
$('theme').addEventListener('click',()=>{
  const t=isDark()?'light':'dark';root.dataset.theme=t;
  try{localStorage.setItem('tema',t)}catch(e){}
  run();
});

// build parameter inputs
$('fields').innerHTML=FIELDS.map(f=>`<div><label for="p_${f[0]}">${f[1]}<span class="hint">${f[5]}</span></label><input type="number" id="p_${f[0]}" min="${f[2]}" max="${f[3]}" step="${f[4]}" value="${DEF[f[0]]}"></div>`).join('');
$('data').value=SAMPLE.join('\n');

function getParams(){
  const P={};
  for(const f of FIELDS){
    let v=parseFloat($('p_'+f[0]).value);
    if(!isFinite(v))v=DEF[f[0]];
    v=Math.min(f[3],Math.max(f[2],v));
    if(['mcw','rounds','depth','hold','h'].includes(f[0]))v=Math.round(v);
    P[f[0]]=v;
  }
  return P;
}
function parseData(){
  const toks=$('data').value.split(/[\n\t;\s]+/).filter(Boolean)
    .flatMap(t=>/^-?\d+,\d+$/.test(t)?[t.replace(',','.')]:t.split(','));
  return toks.map(Number).filter(x=>isFinite(x));
}

// ---- XGBoost (squared error, exact greedy) ----
function build(idx,X,g,depth,P,imp){
  let G=0;for(const i of idx)G+=g[i];
  const H=idx.length,leaf={w:-G/(H+P.lambda)};
  if(depth>=P.depth||H<2*P.mcw)return leaf;
  let best=null;
  for(let f=0;f<2;f++){
    const s=idx.slice().sort((a,b)=>X[a][f]-X[b][f]);
    let GL=0;
    for(let k=0;k<s.length-1;k++){
      GL+=g[s[k]];
      if(X[s[k]][f]===X[s[k+1]][f])continue;
      const HL=k+1,HR=H-HL;
      if(HL<P.mcw||HR<P.mcw)continue;
      const GR=G-GL;
      const gain=0.5*(GL*GL/(HL+P.lambda)+GR*GR/(HR+P.lambda)-G*G/(H+P.lambda))-P.gamma;
      if(!best||gain>best.gain)best={gain,f,thr:X[s[k]][f]};
    }
  }
  if(!best||best.gain<=0)return leaf;
  imp[best.f]+=best.gain;
  const L=idx.filter(i=>X[i][best.f]<=best.thr),R=idx.filter(i=>X[i][best.f]>best.thr);
  return{f:best.f,thr:best.thr,gain:best.gain,l:build(L,X,g,depth+1,P,imp),r:build(R,X,g,depth+1,P,imp)};
}
const walk=(t,x)=>{while(t.f!==undefined)t=x[t.f]<=t.thr?t.l:t.r;return t.w};
function ruleText(t){
  if(t.f===undefined)return sg(t.w).replace(/(\d+),(\d+)/,'$1,$2');
  const nm=FN[t.f],th=t.f===0?Math.round(t.thr):nf(t.thr,1);
  const a=ruleText(t.l),b=ruleText(t.r);
  const wrap=s=>s.includes('Jika')?'('+s+')':s;
  return `Jika ${nm} ≤ ${th}: ${wrap(a)}; selain itu: ${wrap(b)}`;
}

function metrics(rows,y,predFn){
  let ape=0,ae=0,se=0;const dA=[],dP=[];
  for(const r of rows){
    const lag=y[r.t-1],act=y[r.t],d=predFn(r.x),fit=lag+d;
    ape+=Math.abs(act-fit)/Math.abs(act);ae+=Math.abs(act-fit);se+=(act-fit)**2;
    dA.push(act-lag);dP.push(d);
  }
  const n=rows.length,mA=dA.reduce((a,b)=>a+b,0)/n;
  const sst=dA.reduce((a,b)=>a+(b-mA)**2,0),sse=dA.reduce((a,b,i)=>a+(b-dP[i])**2,0);
  return{n,mape:ape/n,mae:ae/n,rmse:Math.sqrt(se/n),r2:sst>0?1-sse/sst:NaN};
}

let chart,lastFc=[];
function run(){
  syncTheme();
  const err=$('err');err.hidden=true;
  const y=parseData(),P=getParams();
  $('dmsg').textContent=y.length+' bulan data terbaca.';
  if(y.length<12){err.textContent='Data terlalu sedikit. Isi minimal 12 bulan nilai.';err.hidden=false;return}
  const [sy,sm]=($('start').value||'2021-01').split('-').map(Number);
  const m0=(sm||1)-1,y0=sy||2021;
  const lab=i=>{const t=y0*12+m0+i;return MN[t%12]+' '+String(Math.floor(t/12)).slice(-2)};
  const labL=i=>{const t=y0*12+m0+i;return MN[t%12]+' '+Math.floor(t/12)};
  const n=y.length,N=n-1;
  const hold=Math.min(P.hold,N-8),nTr=N-hold;
  const rows=[];
  for(let t=1;t<n;t++)rows.push({t,x:[(m0+t)%12+1,y[t-1]],tg:y[t]-y[t-1]});
  const tr=rows.slice(0,nTr),te=rows.slice(nTr);
  const base=tr.reduce((a,r)=>a+r.tg,0)/tr.length;
  const X=tr.map(r=>r.x),idxAll=tr.map((_,i)=>i),pred=tr.map(()=>base),imp=[0,0],trees=[];
  for(let r=0;r<P.rounds;r++){
    const g=pred.map((p,i)=>p-tr[i].tg);
    const tree=build(idxAll,X,g,0,P,imp);
    trees.push(tree);
    for(let i=0;i<tr.length;i++)pred[i]+=P.eta*walk(tree,X[i]);
  }
  const predFn=x=>{let s=base;for(const t of trees)s+=P.eta*walk(t,x);return s};
  const mt=metrics(tr,y,predFn),mv=te.length?metrics(te,y,predFn):null;
  // forecast
  const fc=[];let prev=y[n-1];
  for(let k=0;k<P.h;k++){
    const d=predFn([(m0+n+k)%12+1,prev]);prev+=d;fc.push({v:prev,d,lab:labL(n+k)});
  }
  const avgF=fc.reduce((a,b)=>a+b.v,0)/fc.length;
  const last12=y.slice(-12),avgL=last12.reduce((a,b)=>a+b,0)/12,chg=avgF/avgL-1;

  // header ramalan (di atas grafik)
  const lastLab=labL(n-1),f0=fc[0],fl=fc[fc.length-1];
  const chip=(d,t)=>`<span class="chip ${d>=0?'up':'down'}">${t}</span>`;
  $('hhead').innerHTML=
    `<div class="hh-main"><div class="k">Ramalan ${f0.lab}</div><div class="big">${nf(f0.v)}</div>`+
    chip(f0.d,sg(f0.d)+' dari '+lastLab+' ('+nf(y[n-1])+')')+`</div>`+
    `<dl class="hh-stats">`+
    `<div><dt>Rata-rata ${P.h} bulan ke depan</dt><dd>${nf(avgF)}</dd></div>`+
    `<div><dt>Dibanding 12 bulan terakhir</dt><dd class="${chg>=0?'upt':'downt'}">${(chg>=0?'+':'−')+pc(Math.abs(chg))}</dd><small>rata-rata aktual ${nf(avgL)}</small></div>`+
    (P.h>1?`<div><dt>Ramalan ${fl.lab}</dt><dd>${nf(fl.v)}</dd></div>`:'')+
    `</dl>`;

  // akurasi
  const M=(k,v,s)=>`<div class="m"><div class="k">${k}</div><div class="v">${v}</div><div class="s">${s}</div></div>`;
  $('cards').innerHTML=
    M('MAPE data latih',pc(mt.mape),mt.n+' bulan')+
    M('MAPE data uji',mv?pc(mv.mape):'–',mv?mv.n+' bulan terakhir':'Atur data uji di parameter')+
    M('MAE',nf(mt.mae),mv?'Uji: '+nf(mv.mae):'poin indeks, data latih')+
    M('RMSE',nf(mt.rmse),mv?'Uji: '+nf(mv.rmse):'poin indeks, data latih')+
    M('R² perubahan bulanan',isFinite(mt.r2)?nf(mt.r2,3):'–',mv&&isFinite(mv.r2)?'Uji: '+nf(mv.r2,3):'data latih');
  const ref=mv?mv.mape:mt.mape,vd=$('verdict');
  const band=ref<0.1?['Sangat akurat','up']:ref<0.2?['Akurasi baik','neutral']:ref<0.5?['Akurasi cukup','neutral']:['Akurasi lemah','down'];
  vd.textContent=band[0]+(mv?' (data uji)':' (data latih)');vd.className='chip '+band[1];

  lastFc=fc.map((r,k)=>{const t=y0*12+m0+n+k;return{bulan:Math.floor(t/12)+'-'+String(t%12+1).padStart(2,'0'),v:r.v,d:r.d}});
  $('dlcsv').disabled=false;
  // forecast table
  let p0=y[n-1];
  $('ftab').innerHTML=fc.map(r=>`<tr><td>${r.lab}</td><td class="num">${nf(r.v)}</td><td class="num ${r.d>=0?'up':'down'}">${sg(r.d)}</td></tr>`).join('');

  // importance
  const tot=imp[0]+imp[1];
  $('imp').innerHTML=FN.map((nm,i)=>{const s=tot>0?imp[i]/tot:0;return `<div><div style="display:flex;justify-content:space-between"><span>${nm}</span><b>${nf(s*100,1)}%</b></div><div class="bar"><i style="width:${s*100}%"></i></div></div>`}).join('')||'';
  if(tot<=0)$('imp').innerHTML='<p class="note">Tidak ada pemisahan pohon. Turunkan gamma atau min child weight.</p>';

  // rules
  const shown=trees.slice(0,60);
  $('rules').innerHTML=shown.map((t,i)=>`<tr><td>${i+1}</td><td class="rule">${t.f===undefined?'Tanpa pemisahan: '+sg(t.w):ruleText(t)}</td><td class="num">${t.f===undefined?'–':nf(t.gain)}</td></tr>`).join('')+(trees.length>60?`<tr><td colspan="3" class="note">${trees.length-60} ronde lain tidak ditampilkan.</td></tr>`:'');

  // chart
  const total=n+P.h,labels=Array.from({length:total},(_,i)=>lab(i));
  const nul=()=>Array(total).fill(null);
  const act=nul(),fit=nul(),tst=nul(),fcs=nul();
  for(let i=0;i<n;i++)act[i]=y[i];
  tr.forEach(r=>fit[r.t]=r.x[1]+predFn(r.x));
  te.forEach(r=>tst[r.t]=r.x[1]+predFn(r.x));
  if(te.length)tst[te[0].t-1]=fit[te[0].t-1];
  fcs[n-1]=y[n-1];fc.forEach((r,k)=>fcs[n+k]=r.v);
  draw(labels,[
    {label:'Aktual',data:act,c:'--actual',w:2.5,fill:true,pts:[n-1]},
    {label:'Model (data latih)',data:fit,c:'--fit',w:1.5},
    ...(te.length?[{label:'Model (data uji)',data:tst,c:'--fit',w:1.5,dash:[2,3]}]:[]),
    {label:'Ramalan',data:fcs,c:'--fc',w:2.5,dash:[6,4],pts:[total-1]}
  ],n-1);
}
function hexA(h,a){
  if(h[0]!=='#')return h;
  h=h.slice(1);if(h.length===3)h=h.split('').map(x=>x+x).join('');
  const v=parseInt(h,16);return `rgba(${v>>16&255},${v>>8&255},${v&255},${a})`;
}
// zona ramalan: area berarsir di kanan data aktual
const zonePlugin={id:'zone',beforeDatasetsDraw(ch,_,o){
  if(!o||o.from==null)return;
  const {ctx,chartArea:a,scales:{x}}=ch,x0=x.getPixelForValue(o.from);
  const p=document.createElement('canvas');p.width=p.height=8;
  const q=p.getContext('2d');q.strokeStyle=hexA(o.color,.28);q.lineWidth=1;
  q.beginPath();q.moveTo(-1,9);q.lineTo(9,-1);q.stroke();
  ctx.save();
  ctx.fillStyle=hexA(o.color,.07);ctx.fillRect(x0,a.top,a.right-x0,a.bottom-a.top);
  ctx.fillStyle=ctx.createPattern(p,'repeat');ctx.fillRect(x0,a.top,a.right-x0,a.bottom-a.top);
  ctx.strokeStyle=hexA(o.color,.6);ctx.setLineDash([4,4]);ctx.lineWidth=1;
  ctx.beginPath();ctx.moveTo(x0,a.top);ctx.lineTo(x0,a.bottom);ctx.stroke();
  ctx.setLineDash([]);ctx.fillStyle=o.text;ctx.font='600 11px "Segoe UI",system-ui,sans-serif';
  ctx.textAlign='left';ctx.fillText('Ramalan',x0+8,a.top+16);
  ctx.restore();
}};
function draw(labels,ds,from){
  if(typeof Chart==='undefined'){$('cerr').hidden=false;return}
  const cs=getComputedStyle(document.documentElement),c=n=>cs.getPropertyValue(n).trim();
  if(chart)chart.destroy();
  chart=new Chart($('cv'),{type:'line',plugins:[zonePlugin],
    data:{labels,datasets:ds.map(d=>{
      const col=c(d.c);
      return{label:d.label,data:d.data,borderColor:col,borderWidth:d.w,borderDash:d.dash||[],
        backgroundColor:d.fill?(cx=>{
          const a=cx.chart.chartArea;if(!a)return hexA(col,.1);
          const g=cx.chart.ctx.createLinearGradient(0,a.top,0,a.bottom);
          g.addColorStop(0,hexA(col,.22));g.addColorStop(1,hexA(col,0));return g;
        }):col,
        fill:d.fill?'start':false,
        pointRadius:d.pts?(cx=>d.pts.includes(cx.dataIndex)?5:0):0,
        pointBackgroundColor:col,pointBorderColor:c('--surface'),pointBorderWidth:2,
        pointHoverRadius:5,pointHoverBackgroundColor:col,pointHoverBorderColor:c('--surface'),pointHoverBorderWidth:2,
        tension:0,spanGaps:false};
    })},
    options:{responsive:true,maintainAspectRatio:false,animation:false,
      layout:{padding:{top:4,right:6}},
      interaction:{mode:'index',intersect:false},
      plugins:{
        zone:{from,color:c('--fc'),text:c('--fc-t')},
        legend:{align:'start',labels:{color:c('--text'),usePointStyle:true,pointStyle:'rectRounded',boxWidth:14,boxHeight:6,padding:16,font:{size:12.5},
          generateLabels:ch=>Chart.defaults.plugins.legend.labels.generateLabels(ch).map(l=>({...l,strokeStyle:l.fillStyle}))}},
        tooltip:{backgroundColor:c('--tip'),titleColor:c('--tip-t'),bodyColor:c('--tip-t'),padding:10,cornerRadius:8,boxPadding:5,usePointStyle:true,
          filter:i=>i.parsed.y!==null&&!(i.dataset.label==='Ramalan'&&i.dataIndex===from),
          callbacks:{label:i=>' '+i.dataset.label+': '+nf(i.parsed.y)}}},
      scales:{
        x:{ticks:{color:c('--muted'),maxTicksLimit:12,maxRotation:0},grid:{display:false},border:{color:c('--border')}},
        y:{ticks:{color:c('--muted'),callback:v=>nf(v,0)},grid:{color:hexA(c('--border'),.8)},border:{display:false},title:{display:true,text:'Indeks',color:c('--muted')}}}}});
}

// ---- unggah file ----
let WB=null,SC={};
const MRE=/^(jan|feb|mar|apr|mei|may|jun|jul|agu|agt|ags|aug|sep|okt|oct|nov|des|dec)/i;
const MIDX={jan:0,feb:1,mar:2,apr:3,mei:4,may:4,jun:5,jul:6,agu:7,agt:7,ags:7,aug:7,sep:8,okt:9,oct:9,nov:10,des:11,dec:11};
const isNum=v=>typeof v==='number'&&isFinite(v);
const isMon=v=>typeof v==='string'&&MRE.test(v.trim());
const colName=i=>{let s='';i++;while(i>0){s=String.fromCharCode(65+(i-1)%26)+s;i=Math.floor((i-1)/26)}return s};
const dateYM=d=>{const t=new Date(d.getTime()+12*3600e3);return{y:t.getUTCFullYear(),m:t.getUTCMonth()}};
function startFromHeader(A,mr,c){
  const m=MIDX[A[mr][c].trim().slice(0,3).toLowerCase()];
  for(let k=c;k>=0&&mr>0;k--){const v=parseInt(A[mr-1][k]);if(v>=1990&&v<=2100)return{y:v,m};}
  return null;
}
function candidates(name){
  const A=XLSX.utils.sheet_to_json(WB.Sheets[name],{header:1,raw:true,defval:null,blankrows:true}),out=[];
  let mr=-1;
  for(let r=0;r<Math.min(A.length,15);r++){if(A[r].filter(isMon).length>=6){mr=r;break}}
  for(let r=0;r<A.length;r++){
    const row=A[r];if(r===mr||typeof row[0]!=='string')continue;
    let cols=[],cur=[];
    for(let c=1;c<=row.length;c++){
      if(c<row.length&&isNum(row[c])&&(mr<0||isMon(A[mr][c])))cur.push(c);
      else{if(cur.length>cols.length)cols=cur;cur=[]}
    }
    if(cols.length>=12)out.push({label:'Baris: '+row[0].trim(),vals:cols.map(c=>row[c]),start:mr>=0?startFromHeader(A,mr,cols[0]):null});
  }
  if(out.length)return out;
  const W=Math.max(0,...A.map(r=>r.length));
  for(let c=0;c<W;c++){
    let best=[],cur=[];
    for(let i=0;i<A.length;i++){if(isNum(A[i][c]))cur.push(i);else{if(cur.length>best.length)best=cur;cur=[]}}
    if(cur.length>best.length)best=cur;
    if(best.length<12)continue;
    const first=best[0],hd=first>0&&typeof A[first-1][c]==='string'?A[first-1][c].trim():'';
    let st=null;
    for(let c2=0;c2<W&&!st;c2++){if(A[first][c2] instanceof Date)st=dateYM(A[first][c2])}
    out.push({label:'Kolom '+colName(c)+(hd?': '+hd:''),vals:best.map(i=>A[i][c]),start:st});
  }
  return out;
}
function pickDefault(list){
  let i=list.findIndex(s=>/indeks total/i.test(s.label));
  if(i<0)i=list.findIndex(s=>/indeks|total|nilai|penjualan/i.test(s.label));
  return Math.max(0,i);
}
function fillSeries(){
  const list=SC[$('sheet').value]||[];
  $('series').innerHTML=list.map((s,i)=>`<option value="${i}">${s.label.replace(/</g,'&lt;')} (${s.vals.length} nilai)</option>`).join('');
  $('series').value=pickDefault(list);
  applySeries();
}
function applySeries(){
  const s=(SC[$('sheet').value]||[])[+$('series').value];if(!s)return;
  $('data').value=s.vals.join('\n');
  let t='Terbaca '+s.vals.length+' nilai dari “'+s.label+'”';
  if(s.start){$('start').value=s.start.y+'-'+String(s.start.m+1).padStart(2,'0');t+=', mulai '+MN[s.start.m]+' '+s.start.y+'.'}
  else t+='. Bulan pertama tidak terbaca, periksa isian bulan data pertama.';
  $('fmsg').className='msg';$('fmsg').textContent=t;
  run();
}
$('file').addEventListener('change',e=>{
  const f=e.target.files[0];if(!f)return;
  $('fname').textContent=f.name;
  const bad=m=>{$('fmsg').className='msg err';$('fmsg').textContent=m;$('pick').hidden=true};
  if(typeof XLSX==='undefined'){bad('Pembaca file tidak bisa dimuat. Tempel nilai secara manual di kotak di bawah.');return}
  const rd=new FileReader();
  rd.onerror=()=>bad('File tidak bisa dibaca. Coba simpan ulang sebagai .xlsx atau .csv.');
  rd.onload=()=>{
    try{
      WB=XLSX.read(new Uint8Array(rd.result),{type:'array',cellDates:true});
      SC={};
      for(const n of WB.SheetNames){const c=candidates(n);if(c.length)SC[n]=c}
      const names=Object.keys(SC);
      if(!names.length){bad('Tidak ditemukan deret angka minimal 12 bulan. Pastikan data berurutan dalam satu baris atau satu kolom, atau tempel manual.');return}
      $('sheet').innerHTML=names.map(n=>`<option>${n.replace(/</g,'&lt;')}</option>`).join('');
      const pref=names.find(n=>SC[n].some(s=>/indeks total/i.test(s.label)));
      if(pref)$('sheet').value=pref;
      $('pick').hidden=false;
      fillSeries();
    }catch(x){bad('File tidak bisa diproses. Coba simpan ulang sebagai .xlsx atau .csv.')}
  };
  rd.readAsArrayBuffer(f);
});
{const dz=document.querySelector('.drop');
['dragenter','dragover'].forEach(t=>$('file').addEventListener(t,()=>dz.classList.add('over')));
['dragleave','drop','change'].forEach(t=>$('file').addEventListener(t,()=>dz.classList.remove('over')));}
$('sheet').addEventListener('change',fillSeries);
$('series').addEventListener('change',applySeries);

let tm;const later=()=>{clearTimeout(tm);tm=setTimeout(run,250)};
$('fields').addEventListener('input',later);
$('start').addEventListener('input',later);
$('data').addEventListener('input',later);
$('run').onclick=()=>{
  run();
  const t=new Date().toLocaleTimeString('id-ID');
  $('dmsg').textContent+=' Ramalan dihitung ulang pukul '+t+'.';
  $('cards').scrollIntoView({behavior:'smooth',block:'start'});
};
$('sample').onclick=()=>{$('data').value=SAMPLE.join('\n');$('start').value='2021-01';run()};
$('reset').onclick=()=>{for(const f of FIELDS)$('p_'+f[0]).value=DEF[f[0]];run()};
try{matchMedia('(prefers-color-scheme: dark)').addEventListener('change',run)}catch(e){}
window.addEventListener('load',run);
run();

// unduh hasil ramalan sebagai CSV
$('dlcsv').addEventListener('click',()=>{
  if(!lastFc.length)return;
  const id=$('csvfmt').value==='id',sep=id?';':',';
  const num=x=>{const s=x.toFixed(2);return id?s.replace('.',','):s};
  const lines=[['Bulan','Ramalan indeks','Perubahan dari bulan lalu'].join(sep)]
    .concat(lastFc.map(r=>[r.bulan,num(r.v),num(r.d)].join(sep)));
  const blob=new Blob(['\uFEFF'+lines.join('\r\n')],{type:'text/csv;charset=utf-8'});
  const u=URL.createObjectURL(blob),el=document.createElement('a');
  el.href=u;el.download='hasil_peramalan_xgboost.csv';
  document.body.appendChild(el);el.click();el.remove();
  setTimeout(()=>URL.revokeObjectURL(u),1000);
});
