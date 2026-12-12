// Camera-ready figure renderer. Run `node paper/camera_ready/draw.cjs [--svg-only]` from repo root.
const fs = require('node:fs'), path = require('node:path'), assert = require('node:assert/strict');
const {execFileSync} = require('node:child_process');
const svgOnly = process.argv.includes('--svg-only');
const root = path.resolve(__dirname,'../..');
const outDir = path.join(__dirname,'figures');
fs.mkdirSync(outDir,{recursive:true});
const read = file=>fs.readFileSync(path.join(root,file),'utf8');
const data = file=>JSON.parse(read('supplementary/data/'+file+'.json').replaceAll(': NaN',': null'));
const result = file=>JSON.parse(read('rebuttal/results/'+file+'.json').replaceAll(': NaN',': null'));
const sum = a=>a.reduce((x,y)=>x+y,0), mean = a=>sum(a)/a.length;
const q=(arr,t)=>{const a=arr.slice().sort((x,y)=>x-y), i=t*(a.length-1), j=Math.floor(i); return a[j]+(a[Math.ceil(i)]-a[j])*(i-j)};
function spearman(a,b){
 const rank=v=>v.map(x=>v.filter(y=>y<x).length+.5*v.filter(y=>y===x).length-v.length/2);
 const r=rank(a), t=rank(b), inner=(u,v)=>sum(u.map((x,i)=>x*v[i]));
 return inner(r,t)/Math.sqrt(inner(r,r)*inner(t,t));
}
const quart=a=>[.25,.5,.75].map(t=>q(a,t));
function wilson(k,n){
 const p=k/n, z=1.95996398454, d=1+z*z/n, v=(p+z*z/(2*n))/d, e=z/d*Math.sqrt(p*(1-p)/n+z*z/(4*n*n));
 return [v-e,v+e];
}
const blue='#3859CC', dark='#2546AB', coral='#DE5B36', rust='#BB4221', mint='#008779',
 ink='#172238', grey='#4A586D', faint='#77869D', light='#DDE3ED', ice='#DDE6FF', peach='#FCE1D5', white='#FFFFFF';
const lin=(a,b,u,v)=>x=>u+(x-a)/(b-a)*(v-u);
const log=(a,b,u,v)=>x=>lin(Math.log(a),Math.log(b),u,v)(Math.log(x));
const fmt=x=>Number(x.toFixed(3));
const set=[];
let s='', ops=[];
function text(x,y,t,size=15,col=ink,anchor='start',weight=400,attrs=''){
 const parts=String(t).split(tau).flatMap((part,i)=>[
  ...(i ? [['τ',size,0],['S',11,3],[' ',size,0]] : []),[part,size,0]
 ]);
 ops.push({kind:'text',x,y,parts,fill:col,anchor,weight,vertical:attrs.includes('rotate(-90')});
 s+='<text x="'+x+'" y="'+y+'" font-size="'+size+'" fill="'+col+'" text-anchor="'+anchor+'" font-weight="'+weight+'" '+attrs+'>'+t+'</text>\n';
}
function rect(x,y,w,h,c){
 ops.push({kind:'rect',x,y,w,h,fill:c});
 s+='<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" fill="'+c+'"/>\n'
}
function curve(points,c=blue,width=3,dash='',fill='none'){
 assert(points.every(p=>p.every(Number.isFinite)));
 ops.push({kind:'path',points,stroke:c,width,dash:dash?dash.split(' ').map(Number):[],fill});
 s+='<path d="M'+points.map(p=>p.map(fmt).join(',')).join(' L')+(fill==='none'?'':' Z')+'" stroke="'+c+'" stroke-width="'+width+'" fill="'+fill+'" '+(dash?'stroke-dasharray="'+dash+'"':'')+'/>\n'
}
const line=(x,y,u,v,c=light,w=1.2,dash='')=>curve([[x,y],[u,v]],c,w,dash);
function dot(x,y,r=5,c=blue,edge=white,w=1.4,shape='o'){
 if(shape==='o'||shape==='s')ops.push({kind:shape==='o'?'ellipse':'rect',x:x-r,y:y-r,w:2*r,h:2*r,fill:c,stroke:edge,width:w});
 let a='fill="'+c+'" stroke="'+edge+'" stroke-width="'+w+'"';
 if(shape==='o') s+='<circle cx="'+x+'" cy="'+y+'" r="'+r+'" '+a+'/>\n';
 if(shape==='s') s+='<rect x="'+(x-r)+'" y="'+(y-r)+'" width="'+2*r+'" height="'+2*r+'" '+a+'/>\n';
 if(shape==='t') curve([[x,y-r*1.2],[x-r*1.1,y+r*.84],[x+r*1.1,y+r*.84]],edge,w,'',c);
 if(shape==='d') curve([[x,y-r*1.2],[x+r,y],[x,y+r*1.2],[x-r,y]],edge,w,'',c);
}
function band(a,x,y,c=ice){curve([...a.map(([u,l])=>[x(u),y(l)]),...a.map(([u,,,h])=>[x(u),y(h)]).reverse()],'none',0,'',c)}
function trace(a,x,y,c=blue,w=3.6,dash=''){curve(a.map(([u,,m])=>[x(u),y(m)]),c,w,dash)}
function title(x,y,letter,label){
 text(x,y,'('+letter+')',17.8,ink,'start',700);
 text(x+31,y,label,17.8,ink,'start',700);
}
function key(x,y,c,label,shape='o',empty=false,size=14.5){
 dot(x+5,y-5,shape==='s'?4.4:5.1,empty?white:c,c,1.7,shape); text(x+18,y,label,size,grey)
}
const xlab=(x,y,t)=>text(x,y,t,15.7,ink,'middle',500);
const ylab=(x,y,t)=>text(x,y,t,15.7,ink,'middle',500,'transform="rotate(-90 '+x+' '+y+')"');
function ygrid(x1,x2,y,values,labels,offset=10){
 values.forEach((v,i)=>{line(x1,y(v),x2,y(v));text(x1-offset,y(v)+5,labels?labels[i]:v,14.2,grey,'end')})
}
function ticks(x,b,values,labels){
 values.forEach((v,i)=>text(x(v),b,labels?labels[i]:v,14.2,grey,'middle'))
}
function finish(name,w,h,description){
 assert(!/NaN|undefined|Infinity/.test(s));
 const body='<rect width="'+w+'" height="'+h+'" fill="white"/><g font-family="Helvetica Neue, Arial, sans-serif" stroke-linejoin="round" stroke-linecap="round">'+s+'</g>';
 const svg='<svg xmlns="http://www.w3.org/2000/svg" width="'+w+'" height="'+h+'" viewBox="0 0 '+w+' '+h+'"><title>'+description+'</title>\n'+body+'</svg>';
 fs.writeFileSync(path.join(outDir,name+'.svg'),svg);
 set.push({name,w,h,body,svg,ops});s='';ops=[];
}
function teaser(){
 const a=data('parity_teaser/teaser_curves').arms, x=log(100,15000,70,345), y=lin(.4,1,220,20);
 ygrid(68,345,y,[.5,.75,1],['50%','75%','100%']);
 line(68,y(.95),345,y(.95),faint,1.5,'5 5');
 text(58,y(.95)+6,'95%',14.2,grey,'end',500);
 for(const arm of a){
  const hi=arm.label==='high', c=hi?blue:coral;
  const arr=arm.curves[0].steps.map((t,i)=>[t,...quart(arm.curves.map(r=>r.test_acc[i]))]).filter(r=>r[0]>=100);
  band(arr,x,y,hi?ice:peach); trace(arr,x,y,c,4,hi?'':'9 6');
  const ty=y(arr.at(-1)[2]);
  dot(345,ty,5,c,white,1.3,hi?'o':'s');
  text(360,ty+5,hi?'High E':'Low E',16.5,hi?dark:rust,'start',700);
  text(360,ty+23,sum(arm.events)+'/'+arm.curves.length+' grok',15,hi?dark:rust,'start',600);
  text(360,ty+44,'E = '+arm.conditioning.toFixed(hi?4:5).slice(1),13.9,grey);
  text(360,ty+61,'C = '+arm.coverage.toFixed(3).slice(1),13.9,grey);
 }
 ticks(x,236,[100,300,1000,3000,15000],['100','300','1k','3k','15k']);
 xlab(207,261,'Training steps (log scale)');ylab(16,119,'Test accuracy');
 finish('parity_matched',480,269,'Near-matched coverage, different conditioning');
}
function parity(){
 const bank=data('decisive_parity_v2/parity_decisive_v2'), dense=data('decisive_parity_v2/parity_decisive_dense');
 const assoc=result('cluster_stats').timing.headline_43.composition_level_rmst_association_all_clusters.associations;
 const dose=data('parity_dose_response/dose_response_merged');
 title(5,20,'a','Sparse parity across 43 compositions');
 let x=lin(.12,1.02,76,478),y=log(.0016,.17,201,42);
 ygrid(76,478,y,[.002,.01,.05,.15],['.002','.01','.05','.15']);
 ticks(x,223,[.2,.4,.6,.8,1],['.2','.4','.6','.8','1.0']);
 ylab(17,121,'Conditioning E');xlab(277,246,'Input coverage C');
 const points=bank.compositions.map(r=>[x(r.coverage),y(r.conditioning),sum(bank.records.filter(b=>b.cid===r.cid).map(b=>b.event))]);
 assert.equal(sum(points.map(p=>p[2])),250);
 for(let [u,v,k] of points){
  if(k===8)dot(u,v,4.8,blue,white,1.35);
  else if(k===0)dot(u,v,4,white,coral,2,'s');
  else dot(u,v,4.7,mint,white,1.25,'t');
 }
 key(88,64,blue,'8/8 grok');key(88,86,mint,'1–7/8 grok','t');key(88,108,coral,'0/8 grok','s',true);
 title(522,20,'b','Partial correlation with 15k RMST');
 x=lin(-.8,.33,546,990);
 [-.75,-.5,-.25,0,.25].forEach(v=>line(x(v),43,x(v),199,v===0?faint:light,1.25,v===0?'5 5':''));
 ticks(x,223,[-.75,-.5,-.25,0,.25],['−.75','−.50','−.25','0','+.25']);
 xlab(768,246,'Partial Spearman ρ  (95% CI)');
 const rows=[[assoc.conditioning_vs_rmst_partial_given_coverage,'Conditioning E  |  C',blue],[assoc.coverage_vs_rmst_partial_given_conditioning,'Coverage C  |  E',grey]];
 rows.forEach(([r,label,c],i)=>{
  const yy=94+79*i, [lo,hi]=r.ci95, est=r.estimate;
  const f=v=>v.toFixed(2).replace('-0.','−.').replace('0.','.');
  rect(540,yy-45,455,23,white);
  text(546,yy-28,label,15.8,c,'start',600);
  text(988,yy-28,f(est)+'   ['+f(lo)+', '+f(hi)+']',15.3,c,'end',500);
  line(x(lo),yy,x(hi),yy,c,3.6);
  for(let v of [lo,hi])line(x(v),yy-6,x(v),yy+6,c,2);
  dot(x(est),yy,7.1,c,white,1.7,i?'s':'o');
 });
 title(5,288,'c','Conditioning at near-fixed coverage');
 x=lin(0,.061,76,478); y=lin(0,1,464,318);
 ygrid(76,478,y,[0,.5,1],['0%','50%','100%']);
 const ladder=dose.doses.map(d=>{
  const group=dose.records.filter(t=>t.dose===d.dose), k=sum(group.map(r=>r.event)), n=group.length;
  assert.equal(n,16); const [l,h]=wilson(k,n);return [d.conditioning,l,k/n,h]
 }).sort((a,b)=>a[0]-b[0]);
 band(ladder,x,y);trace(ladder,x,y);
 ladder.forEach(([v,,p])=>dot(x(v),y(p),5.2));
 text(83,335,'C = .67–.73',15,grey);
 const rho=spearman(ladder.map(t=>t[0]),ladder.map(t=>t[2]));
 assert.equal(rho.toFixed(3),'0.876');
 text(83,357,'ρ = '+rho.toFixed(3).slice(1),16,dark,'start',600);
 ticks(x,489,[0,.015,.03,.045,.06],['0','.015','.030','.045','.060']);
 xlab(277,512,'Conditioning E');ylab(17,391,'Grokking rate');
 title(522,288,'d','Onset on unseen compositions');
 const seen=new Set(bank.compositions.map(b=>b.counts.join(',')));
 const held=dense.compositions.filter(b=>!seen.has(b.counts.join(',')));
 const onsets=held.map(b=>[1/(b.conditioning+.01),dense.records.filter(r=>r.cid===b.cid&&r.event).map(r=>r.onset/1000)]).filter(([,arr])=>arr.length);
 assert.deepEqual([held.length,onsets.length,sum(onsets.map(d=>d[1].length))],[64,51,339]);
 const iq=onsets.map(([e,arr])=>[e,...quart(arr)]);
 assert(iq.every(([u,l,m,h])=>u>=8&&u<=34&&l>=0&&h<=15));
 const observed=onsets.flatMap(([u,arr])=>arr.map(v=>[u,v]));
 const runRho=spearman(observed.map(r=>r[0]),observed.map(r=>r[1]));
 assert.equal(runRho.toFixed(3),'0.666');
 x=lin(8,34,585,991);y=lin(0,15,464,318);
 ygrid(585,991,y,[0,5,10,15],['0','5k','10k','15k']);
 iq.forEach(([v,l,m,h])=>line(x(v),y(l),x(v),y(h),'#8FA5E3',2.5));
 iq.forEach(([v,l,m,h])=>dot(x(v),y(m),5.1,blue,white,1.3));
 text(598,338,'339 onsets',15,grey);text(598,360,'Run-level ρ = '+runRho.toFixed(3).slice(1),15.5,dark,'start',600);
 ticks(x,489,[10,15,20,25,30]);
 xlab(788,512,'Inverse rate  1 / (E + .01)');ylab(538,391,'Median onset (steps)');
 finish('parity_summary',1014,520,'Coverage, conditioning and time to grok on sparse parity');
}
const tau='τ<tspan dy="3" font-size="11">S</tspan><tspan dy="-3"> </tspan>';
function target(){
 const raw=result('target_alignment_analysis'), pairs=raw.pairs;
 const changed=pairs.filter(r=>r.rmst_fast_minus_slow!==0);
 const ties=pairs.filter(r=>r.rmst_fast_minus_slow===0);
 assert.deepEqual(['fast','slow'].map(k=>sum(pairs.map(p=>p[k+'_outcomes'].events))),[40,19]);
 assert.equal(Math.round(mean(pairs.map(r=>r.rmst_fast_minus_slow))),-2128);
 assert.equal(changed.length,7);assert.equal(ties.length,9);
 assert(ties.every(r=>r.fast_outcomes.events===0&&r.slow_outcomes.events===0));
 assert(changed.every(r=>r.rmst_fast_minus_slow<0 && r.event_rate_fast_minus_slow>0));
 title(4,19,'a','Time to grok at fixed spectrum');
 const x=lin(0,15000,56,326);
 text(7,49,'Pair',14.5,grey,'start',500);
 text(191,49,'RMST (steps)',14.5,grey,'middle',500);
 text(408,19,'Events / 8',14.5,grey,'middle',500);
 for(const [u,c,t,shape] of [[374,blue,'Low','o'],[444,coral,'High','s']]){
  dot(u-25,44,4.4,c,white,1.2,shape);
  text(u+6,49,t+' '+tau,14,c,'middle',600);
 }
 for(let v of [0,5000,10000,15000])line(x(v),59,x(v),218,light);
 changed.forEach((p,i)=>{
  const y=69+i*23, a=p.fast_outcomes, b=p.slow_outcomes, f=x(a.rmst_kaplan_meier), t=x(b.rmst_kaplan_meier);
  text(21,y+5,p.pair_id,14.8,grey,'middle');
  if(t-f>=8)line(f,y,t,y,'#96A9D7',3.2);
  const gap=t-f<8?4.6:0;
  dot(t,y-gap,4.5,coral,white,1.25,'s');dot(f,y+gap,5.1,blue,white,1.25);
  text(374,y+5,a.events,15.5,dark,'middle',600);text(444,y+5,b.events,15.5,rust,'middle',600);
 });
 ticks(x,237,[0,5000,10000,15000],['0','5k','10k','15k']);
 text(240,261,'9 other pairs tied at 15k steps (0/8 in both arms)',14.6,grey,'middle');
 line(5,275,475,275);
 title(4,299,'b','All 16 pairs'); text(474,299,'Lower '+tau+' minus higher '+tau,14.5,grey,'end',500);
 const ef=raw.outcomes.co_primary_endpoints;
 const format=(v,i,unit)=> (v<0?'−':'+')+(i?Math.abs(Math.round(v)).toLocaleString('en-US'):Math.abs(v*100).toFixed(1))+(unit?(i?' steps':' pp'):'');
 [ef.event_rate_fast_minus_slow,ef.rmst_15000_fast_minus_slow_steps].forEach((obj,i)=>{
  const v=obj.mean_fast_minus_slow, ci=obj.crossed_pair_common_seed_bootstrap_95_ci.interval, yy=324+i*23;
  text(6,yy,i?'RMST':'Grokking rate',15,ink);
  text(250,yy,format(v,i,true),16,dark,'end',700);
  text(473,yy,'95% CI  ['+ci.map(v=>format(v,i,false)).join(', ')+']',14.3,grey,'end');
 });
 finish('target_matched',480,355,'Target alignment at fixed spectrum. Differences are lower minus higher tau.');
}
function conjunction(){
 const fiber=result('fiber_training').records;
 const [headers,...lines]=read('rebuttal/results/followup_analysis_e3_compositions.csv').trim().split(/\r?\n/);
 const rows=lines.map(l=>Object.fromEntries(l.split(',').map((v,i)=>[headers.split(',')[i],v])));
 title(4,20,'a','Identical circuit Gram');
 key(6,50,blue,'High C (8/8)');key(150,50,coral,'Low C (0/8)','s',true);
 const x=lin(0,1,79,306);
 [0,.5,1].forEach(v=>line(x(v),74,x(v),228));
 ['chain','star'].forEach((task,t)=>[1,2].forEach((p,i)=>{
  const yy=90+t*83+35*i, recs=fiber.filter(r=>r.pair_id===task+'_fiber_pair_'+p);
  const hi=recs.filter(r=>r.arm==='high_coverage'), lo=recs.filter(r=>r.arm==='low_coverage');
  assert.deepEqual([hi.length,lo.length,sum(hi.map(r=>r.event)),sum(lo.map(r=>r.event))],[8,8,8,0]);
  const v=hi.map(r=>r.onset/r.budget);
  text(64,yy+5,(t?'Star ':'Chain ')+p,14.5,grey,'end');
  line(x(mean(v)),yy,x(1),yy,'#B7C6E7',2.7);
  line(x(Math.min(...v)),yy,x(Math.max(...v)),yy,blue,5);
  dot(x(mean(v)),yy,6.4,blue,white,1.5);dot(x(1),yy,5.2,white,coral,2.4,'s');
  text(x(mean(v))+11,yy-11,(mean(v)*100).toFixed(1)+'%',13.8,dark,'start',500);
 }));
 ticks(x,250,[0,.5,1],['0%','50%','100%']);
 xlab(191,277,'RMST / step budget');
 ['chain','star'].forEach((task,t)=>{
  const left=355+337*t,L=left+65,R=left+309, X=lin(0,5,L+15,R-15), Y=lin(0,1,220,81);
  title(left,20,t?'c':'b',t?'Held-out star':'Held-out chain');
  const main=rows.filter(r=>r.task===task&&+r.coverage>=.72);
  const rho=spearman(main.map(r=>+r.conditioning),main.map(r=>+r.event_rate));
  assert.equal(rho.toFixed(2),t?'0.91':'0.27');
  text(R+1,20,'ρ = '+rho.toFixed(2).slice(1),16,dark,'end',600);
  key(left+2,50,blue,'C ≈ .76','o',false,14);
  key(left+107,50,mint,'C ≈ .85','d',false,14);
  key(left+213,50,coral,'C ≈ .64','t',true,14);
  ygrid(L,R,Y,[0,.5,1],['0%','50%','100%'],8);
  line(X(2.5),74,X(2.5),230,faint,1.5,'5 5');
  const groups=rows.filter(r=>r.task===task);
  const buckets=[.70,.88,.98,1.02,1.12,1.45];
  assert.equal(groups.length,16);
  for(let r of groups){
   const ratio=+r.conditioning_ratio_to_manifest_threshold;
   const j=buckets.findIndex(b=>Math.abs(b-ratio)<.012);assert(j>=0);
   const k=r.coverage<.72?0:r.coverage<.8?1:2, xpos=X(j)+[0,-11,11][k], ypos=Y(+r.event_rate);
   const c=[coral,blue,mint][k];
   if(k){
    const [a,b]=[Y(+r.wilson95_low),Y(+r.wilson95_high)];
    const shade=k===1?'#91A6E6':'#6AB9B0';
    line(xpos,a,xpos,b,shade,2.3);
    for(let v of [a,b])line(xpos-3,v,xpos+3,v,shade,1.7);
    dot(xpos,ypos,5.5,c,white,1.3,k===1?'o':'d');
   }else{assert.equal(+r.event_rate,0);dot(xpos,ypos,4.3,white,c,1.9,'t')}
  }
  ticks(X,250,[0,1,2,3,4,5],['.70','.88','.98','1.02','1.12','1.45']);
  xlab((L+R)/2,277,'E / cutoff (approx.)');
 });
 ylab(349,150,'Grokking rate');
 finish('conjunction_controls',1014,286,'Matched circuit Gram and held-out conditioning levels. Levels are categorical.');
}
function modular(){
 const rem=data('logo_multiseed/logo_multiseed'), mixes=data('competition_p29/fig11_competition/fig11_competition').summaries;
 const studies=['validation','blind_4753'].map(f=>data('flip_band/flip_band_'+f));
 const mods=Object.assign({},...studies.map(o=>o.per_modulus));
 assert.deepEqual(studies.map(o=>[o.pooled.agreeing_pairs,o.pooled.total_pairs]),[[35,39],[12,13]]);
 title(4,19,'a','Targeted removal');
 text(7,48,'p = 29',15,grey);text(280,48,'E = .029 → .003',15,grey,'end');
 const x=lin(0,.9,65,277),y=lin(2,12,226,79);
 const a=rem.doses.map(d=>[d,...quart(rem.records.filter(r=>r.event&&r.dose===d).map(r=>r.onset/1000))]);
 ygrid(63,279,y,[2,5,8,12],['2k','5k','8k','12k']);
 band(a,x,y);trace(a,x,y);a.forEach(([u,,v])=>dot(x(u),y(v),4.7));
 assert.deepEqual(rem.records.filter(r=>!r.event).map(r=>r.dose),[.9,.9,.9]);
 dot(x(.9),y(12),5.4,white,coral,2.3,'t');
 text(262,101,'3/12 censored',14.5,rust,'end',500);
 ticks(x,249,[0,.3,.6,.9],['0','.3','.6','.9']);
 xlab(171,276,'Removal dose');ylab(15,152,'Onset (steps)');
 title(319,19,'b','Active weight-decay band');text(707,19,'Skew →',14.5,grey,'end');
 rect(324,37,13,12,blue);text(345,49,'≥4/8 grok',14.5,grey);
 line(457,43,482,43,coral,3.3);text(491,49,'Predicted upper limit',14.5,grey);
 const X=(j,k)=>377+69*j+k*15, Y=log(.1,10,210,84);
 const grid=[.1,.3,1,3,10];
 grid.forEach(v=>text(358,Y(v)+5,v===.1?'.1':v===.3?'.3':v,14.5,grey,'end'));
 ylab(321,147,'Weight decay λ');text(341,248,'p',15,grey,'middle',500);
 ['29','41','43','47','53'].forEach((p,j)=>{
  const rows=mods[p].rows;
  assert.deepEqual(rows.map(r=>r.skew),[0,.375,.4375,.5]);
  rows.forEach((r,k)=>{
   for(let v of grid){
    assert(Number.isFinite(r.critical_fraction[v]));
    const active=r.critical_fraction[v]>=.5;
    rect(X(j,k)-6.9,Y(v)-14.1,13.8,28.2,active?'#4966CC':'#ECF0F7');
   }
  });
  const arr=rows.map((r,k)=>[X(j,k),Y(r.pred_upper)]);
  curve(arr,white,6);curve(arr,coral,3.2);
  arr.forEach(([u,v])=>dot(u,v,3.4,coral,white,1.2));
  text(X(j,1.5),248,p,14.8,j>=3?dark:grey,'middle',j>=3?600:400);
 });
 line(572,69,572,250,faint,1.3,'4 5');
 text(467,275,'Validation · 35/39',14.8,grey,'middle',500);text(641,275,'Blind · 12/13',14.8,dark,'middle',600);
 title(735,19,'c','Circuit competition');
 key(739,49,blue,'Sum rule');key(872,49,coral,'Shortcut','s',true);
 const U=lin(0,.5,801,994),V=lin(0,1,225,81);
 ygrid(795,998,V,[0,.5,1],['0%','50%','100%'],7);ylab(746,153,'Probe accuracy');
 for(let layer of [0,1])for(let feature of ['shortcut','true']){
  const isT=feature==='true',c=isT?blue:coral;
  const arr=mixes.map(r=>{
   const v=r['challenge_'+feature+'_acc_mean'],sd=r['challenge_'+feature+'_acc_std'];
   return [r.train_disagreement_fraction,v-sd,v,v+sd]
  });
  if(!layer){band(arr,U,V,isT?ice:peach);continue} trace(arr,U,V,c,3.25,isT?'':'7 5');
  arr.forEach(([u,,v])=>dot(U(u),V(v),isT?5.3:4.25,isT?c:white,isT?white:c,isT?1.3:2,isT?'o':'s'));
 }
 for(let r of mixes)text(U(r.train_disagreement_fraction),V(Math.max(r.challenge_true_acc_mean+r.challenge_true_acc_std,r.train_disagreement_fraction===.125?r.challenge_shortcut_acc_mean+r.challenge_shortcut_acc_std:0))-10,Math.round(r.true_circuit_win_rate*8)+'/8',13.6,dark,'middle',600);
 ticks(U,249,[0,.125,.25,.375,.5],['0','1/8','1/4','3/8','1/2']);
 xlab(896,276,'Disagreement share');
 finish('modular_validation',1014,286,'Modular addition. Last two moduli are blind tests. Labels show sum-rule wins.');
}
teaser();parity();target();conjunction();modular();
async function exportAll(){
 if(svgOnly)return;
 const files=set.map(({name,w,h,ops})=>({file:path.join(outDir,name+'.pdf'),w,h,ops,pt:w===480?238.5:504}));
 execFileSync('swift',['-module-cache-path',path.join(require('node:os').tmpdir(),'cover-swift-cache'),path.join(__dirname,'vector_pdf.swift')],{
  input:JSON.stringify(files),stdio:['pipe','inherit','inherit']
 });
}
exportAll().catch(e=>{console.error(e);process.exitCode=1});
