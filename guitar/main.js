const OPEN=[40,45,50,55,59,64],NOTE=['C','C#','D','D#','E','F','F#','G','G#','A','A#','B'];
const TYPES={'5':[0,7],'':[0,4,7],m:[0,3,7],'7':[0,4,7,10],m7:[0,3,7,10],maj7:[0,4,7,11],sus2:[0,2,7]};
const LEVELS=[['E5','A5','D5','G5','B5'],['Em','Asus2','Am7','E7','Cmaj7'],['E','Am','A','D','C'],['G','F','Bm','B7','C7']];
function chord(name){const m=name.match(/^([A-G]#?)(.*)$/),root=NOTE.indexOf(m[1]);return{name,root,pcs:TYPES[m[2]].map(i=>(root+i)%12)}}
const RANGES=[];for(let a=0;a<5;a++)for(let b=a+1;b<6;b++)RANGES.push([a,b]);
// actions: 0-119 place finger, 120-123 lift, 124-128 barre, 129-140 move hand, 141-155 strum
const NA=156,NI=98,MAXSTEPS=12;
class Guitar{
  constructor(c,fingers){this.c=c;this.n=LEVELS.findIndex(l=>l.includes(c.name))+1;this.pos=1;this.f=[null,null,null,null];this.steps=0;this.over=false;this.ok=false;this.phi=this.score()}
  frets(){const s=[0,0,0,0,0,0];this.f.forEach((p,i)=>{if(!p)return;const top=p.barre?5:p.s;for(let k=p.s;k<=top;k++)s[k]=Math.max(s[k],this.pos+p.o)});return s}
  // fingers that matter: lifting one would change a strummed string
  used([a,b]){const all=this.frets();let n=0;this.f.forEach((p,i)=>{if(!p)return;this.f[i]=null;const without=this.frets();this.f[i]=p;for(let k=a;k<=b;k++)if(without[k]!==all[k]){n++;break}});return n}
  midi(){return this.frets().map((f,i)=>OPEN[i]+f)}
  check([a,b],m){const seen=new Set();for(let i=a;i<=b;i++){const pc=m[i]%12;if(!this.c.pcs.includes(pc))return null;seen.add(pc)}
    let low=a;for(let i=a+1;i<=b;i++)if(m[i]<m[low])low=i;return{got:seen.size/this.c.pcs.length,root:m[low]%12===this.c.root}}
  score(){const m=this.midi();let best=0;for(const r of RANGES){const x=this.check(r,m);if(x)best=Math.max(best,x.got+(x.root?.4:0)+.6*this.used(r)/this.n)}return best}
  fits(i,s,o,barre){if(i>=this.n)return false;const p=this.f[i];if(p&&p.s===s&&p.o===o&&!!p.barre===barre)return false;
    return this.f.every((q,j)=>!q||j===i||((j<i?q.o<=o:q.o>=o)&&!(q.s===s&&q.o===o)))}
  legal(){const L=[];
    for(let i=0;i<this.n;i++)for(let s=0;s<6;s++)for(let o=0;o<5;o++)if(this.fits(i,s,o,false))L.push(i*30+s*5+o);
    for(let i=0;i<this.n;i++)if(this.f[i])L.push(120+i);
    if(this.n===4)for(let o=0;o<5;o++)if(this.fits(0,0,o,true))L.push(124+o);
    for(let p=1;p<=12;p++)if(p!==this.pos)L.push(129+p-1);
    for(let r=0;r<15;r++)L.push(141+r);return L}
  step(a){this.steps++;let r=-.05;
    if(a>=141){const x=this.check(RANGES[a-141],this.midi());this.ok=!!x&&x.got===1&&x.root&&this.used(RANGES[a-141])===this.n;this.over=true;this.strum=RANGES[a-141];return this.ok?10:-3}
    if(a<120)this.f[a/30|0]={s:(a%30)/5|0,o:a%5};else if(a<124)this.f[a-120]=null;else if(a<129)this.f[0]={s:0,o:a-124,barre:true};else this.pos=a-128;
    const phi=this.score();r+=3*(phi-this.phi);this.phi=phi;if(this.steps>=MAXSTEPS)this.over=true;return r}
  state(){const x=new Float32Array(NI),fr=this.frets(),m=this.midi();let k=0;
    this.f.forEach((p,i)=>{if(p){x[k]=p.s/5;x[k+1]=p.o/4;x[k+2]=1;if(i===0&&p.barre)x[12]=1}k+=3});k=13;
    const sounding=new Set(m.map(v=>v%12));
    for(let n=0;n<6;n++){const pc=this.c.pcs[n];if(pc!==undefined){const a=pc/12*6.2832;x[k]=Math.sin(a);x[k+1]=Math.cos(a);x[k+2]=1;x[k+3]=sounding.has(pc)?1:0}k+=4}
    // k = 37: signed distance from each finger to the nearest place for each note
    this.f.forEach(p=>{const s0=p?p.s:0,o0=p?p.o:0;for(let n=0;n<6;n++){const pc=this.c.pcs[n];if(pc!==undefined){let bd=99,ds=0,df=0;
      for(let s=0;s<6;s++)for(let o=0;o<5;o++)if((OPEN[s]+this.pos+o)%12===pc){const d=Math.abs(s-s0)+Math.abs(o-o0);if(d<bd){bd=d;ds=s-s0;df=o-o0}}
      x[k]=ds/5;x[k+1]=df/5}k+=2}});
    for(let s=0;s<6;s++){x[k++]=this.c.pcs.includes(m[s]%12)?1:0;x[k++]=m[s]%12===this.c.root?1:0}
    x[k]=this.pos/12;return x}
}
class Net{
  constructor(h,w){this.H=h;const H=h;this.o1=NI*H;this.o2=this.o1+H;this.o3=this.o2+H*H;this.o4=this.o3+H;this.o5=this.o4+H*NA;this.size=this.o5+NA;
    this.w=new Float32Array(this.size);if(w)this.w.set(w);else{const init=(a,b,n)=>{for(let i=a;i<b;i++)this.w[i]=(Math.random()*2-1)*Math.sqrt(3/n)};init(0,this.o1,40);init(this.o2,this.o3,H/2);init(this.o4,this.o5,H*2)}
    this.a=new Float32Array(H);this.b=new Float32Array(H);this.g=new Float32Array(this.size);this.m=new Float32Array(this.size);this.v=new Float32Array(this.size);this.t=0}
  hidden(x){const{w,a,b,H,o1,o2,o3}=this;for(let j=0;j<H;j++){a[j]=w[o1+j];b[j]=w[o3+j]}
    for(let i=0;i<NI;i++){const v=x[i];if(v)for(let j=0,o=i*H;j<H;j++)a[j]+=v*w[o+j]}
    for(let i=0;i<H;i++){if(a[i]<=0){a[i]=0;continue}const v=a[i];for(let j=0,o=o2+i*H;j<H;j++)b[j]+=v*w[o+j]}
    for(let j=0;j<H;j++)if(b[j]<0)b[j]=0}
  q(k){const{w,b,H,o4,o5}=this;let z=w[o5+k];for(let j=0,o=o4+k*H;j<H;j++)z+=w[o+j]*b[j];return z}
  best(x,legal){this.hidden(x);let bk=legal[0],bv=-1e9;for(const k of legal){const v=this.q(k);if(v>bv){bv=v;bk=k}}return[bk,bv]}
  backward(x,k,err){const{w,g,a,b,H,o1,o2,o3,o4,o5}=this;g[o5+k]+=err;
    const db=this.db||(this.db=new Float32Array(H)),da=this.da||(this.da=new Float32Array(H));
    for(let j=0,o=o4+k*H;j<H;j++){g[o+j]+=err*b[j];db[j]=b[j]>0?err*w[o+j]:0;g[o3+j]+=db[j]}
    for(let i=0;i<H;i++){if(!a[i]){da[i]=0;continue}let s=0;const v=a[i];for(let j=0,o=o2+i*H;j<H;j++){g[o+j]+=v*db[j];s+=w[o+j]*db[j]}da[i]=s;g[o1+i]+=s}
    for(let i=0;i<NI;i++){const v=x[i];if(v)for(let j=0,o=i*H;j<H;j++)g[o+j]+=v*da[j]}}
  adam(lr){const{w,g,m,v}=this;this.t++;const c=lr*Math.sqrt(1-Math.pow(.999,this.t))/(1-Math.pow(.9,this.t));
    for(let i=0;i<this.size;i++){const d=g[i];m[i]=.9*m[i]+.1*d;v[i]=.999*v[i]+.001*d*d;w[i]-=c*m[i]/(Math.sqrt(v[i])+1e-8);g[i]=0}}
}
const rand=a=>a[Math.random()*a.length|0];
function explore(legal){const r=Math.random(),pick=legal.filter(a=>r<.65?a<129:r<.8?a>=129&&a<141:a>=141);return rand(pick.length?pick:legal)}
class Agent{
  constructor(H,w){this.net=new Net(H,w);this.target=new Net(H,this.net.w);this.mem=[];this.good=[];this.p=0;this.gp=0;this.level=0;this.mastered=new Set();this.tries={};this.episodes=0;this.n=0;this.ep=[];this.begin()}
  pool(){return LEVELS.slice(0,this.level+1).flat()}
  begin(){const all=this.pool(),todo=all.filter(c=>!this.mastered.has(c));const name=todo.length&&Math.random()<.8?rand(todo):rand(all);this.env=new Guitar(chord(name),this.level+1);this.ep=[]}
  eps(){const t=this.tries[this.env.c.name]||0;return this.mastered.has(this.env.c.name)?.05:Math.max(.1,1-t/150)}
  learn(){const e=this.env,s=e.state(),legal=e.legal();const a=Math.random()<this.eps()?explore(legal):this.net.best(s,legal)[0];const r=e.step(a);
    const t={s,a,r,s2:e.over&&a>=141?null:e.state(),l2:e.over&&a>=141?null:e.legal()};this.ep.push(t);
    if(this.mem.length<20000)this.mem.push(t);else this.mem[this.p++%20000]=t;
    if(++this.n%4===0&&this.mem.length>200)this.train(32);
    if(e.over){const name=e.c.name;this.tries[name]=(this.tries[name]||0)+1;this.episodes++;
      if(e.ok)for(const q of this.ep){if(this.good.length<3000)this.good.push(q);else this.good[this.gp++%3000]=q}
      if(this.episodes%20===0)this.exam();return true}
    return false}
  solve(name,fingers){const e=new Guitar(chord(name),fingers),log=[];while(!e.over){const a=this.net.best(e.state(),e.legal())[0];e.step(a);log.push(a)}return{ok:e.ok,log,env:e}}
  exam(){for(const c of this.pool()){if(this.solve(c,this.level+1).ok)this.mastered.add(c);else this.mastered.delete(c)}
    if(this.level<3&&this.pool().every(c=>this.mastered.has(c))){this.level++;this.begin()}else this.begin()}
  train(n){for(let i=0;i<n;i++){const t=this.good.length&&i<n/4?rand(this.good):rand(this.mem);let y=t.r;
      if(t.s2){const a2=this.net.best(t.s2,t.l2)[0];this.target.hidden(t.s2);y+=.9*this.target.q(a2)}
      this.net.hidden(t.s);const err=this.net.q(t.a)-y;this.net.backward(t.s,t.a,Math.max(-2,Math.min(2,err))/n)}
    this.net.adam(.001);if(this.net.t%200===0)this.target.w.set(this.net.w)}
}
const H=128;
const $=id=>document.getElementById(id),css=n=>getComputedStyle(document.documentElement).getPropertyValue(n).trim();
let agent,running,wins,hist,demo=null,turn=0,acc=0,prev=0,audio=null,sound=false,charted=0;
const SPEEDS=[20,100,500,0],NAMES=['slow','normal','fast','turbo'];
function fit(cv,h){const w=cv.clientWidth,r=devicePixelRatio||1;if(cv.width!==Math.round(w*r)){cv.width=w*r;cv.height=h*r;cv.style.height=h+'px'}const c=cv.getContext('2d');c.setTransform(r,0,0,r,0,0);c.clearRect(0,0,w,h);return[c,w]}
function neck(e){const[c,W]=fit($('neck'),190),L=34,n=8,first=Math.max(1,Math.min(e.pos-1,9)),fw=(W-L-4)/n,Y=s=>22+(5-s)*28,X=f=>L+(f-first+.5)*fw;
  c.fillStyle=css('--wood');c.fillRect(L,8,fw*n,168);
  c.fillStyle=css('--c');c.globalAlpha=.14;c.fillRect(L+(e.pos-first)*fw,8,fw*5,168);c.globalAlpha=1;
  c.strokeStyle=css('--mute');c.font='11px system-ui';c.textAlign='center';
  for(let i=0;i<=n;i++){c.lineWidth=i===0&&first===1?5:1;c.beginPath();c.moveTo(L+i*fw,8);c.lineTo(L+i*fw,176);c.stroke()}
  for(let i=0;i<n;i++){c.fillStyle=css('--mute');c.fillText(first+i,L+(i+.5)*fw,188)}
  const m=e.midi(),rang=e.strum;
  for(let s=0;s<6;s++){const hit=rang&&s>=rang[0]&&s<=rang[1];c.lineWidth=hit?3:2.4-s*.3;c.strokeStyle=hit?css(e.ok?'--ok':'--bad'):css('--mute');c.beginPath();c.moveTo(L,Y(s));c.lineTo(W-4,Y(s));c.stroke();
    c.fillStyle=css('--ink');c.fillText(NOTE[m[s]%12],14,Y(s)+4)}
  e.f.forEach((p,i)=>{if(!p)return;const x=X(e.pos+p.o);c.fillStyle=css('--c');if(p.barre){c.beginPath();c.roundRect(x-8,Y(5)-8,16,Y(p.s)-Y(5)+16,8);c.fill()}
    c.beginPath();c.arc(x,Y(p.s),10,0,7);c.fill();c.fillStyle='#fff';c.font='600 12px system-ui';c.fillText(i+1,x,Y(p.s)+4)})}
function ring(e){if(!sound||!audio||!e.strum)return;const m=e.midi(),sr=audio.sampleRate;for(let s=e.strum[0];s<=e.strum[1];s++){const f=440*Math.pow(2,(m[s]-69)/12),P=Math.round(sr/f),buf=audio.createBuffer(1,sr*1.4,sr),d=buf.getChannelData(0);
  for(let i=0;i<d.length;i++)d[i]=i<P?Math.random()*2-1:.498*(d[i-P]+d[Math.max(0,i-P-1)]);const src=audio.createBufferSource(),g=audio.createGain();g.gain.value=.18;src.buffer=buf;src.connect(g).connect(audio.destination);src.start(audio.currentTime+(s-e.strum[0])*.035)}}
function chords(){$('chords').innerHTML=LEVELS.map((L,l)=>`<div class="row"><b>${l+1} finger${l?'s':''}</b>`+L.map(n=>`<button class="chord ${agent.mastered.has(n)?'done':''}" data-c="${n}" ${l>agent.level?'disabled':''}>${n}${agent.mastered.has(n)?' ✓':''}</button>`).join('')+'</div>').join('')}
let key='';function refresh(){const k=agent.level+[...agent.mastered].sort().join();if(k!==key){key=k;chords()}}
const STR=['low E','A','D','G','B','high E'];
function words(a,e){if(a>=141){const[x,y]=RANGES[a-141];return`Strum from ${STR[x]} to ${STR[y]}`}
  if(a>=129)return`Slide the hand to fret ${a-128}`;if(a>=124)return`Barre finger 1 across fret ${e.pos+a-124}`;if(a>=120)return`Lift finger ${a-119}`;
  const f=e.pos+a%5;return`Finger ${(a/30|0)+1} to ${STR[(a%30)/5|0]} string, fret ${f}`}
function play(name,asked){demo={level:agent.level,name,asked,env:new Guitar(chord(name),agent.level+1),wait:900,result:''};$('say').textContent=name;$('think').textContent=''}
function nextDemo(){const all=agent.pool(),todo=all.filter(n=>!agent.mastered.has(n)),list=todo.length?todo:all;play(list[turn++%list.length])}
function move(){const e=demo.env,net=agent.net;net.hidden(e.state());
  const top=e.legal().map(a=>[a,net.q(a)]).sort((x,y)=>y[1]-x[1]).slice(0,3),a=top[0][0],text=words(a,e);
  $('think').innerHTML=top.map(([k,v],i)=>`<p>${i?'':'<b>→ </b>'}${words(k,e)} <b>${v.toFixed(1)}</b></p>`).join('');
  e.step(a);let why='';
  if(a>=141){why=e.ok?' ✓':' ✗';ring(e)}
  else if(e.over)why=' ✗';
  $('say').textContent=`Move ${e.steps}: ${text}.${why}`;demo.wait=e.over?2800:1100}
function status(){const e=demo.env,on=new Set(e.midi().map(v=>v%12));
  $('goal').innerHTML=`<b>Goal: ${demo.name}</b>, ${e.n} finger${e.n>1?'s':''}: `+e.c.pcs.map(p=>NOTE[p]+(on.has(p)?' ✓':' ○')).join(' · ');
  const L=LEVELS[agent.level],got=L.filter(n=>agent.mastered.has(n)).length;
  $('level').textContent=agent.mastered.size===20?'All 20 chords mastered.':agent.level<3?`Level ${agent.level+1}: ${got} of 5 mastered`:`Final level: ${got} of 5 mastered`}
$('chords').onclick=ev=>{const b=ev.target.closest('[data-c]');if(!b)return;play(b.dataset.c,true);$('neck').scrollIntoView({block:'center',behavior:'smooth'})};
function start(trained){agent=new Agent(H,trained?new Float32Array(Uint8Array.from(atob(PRETRAINED),c=>c.charCodeAt(0)).buffer):undefined);
  if(trained){agent.level=3;LEVELS.flat().forEach(n=>{if(agent.solve(n,4).ok)agent.mastered.add(n);agent.tries[n]=999});agent.begin()}
  running=!trained;wins=[];hist=[];key='';turn=0;$('run').textContent=running?'Pause learning':'Resume learning';refresh();nextDemo();chart()}
$('fresh').onclick=()=>start(false);$('pre').onclick=()=>start(true);
$('run').onclick=()=>{running=!running;$('run').textContent=running?'Pause learning':'Resume learning'};
$('snd').onclick=()=>{sound=!sound;audio=audio||new AudioContext();audio.resume();$('snd').textContent=sound?'Sound on':'Sound off';$('snd').setAttribute('aria-pressed',sound)};
function one(){const e=agent.env;if(agent.learn()){wins.push(e.ok?1:0);if(wins.length>100)wins.shift();if(agent.episodes%50===0){hist.push(100*wins.reduce((a,b)=>a+b)/wins.length);if(hist.length>600)hist=hist.filter((_,i)=>i%2)}}}
function chart(){const[c,W]=fit($('chart'),130),Y=v=>112-v;c.font='11px system-ui';c.fillStyle=css('--mute');c.strokeStyle=css('--line');
  for(const v of[0,50,100]){c.beginPath();c.moveTo(34,Y(v));c.lineTo(W,Y(v));c.stroke();c.fillText(v+'%',0,Y(v)+4)}
  c.strokeStyle=css('--c');c.lineWidth=2;c.beginPath();hist.forEach((v,i)=>c.lineTo(34+(W-36)*i/Math.max(1,hist.length-1),Y(v)));c.stroke();
  if(hist.length)c.fillText('over time →',34,126)}
function frame(now){const dt=Math.min(100,now-prev);prev=now;$('spv').textContent=NAMES[$('speed').value];
  // practice runs in the background; the neck shows one attempt at a watchable pace
  if(running){const sp=SPEEDS[$('speed').value],t0=performance.now();
    if(sp){acc+=dt*sp/1000;while(acc>=1&&performance.now()-t0<12){acc--;one()}acc=Math.min(acc,1)}else while(performance.now()-t0<12)one()}
  refresh();if(demo.level!==agent.level&&!demo.asked)nextDemo();
  demo.wait-=dt;if(demo.wait<=0){if(demo.env.over)nextDemo();else move()}
  neck(demo.env);status();
  if(now-charted>500){charted=now;chart();$('stats').textContent=`${agent.episodes.toLocaleString()} practice tries · ${agent.mastered.size} of 20 chords mastered`}
  requestAnimationFrame(frame)}
start(false);requestAnimationFrame(frame);
