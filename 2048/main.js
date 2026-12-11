const TUPLES=[[0,1,2,3],[4,5,6,7],[0,1,4,5],[1,2,5,6],[5,6,9,10],[0,1,2,4],[0,1,5,6],[0,1,2,5]];
// every group is also read on the rotated and mirrored board
const SYM=TUPLES.map(t=>Array.from({length:8},(_,s)=>t.map(p=>{let r=p>>2,c=p&3;if(s&4)c=3-c;for(let q=0;q<(s&3);q++)[r,c]=[c,3-r];return r*4+c})));
const NF=TUPLES.length*8,F=new Int32Array(NF);
function feats(b){let n=0;for(let t=0;t<SYM.length;t++)for(let s=0;s<8;s++){const c=SYM[t][s];F[n++]=t<<16|b[c[0]]|b[c[1]]<<4|b[c[2]]<<8|b[c[3]]<<12}}
let W=new Float32Array(TUPLES.length<<16);
const value=b=>{feats(b);let v=0;for(let i=0;i<NF;i++)v+=W[F[i]];return v};
function learn(b,error){feats(b);const d=.1*error/NF;for(let i=0;i<NF;i++)W[F[i]]+=d}
const LINES=[0,1,2,3].map(d=>[0,1,2,3].map(i=>[0,1,2,3].map(k=>d===0?k*4+i:d===1?i*4+3-k:d===2?(3-k)*4+i:i*4+k)));
// 0 up, 1 right, 2 down, 3 left
function move(b,d){const o=new Uint8Array(16);let reward=0,changed=false;
  for(const idx of LINES[d]){let n=0,last=0;for(const p of idx){const v=b[p];if(!v)continue;if(v===last&&v<15){o[idx[n-1]]++;reward+=1<<(v+1);last=0}else{o[idx[n++]]=v;last=v}}for(const p of idx)if(o[p]!==b[p])changed=true}
  return changed?{board:o,reward}:null}
function spawn(b){const e=[];for(let i=0;i<16;i++)if(!b[i])e.push(i);if(e.length)b[e[Math.random()*e.length|0]]=Math.random()<.9?1:2}
const fresh=()=>{const b=new Uint8Array(16);spawn(b);spawn(b);return{b,score:0,prev:null,over:false}};
const options=b=>[0,1,2,3].map(d=>{const m=move(b,d);if(m)m.v=m.reward+value(m.board);return m});
const pick=o=>o.reduce((best,m,d)=>m&&(best<0||m.v>o[best].v)?d:best,-1);

let games,recent,history,training,mine=false,shown=fresh(),practice=fresh(),speed=1,acc=0,prevT=0,pause=0,number=1,trained=false,charted=0;
// one move of background practice
function practise(){const g=practice,o=options(g.b),d=pick(o);
  if(g.prev)learn(g.prev,(d<0?0:o[d].v)-value(g.prev));
  if(d<0){games++;recent.push([g.score,Math.max(...g.b)]);if(recent.length>100)recent.shift();
    if(games%100===0){history.push(recent.reduce((a,r)=>a+r[0],0)/recent.length);if(history.length>400)history=history.filter((_,i)=>i%2)}practice=fresh();return}
  g.prev=o[d].board;g.score+=o[d].reward;g.b=o[d].board.slice();spawn(g.b)}
function play(d){const m=move(shown.b,d);if(!m)return;const list=slides(shown.b,d);shown.score+=m.reward;shown.b=m.board.slice();spawn(shown.b);
  // very fast playback skips the animation
  const gap=mine?200:1000/(4*speed);anim=gap<60?null:{list,start:performance.now(),dur:Math.min(240,gap*.95),merged:new Set(list.filter(x=>x.merge).map(x=>x.to)),born:shown.b.findIndex((v,i)=>v&&!m.board[i])};shown.over=pick(options(shown.b))<0}
function start(load){trained=load;W=new Float32Array(TUPLES.length<<16);
  if(load){const q=new Int16Array(Uint8Array.from(atob(BRAIN),c=>c.charCodeAt(0)).buffer);for(let i=0;i<q.length;i++)W[i]=q[i]/1.834681}
  games=0;recent=[];history=[];practice=fresh();shown=fresh();anim=null;listed=null;number=1;pause=0;training=!load;$run();chart()}
const $=id=>document.getElementById(id),$run=()=>$('run').textContent=training?'Pause training':'Resume training';
const COLORS=['#cdc1b4','#eee4da','#ede0c8','#f2b179','#f59563','#f67c5f','#f65e3b','#edcf72','#edcc61','#edc850','#edc53f','#edc22e','#3c3a32','#3c3a32','#3c3a32','#3c3a32'];
// where every tile goes in a move, so it can be animated
function slides(b,d){const out=[];for(const idx of LINES[d]){let n=0,last=0;for(const p of idx){const v=b[p];if(!v)continue;if(v===last&&v<15){out.push({from:p,to:idx[n-1],v,merge:true});last=0}else{out.push({from:p,to:idx[n++],v});last=v}}}return out}
let anim=null,best=0;
const ease=t=>1-Math.pow(1-t,3),XY=i=>[12+(i%4)*117,12+(i>>2)*117];
function tile(c,v,x,y,k=1){const n=1<<v;c.save();c.translate(x+52.5,y+52.5);c.scale(k,k);
  c.shadowColor=v>=7?'rgba(243,208,80,.75)':'rgba(90,70,50,.28)';c.shadowBlur=v>=7?10+(v-7)*5:6;c.shadowOffsetY=v>=7?0:4;
  c.fillStyle=COLORS[v];c.beginPath();c.roundRect(-52.5,-52.5,105,105,12);c.fill();c.shadowColor='transparent';
  const g=c.createLinearGradient(0,-52,0,52);g.addColorStop(0,'rgba(255,255,255,.22)');g.addColorStop(.5,'rgba(255,255,255,0)');g.addColorStop(1,'rgba(0,0,0,.07)');c.fillStyle=g;c.fill();
  c.fillStyle=v<3?'#776e65':'#f9f6f2';c.font=`800 ${n<100?54:n<1000?45:n<10000?36:30}px system-ui,sans-serif`;c.textAlign='center';c.textBaseline='middle';c.fillText(n,0,3);c.restore()}
function draw(){const cv=$('board'),c=cv.getContext('2d');c.setTransform(2,0,0,2,0,0);c.fillStyle='#bbada0';c.beginPath();c.roundRect(0,0,480,480,16);c.fill();
  c.fillStyle='#cdc1b4';for(let i=0;i<16;i++){const[x,y]=XY(i);c.beginPath();c.roundRect(x,y,105,105,12);c.fill()}
  const t=anim?(performance.now()-anim.start)/anim.dur:1;
  if(t<.55){const p=ease(t/.55);for(const m of anim.list){const[a,b]=XY(m.from),[x,y]=XY(m.to);tile(c,m.v,a+(x-a)*p,b+(y-b)*p)}}
  else{const p=Math.min(1,(t-.55)/.45);shown.b.forEach((v,i)=>{if(!v)return;let k=1;if(anim&&p<1){if(anim.merged.has(i))k=1+.18*Math.sin(p*Math.PI);if(i===anim.born)k=.3+.7*ease(p)}tile(c,v,...XY(i),k)});
    // points just scored float up from the merged tiles
    if(anim&&p<1){c.globalAlpha=1-p;c.fillStyle='#fff';c.font='800 26px system-ui';c.textAlign='center';for(const i of anim.merged){const[x,y]=XY(i);c.fillText('+'+(1<<shown.b[i]),x+52,y+16-p*26)}c.globalAlpha=1}}
  if(shown.over&&t>=1){c.fillStyle='rgba(238,228,218,.72)';c.beginPath();c.roundRect(0,0,480,480,16);c.fill();c.fillStyle='#776e65';c.font='800 48px system-ui';c.textAlign='center';c.textBaseline='middle';c.fillText('Game over',240,240)}}
function moves(){const o=shown.over?[0,0,0,0]:options(shown.b),d=shown.over?-1:pick(o);
  $('moves').innerHTML=['↑','→','↓','←'].map((a,i)=>`<div class="${i===d?'best':''}">${a}<br>${o[i]?Math.round(o[i].v).toLocaleString():'–'}</div>`).join('')}
function chart(){const cv=$('chart'),W2=cv.clientWidth,r=devicePixelRatio||1;cv.width=W2*r;cv.height=120*r;const c=cv.getContext('2d');c.scale(r,r);
  const css=getComputedStyle(document.documentElement),top=Math.max(5000,...history),Y=v=>104-98*v/top;c.font='11px system-ui';c.fillStyle=css.getPropertyValue('--mute');c.strokeStyle=css.getPropertyValue('--line');
  for(const v of[0,top/2,top]){c.beginPath();c.moveTo(44,Y(v));c.lineTo(W2,Y(v));c.stroke();c.fillText(Math.round(v).toLocaleString(),0,Y(v)+4)}
  c.strokeStyle=css.getPropertyValue('--c');c.lineWidth=2;c.beginPath();history.forEach((v,i)=>c.lineTo(44+(W2-46)*i/Math.max(1,history.length-1),Y(v)));c.stroke()}
$('run').onclick=()=>{training=!training;$run()};
$('speed').onclick=()=>{speed={1:3,3:10,10:1}[speed];$('speed').textContent=`Speed ${speed}×`};
$('fresh').onclick=()=>start(false);$('pre').onclick=()=>start(true);
$('me').onclick=()=>{mine=!mine;$('me').setAttribute('aria-pressed',mine);shown=fresh();anim=null;pause=0};
addEventListener('keydown',e=>{const d={arrowup:0,arrowright:1,arrowdown:2,arrowleft:3,w:0,d:1,s:2,a:3}[e.key.toLowerCase()];if(d!==undefined&&mine){e.preventDefault();play(d)}});
let listed=null,sx,sy;$('board').onpointerdown=e=>{sx=e.clientX;sy=e.clientY};
$('board').onpointerup=e=>{if(!mine)return;if(shown.over){shown=fresh();anim=null;return}const x=e.clientX-sx,y=e.clientY-sy;if(Math.hypot(x,y)>25)play(Math.abs(x)>Math.abs(y)?(x>0?1:3):(y>0?2:0))};
function frame(now){const dt=Math.min(50,now-prevT);prevT=now;
  if(training){const t0=performance.now();while(performance.now()-t0<7)practise()}
  if(!mine){acc+=dt*4*speed/1000;while(acc>=1){acc--;
      if(pause>0){if(--pause===0){shown=fresh();anim=null;number=games+1}continue}
      const d=pick(options(shown.b));if(d<0){shown.over=true;pause=10*speed}else play(d)}}
  draw();if(shown.b!==listed){listed=shown.b;moves()}
  $('state').textContent=mine?'Your game':trained?'Trained brain':`Game ${number}`;
  best=Math.max(best,shown.score);$('score').textContent=shown.score.toLocaleString();$('best').textContent=best.toLocaleString();
  if(now-charted>500){charted=now;chart();const pc=t=>recent.length?Math.round(100*recent.filter(r=>r[1]>=t).length/recent.length):0;
    $('stats').textContent=`${games.toLocaleString()} practice games · reach 512: ${pc(9)}% · 1024: ${pc(10)}% · 2048: ${pc(11)}%`}
  requestAnimationFrame(frame)}
start(false);requestAnimationFrame(frame);
