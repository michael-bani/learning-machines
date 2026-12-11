const N=16,DX=[0,1,0,-1],DY=[-1,0,1,0],NI=17,NH=256,NO=3;
function rng(seed){return()=>{seed=seed+0x6D2B79F5|0;let t=Math.imul(seed^seed>>>15,1|seed);t=t+Math.imul(t^t>>>7,61|t)^t;return((t^t>>>14)>>>0)/4294967296}}
class Game{
  constructor(seed){this.r=seed===undefined?Math.random:rng(seed);this.reset()}
  reset(){this.body=[[8,8],[7,8],[6,8]];this.dir=1;this.score=0;this.idle=0;this.over=false;this.food=null;this.place()}
  hit(x,y,tail){if(x<0||y<0||x>=N||y>=N)return true;const n=this.body.length-(tail?1:0);for(let i=0;i<n;i++)if(this.body[i][0]===x&&this.body[i][1]===y)return true;return false}
  place(){if(this.body.length>=N*N){this.over=true;return}let x,y;do{x=this.r()*N|0;y=this.r()*N|0}while(this.hit(x,y));this.food=[x,y]}
  // free squares in a straight line, up to the first wall or body piece
  ray(k){let[x,y]=this.body[0],n=0;while(!this.hit(x+=DX[k],y+=DY[k],true))n++;return n/(N-1)}
  // share of the open board still reachable after moving that way (flood fill)
  room(k){const[hx,hy]=this.body[0],seen=new Uint8Array(N*N);for(let i=0;i<this.body.length-1;i++)seen[this.body[i][1]*N+this.body[i][0]]=1;
    const stack=[];let n=0;const add=(x,y)=>{if(x>=0&&y>=0&&x<N&&y<N&&!seen[y*N+x]){seen[y*N+x]=1;stack.push(y*N+x)}};add(hx+DX[k],hy+DY[k]);
    while(stack.length){const c=stack.pop(),x=c%N,y=c/N|0;n++;add(x+1,y);add(x-1,y);add(x,y+1);add(x,y-1)}
    return n/Math.max(1,N*N-this.body.length+1)}
  state(){const[x,y]=this.body[0],d=this.dir,f=this.food;
    const danger=t=>{const k=(d+t)%4;return this.hit(x+DX[k],y+DY[k],true)?1:0};
    return Float32Array.of(danger(0),danger(1),danger(3),d===0,d===1,d===2,d===3,f[1]<y,f[1]>y,f[0]<x,f[0]>x,
      ...[0,1,3].map(t=>this.ray((d+t)%4)),...[0,1,3].map(t=>this.room((d+t)%4)))}
  // action: 0 straight, 1 right, 2 left
  step(a){this.dir=(this.dir+[0,1,3][a])%4;
    const x=this.body[0][0]+DX[this.dir],y=this.body[0][1]+DY[this.dir];
    const eat=x===this.food[0]&&y===this.food[1];
    if(this.hit(x,y,!eat)){this.over=true;return'die'}
    this.body.unshift([x,y]);
    if(eat){this.score++;this.idle=0;this.place();return'eat'}
    this.body.pop();
    if(++this.idle>N*N*2){this.over=true;return'stall'}
    return'move'}
}
class Net{
  constructor(w){this.size=NI*NH+NH+NH*NO+NO;this.w=new Float32Array(this.size);
    this.b1=NI*NH;this.w2=this.b1+NH;this.b2=this.w2+NH*NO;
    if(w)this.w.set(w);else{for(let i=0;i<this.b1;i++)this.w[i]=(Math.random()*2-1)/Math.sqrt(NI);for(let i=this.w2;i<this.b2;i++)this.w[i]=(Math.random()*2-1)/Math.sqrt(NH)}
    this.h=new Float32Array(NH);this.q=new Float32Array(NO);this.g=new Float32Array(this.size);this.m=new Float32Array(this.size);this.v=new Float32Array(this.size);this.t=0}
  forward(s){const{w,h,q,b1,w2,b2}=this;
    for(let j=0;j<NH;j++)h[j]=w[b1+j];
    for(let i=0;i<NI;i++)if(s[i])for(let j=0,o=i*NH;j<NH;j++)h[j]+=s[i]*w[o+j];
    for(let j=0;j<NH;j++)if(h[j]<0)h[j]=0;
    for(let k=0;k<NO;k++){let z=w[b2+k];for(let j=0,o=w2+k*NH;j<NH;j++)z+=w[o+j]*h[j];q[k]=z}
    return q}
  // backpropagation for one output
  backward(s,a,err){const{w,g,h,b1,w2,b2}=this,o=w2+a*NH;g[b2+a]+=err;
    for(let j=0;j<NH;j++){if(!h[j])continue;g[o+j]+=err*h[j];const d=err*w[o+j];g[b1+j]+=d;for(let i=0;i<NI;i++)if(s[i])g[i*NH+j]+=d*s[i]}}
  adam(lr){const{w,g,m,v}=this;this.t++;const c=lr*Math.sqrt(1-Math.pow(.999,this.t))/(1-Math.pow(.9,this.t));
    for(let i=0;i<this.size;i++){m[i]=.9*m[i]+.1*g[i];v[i]=.999*v[i]+.001*g[i]*g[i];w[i]-=c*m[i]/(Math.sqrt(v[i])+1e-8);g[i]=0}}
}
const best=q=>q[0]>=q[1]&&q[0]>=q[2]?0:q[1]>=q[2]?1:2;
class Agent{
  constructor(w){this.net=new Net(w);this.target=new Net(this.net.w);this.mem=[];this.pos=0;this.steps=0;this.games=0;this.trained=!!w;this.rewards={eat:10,die:-10,stall:-10,move:0}}
  eps(){return this.trained?.002:Math.max(.002,.4*(1-this.games/80))}
  act(s){const q=this.net.forward(s);this.lastQ=Array.from(q);this.random=Math.random()<this.eps();return this.random?Math.random()*3|0:best(q)}
  learn(game){const s=game.state(),a=this.act(s),res=game.step(a);
    const t={s,a,r:this.rewards[res],s2:res==='die'?null:game.state()};
    if(this.mem.length<50000)this.mem.push(t);else this.mem[this.pos=(this.pos+1)%50000]=t;
    if(this.mem.length>=500&&++this.steps%2===0)this.train(64);
    if(game.over)this.games++;
    return{s,a,res}}
  train(n){for(let b=0;b<n;b++){const e=this.mem[Math.random()*this.mem.length|0];let y=e.r;
      if(e.s2){const q=this.target.forward(e.s2);y+=.9*Math.max(q[0],q[1],q[2])}
      const err=this.net.forward(e.s)[e.a]-y;this.net.backward(e.s,e.a,Math.max(-5,Math.min(5,err))/n)}
    this.net.adam(.001);if(this.net.t%250===0)this.target.w.set(this.net.w)}
}
const decode=b=>new Float32Array(Uint8Array.from(atob(b),c=>c.charCodeAt(0)).buffer);
const $=id=>document.getElementById(id),css=n=>getComputedStyle(document.documentElement).getPropertyValue(n).trim();
function draw(cv,g){const c=cv.getContext('2d'),u=cv.width/N,mid=([x,y])=>[(x+.5)*u,(y+.5)*u];
  for(let y=0;y<N;y++)for(let x=0;x<N;x++){c.fillStyle=(x+y)%2?'#a9d45a':'#b2da65';c.fillRect(x*u,y*u,u,u)}
  // apple
  const[fx,fy]=mid(g.food);c.fillStyle='#e5484d';c.beginPath();c.arc(fx,fy+u*.05,u*.4,0,7);c.fill();
  c.fillStyle='#ffffff80';c.beginPath();c.arc(fx-u*.14,fy-u*.07,u*.1,0,7);c.fill();
  c.fillStyle='#2f7d32';c.beginPath();c.ellipse(fx+u*.14,fy-u*.38,u*.17,u*.09,-.6,0,7);c.fill();
  // body: one rounded line that gets thinner and darker towards the tail
  const n=g.body.length;c.lineCap='round';c.lineJoin='round';
  for(let i=n-1;i>0;i--){const t=i/n;c.strokeStyle=`hsl(${215+t*12} 75% ${58-t*18}%)`;c.lineWidth=u*(.82-t*.3);c.beginPath();c.moveTo(...mid(g.body[i]));c.lineTo(...mid(g.body[i-1]));c.stroke()}
  // head with eyes looking where it is going
  const[hx,hy]=mid(g.body[0]),dx=DX[g.dir],dy=DY[g.dir];c.fillStyle='hsl(215 75% 58%)';c.beginPath();c.arc(hx,hy,u*.48,0,7);c.fill();
  for(const side of[-1,1]){const ex=hx+dx*u*.12-dy*side*u*.2,ey=hy+dy*u*.12+dx*side*u*.2;
    c.fillStyle='#fff';c.beginPath();c.arc(ex,ey,u*.16,0,7);c.fill();
    c.fillStyle='#10131a';c.beginPath();if(g.over){c.fillRect(ex-u*.08,ey-u*.025,u*.16,u*.05)}else{c.arc(ex+dx*u*.06,ey+dy*u*.06,u*.085,0,7);c.fill()}}
  if(g.over){c.fillStyle='#0008';c.fillRect(0,0,cv.width,cv.height);c.fillStyle='#fff';c.font='600 28px system-ui';c.textAlign='center';c.fillText('Game over',cv.width/2,cv.height/2)}}

let game=new Game(),agent=new Agent(),running=true,history=[],record=0,last=null,acc=0,prev=0;
const SPEEDS=[4,12,40,200,0],NAMES=['slow','normal','fast','very fast','turbo'];
const LABELS=['Danger ahead','Danger right','Danger left','Going up','Going right','Going down','Going left','Food up','Food down','Food left','Food right','Clear ahead','Clear right','Clear left','Room ahead','Room right','Room left'];
$('in').innerHTML=LABELS.map(l=>`<span>${l}</span>`).join('');
$('qs').innerHTML=['Straight','Right','Left'].map(l=>`<div class="q"><b>${l}</b><div class="t"><i></i></div><output></output></div>`).join('');
function sliders(){const set=(k,v)=>{$(k+'v').textContent=$(k).value;return+$(k).value};
  const r=agent.rewards;r.eat=set('rf');r.die=r.stall=set('rd');r.move=set('rs');$('spv').textContent=NAMES[$('speed').value]}
['rf','rd','rs','speed'].forEach(i=>$(i).oninput=sliders);
function restart(w){agent=new Agent(w);game=new Game();history=[];record=0;last=null;sliders();
  $('mode').textContent=w?'Trained brain':'Learning from scratch';
  $('pre').setAttribute('aria-pressed',!!w);$('fresh').setAttribute('aria-pressed',!w);chart()}
$('fresh').onclick=()=>restart();$('pre').onclick=()=>restart(decode(PRETRAINED));
$('play').onclick=()=>{running=!running;$('play').textContent=running?'Pause':'Play'};
function tick(){last=agent.learn(game);if(game.over){history.push(game.score);record=Math.max(record,game.score);game.reset();return true}return false}
function panel(){if(!last)return;[...$('in').children].forEach((e,i)=>{if(i<11)e.className=last.s[i]?'on':'';else e.textContent=`${LABELS[i]} ${Math.round(last.s[i]*(i<14?N-1:100))}${i<14?'':'%'}`});
  const q=agent.lastQ,max=Math.max(1,...q.map(Math.abs));
  [...$('qs').children].forEach((row,k)=>{const v=q[k],w=Math.abs(v)/max*50,bar=row.querySelector('i');
    bar.style.width=w+'%';bar.style.left=(v<0?50-w:50)+'%';bar.style.background=css(v<0?'--neg':'--c');
    row.querySelector('output').textContent=v.toFixed(1);row.classList.toggle('pick',k===last.a)});}
function chart(hover){const cv=$('chart'),W=cv.clientWidth,H=180,r=devicePixelRatio||1;cv.width=W*r;cv.height=H*r;
  const c=cv.getContext('2d');c.scale(r,r);const n=history.length,top=Math.max(10,Math.ceil(record/10)*10),L=28,B=18;
  const X=i=>L+(W-L-6)*i/Math.max(1,n-1),Y=v=>(H-B)-(H-B-8)*v/top;
  c.font='12px system-ui';c.fillStyle=css('--mute');c.strokeStyle=css('--line');
  for(const v of[0,top/2,top]){c.beginPath();c.moveTo(L,Y(v));c.lineTo(W,Y(v));c.stroke();c.fillText(v,2,Y(v)+4)}
  c.fillText('game 1',L,H-3);if(n>1){c.textAlign='right';c.fillText('game '+n,W-2,H-3)}
  const step=Math.max(1,Math.floor(n/600));c.globalAlpha=.35;c.fillStyle=css('--c');
  for(let i=0;i<n;i+=step)c.fillRect(X(i)-1.5,Y(history[i])-1.5,3,3);
  c.globalAlpha=1;c.strokeStyle=css('--c');c.lineWidth=2;c.beginPath();let sum=0;
  for(let i=0;i<n;i++){sum+=history[i];if(i>=20)sum-=history[i-20];c.lineTo(X(i),Y(sum/Math.min(20,i+1)))}c.stroke();
  if(hover!==undefined&&n){const i=Math.max(0,Math.min(n-1,Math.round((hover-L)/(W-L-6)*(n-1))));
    const s=history.slice(Math.max(0,i-19),i+1);c.fillStyle=css('--ink');c.fillRect(X(i),0,1,H-B);
    $('tip').textContent=`Game ${i+1}: score ${history[i]}, average ${(s.reduce((a,b)=>a+b)/s.length).toFixed(1)}`}}
$('chart').onpointermove=$('chart').onpointerdown=e=>chart(e.offsetX);

let mine,theirs,aiNet,want=1,turns=[],ready=false,timer=null;
function setupRace(seed){mine=new Game(seed);theirs=new Game(seed);want=1;turns=[];ready=false;draw($('mine'),mine);draw($('theirs'),theirs);$('you').textContent='You: 0';$('ai').textContent='AI: 0'}
function raceTick(){
  // nothing moves until the first key, swipe or button
  if(!ready)return;
  if(!mine.over){if(turns.length)want=turns.shift();const turn=(want-mine.dir+4)%4;mine.step(turn===1?1:turn===3?2:0)}
  if(!theirs.over)theirs.step(best(aiNet.forward(theirs.state())));
  draw($('mine'),mine);draw($('theirs'),theirs);$('you').textContent='You: '+mine.score;$('ai').textContent='AI: '+theirs.score;
  // once you are out, the AI finishes quickly
  if(mine.over&&theirs.score>mine.score||mine.over&&theirs.over){end(theirs.score>mine.score?'AI wins':theirs.score<mine.score?'You win':'Draw')}}
function end(t){clearInterval(timer);timer=null;$('result').textContent=t}
$('go').onclick=()=>{clearInterval(timer);aiNet=new Net(decode(PRETRAINED));setupRace(Math.random()*1e9|0);$('result').textContent='Press an arrow or swipe';$('go').blur();$('race').scrollIntoView({block:'start',behavior:'smooth'});$('go').textContent='Restart race';running=false;$('play').textContent='Play';timer=setInterval(raceTick,190)};
// quick key presses are queued, so none gets lost between two moves
const turnTo=d=>{if(!timer||mine.over)return;if(!ready){ready=true;$('result').textContent=''}const last=turns.length?turns[turns.length-1]:mine.dir;if(d!==last&&(d+2)%4!==last&&turns.length<3)turns.push(d)};
addEventListener('keydown',e=>{const d={arrowup:0,arrowright:1,arrowdown:2,arrowleft:3,w:0,d:1,s:2,a:3}[e.key.toLowerCase()];if(d!==undefined&&timer){e.preventDefault();turnTo(d)}});
document.querySelectorAll('[data-d]').forEach(b=>b.onpointerdown=()=>turnTo(+b.dataset.d));
let sx,sy;$('mine').onpointerdown=e=>{sx=e.clientX;sy=e.clientY};
$('mine').onpointermove=e=>{if(sx===undefined)return;const x=e.clientX-sx,y=e.clientY-sy;if(Math.hypot(x,y)<20)return;turnTo(Math.abs(x)>Math.abs(y)?(x>0?1:3):(y>0?2:0));sx=e.clientX;sy=e.clientY};
$('mine').onpointerup=$('mine').onpointercancel=()=>sx=undefined;

function frame(now){const dt=Math.min(100,now-prev);prev=now;
  if(running){const sp=SPEEDS[$('speed').value];let ended=false;
    if(sp){acc+=dt*sp/1000;while(acc>=1){ended=tick()||ended;acc--}}
    else{const t0=performance.now();while(performance.now()-t0<12)ended=tick()||ended}
    draw($('board'),game);panel();if(ended)chart();
    $('stats').textContent=`Game ${history.length+1} · score ${game.score} · best ${record} · exploration ${(agent.eps()*100).toFixed(1)}%`}
  requestAnimationFrame(frame)}
sliders();setupRace(1);draw($('board'),game);chart();requestAnimationFrame(frame);
addEventListener('resize',()=>chart());
