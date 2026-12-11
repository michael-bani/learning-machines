const W=480,H=600,HALF=22,C=8,GW=W/C,GH=H/C,NI=11,NH=64,NA=9,RAYS=[-1.5,-.6,0,.6,1.5];
// the fixed map: each entry is one street
const STREETS=[[[40,40],[440,40],[440,560],[40,560],[40,40]],[[40,180],[200,180],[250,150],[440,150]],[[40,330],[160,330]],[[160,180],[160,460],[40,460]],
  [[160,330],[250,300],[330,330],[440,330]],[[300,40],[300,150]],[[250,300],[250,440],[160,460]],[[250,440],[360,440],[360,560]],[[330,330],[360,440]],[[100,40],[100,110]],[[250,500],[250,560]]];
const ROUND=[250,300,44];
function segDist(x,y,a,b){const dx=b[0]-a[0],dy=b[1]-a[1],t=Math.max(0,Math.min(1,((x-a[0])*dx+(y-a[1])*dy)/(dx*dx+dy*dy)));return Math.hypot(x-a[0]-t*dx,y-a[1]-t*dy)}
const SEGS=STREETS.flatMap(p=>p.slice(1).map((b,i)=>[p[i],b]));
// room[pixel] = distance left before the kerb (0 = off the road)
const room=new Uint8Array(W*H);
for(let y=0;y<H;y++)for(let x=0;x<W;x++){let best=0;for(const[a,b]of SEGS)best=Math.max(best,HALF-segDist(x,y,a,b));
  const r=Math.hypot(x-ROUND[0],y-ROUND[1]);best=Math.max(best,HALF-Math.abs(r-ROUND[2]));if(r<18)best=0;room[y*W+x]=Math.ceil(Math.max(0,best))}
const clear=(x,y)=>x>=0&&y>=0&&x<W&&y<H?room[(y|0)*W+(x|0)]:0;
const CELLS=[];for(let i=0;i<GW*GH;i++)if(clear(i%GW*C+4,(i/GW|0)*C+4)>=9)CELLS.push(i);
const open=new Uint8Array(GW*GH);CELLS.forEach(i=>open[i]=1);
const centre=i=>[i%GW*C+4,(i/GW|0)*C+4];
// route guide: shortest distance from every road cell to the goal
function route(goal){const dist=new Float32Array(GW*GH).fill(1e9),heap=[[0,goal]];dist[goal]=0;
  const push=e=>{heap.push(e);let i=heap.length-1;while(i){const p=(i-1)>>1;if(heap[p][0]<=heap[i][0])break;[heap[p],heap[i]]=[heap[i],heap[p]];i=p}};
  const pop=()=>{const top=heap[0],last=heap.pop();if(heap.length){heap[0]=last;let i=0;for(;;){let k=2*i+1;if(k>=heap.length)break;if(k+1<heap.length&&heap[k+1][0]<heap[k][0])k++;if(heap[i][0]<=heap[k][0])break;[heap[i],heap[k]]=[heap[k],heap[i]];i=k}}return top};
  while(heap.length){const[d,c]=pop();if(d>dist[c])continue;const cx=c%GW,cy=c/GW|0;
    for(let dy=-1;dy<2;dy++)for(let dx=-1;dx<2;dx++){if(!dx&&!dy)continue;const x=cx+dx,y=cy+dy,n=y*GW+x;if(x<0||y<0||x>=GW||y>=GH||!open[n])continue;
      // prefer the middle of the road
      const nd=d+Math.hypot(dx,dy)*C*(clear(x*C+4,y*C+4)<15?1.6:1);if(nd<dist[n]){dist[n]=nd;push([nd,n])}}}
  return dist}
function cellAt(x,y){const cx=x/C|0,cy=y/C|0;if(open[cy*GW+cx])return cy*GW+cx;let best=CELLS[0],bd=1e9;for(const i of CELLS){const[px,py]=centre(i),d=(px-x)**2+(py-y)**2;if(d<bd){bd=d;best=i}}return best}
const wrap=a=>Math.atan2(Math.sin(a),Math.cos(a));
// can be changed with the sliders while it trains
const REWARD={arrive:10,crash:-10,progress:1,step:-.05};
class Drive{
  constructor(){const s=CELLS[Math.random()*CELLS.length|0];[this.x,this.y]=centre(s);this.v=1;this.gps=true;this.setGoal(CELLS[Math.random()*CELLS.length|0]);
    const p=this.ahead(4);this.a=Math.atan2(p[1]-this.y,p[0]-this.x)+(Math.random()-.5)*2}
  setGoal(cell){this.goal=cell;[this.gx,this.gy]=centre(cell);this.dist=route(cell);this.d=this.dist[cellAt(this.x,this.y)];this.t=0;this.over=false;this.result=''}
  path(n){let c=cellAt(this.x,this.y);const out=[];for(let i=0;i<n;i++){let best=c;const cx=c%GW,cy=c/GW|0;
      for(let dy=-1;dy<2;dy++)for(let dx=-1;dx<2;dx++){const x=cx+dx,y=cy+dy,k=y*GW+x;if(x>=0&&y>=0&&x<GW&&y<GH&&this.dist[k]<this.dist[best])best=k}
      if(best===c)break;c=best;out.push(centre(c))}return out}
  ahead(n){if(!this.gps)return[this.gx,this.gy];const p=this.path(n);return p.length?p[p.length-1]:[this.gx,this.gy]}
  state(){const s=RAYS.map(o=>{const dx=Math.cos(this.a+o)*3,dy=Math.sin(this.a+o)*3;let x=this.x,y=this.y,n=0;while(n<40&&clear(x+=dx,y+=dy))n++;return n/40});
    this.rays=s.slice();s.push(this.v/4);
    for(const n of[4,11]){const p=this.ahead(n),b=wrap(Math.atan2(p[1]-this.y,p[0]-this.x)-this.a);s.push(Math.sin(b),Math.cos(b))}
    s.push(Math.min(1,this.d/200));return s}
  // 3 steering choices x 3 pedals
  step(k){const steer=(k/3|0)-1,pedal=k%3;this.v=Math.max(.8,Math.min(4,this.v+[.15,0,-.35][pedal]));
    this.a+=steer*Math.min(.14,.3/this.v);this.x+=Math.cos(this.a)*this.v;this.y+=Math.sin(this.a)*this.v;this.t++;
    if(!clear(this.x,this.y)){this.over=true;this.result='crash';return REWARD.crash}
    if(Math.hypot(this.x-this.gx,this.y-this.gy)<18){this.over=true;this.result='arrived';return REWARD.arrive}
    const d=this.dist[cellAt(this.x,this.y)],r=(this.d-d)/8*REWARD.progress+REWARD.step-(clear(this.x,this.y)<8?.3:0);this.d=d;
    if(this.t>900){this.over=true;this.result='lost'}return r}
}
class Net{
  constructor(w){this.size=NI*NH+NH+NH*NH+NH+NH*NA+NA;this.o=[0,NI*NH,NI*NH+NH,NI*NH+NH+NH*NH,NI*NH+2*NH+NH*NH,NI*NH+2*NH+NH*NH+NH*NA];
    this.w=new Float32Array(this.size);const o=this.o;if(w)this.w.set(w);else for(const[from,to,n]of[[o[0],o[1],NI],[o[2],o[3],NH],[o[4],o[5],NH*4]])for(let i=from;i<to;i++)this.w[i]=(Math.random()*2-1)*Math.sqrt(3/n);
    this.a=new Float32Array(NH);this.b=new Float32Array(NH);this.q=new Float32Array(NA);this.g=new Float32Array(this.size);this.m=new Float32Array(this.size);this.v=new Float32Array(this.size);this.t=0}
  forward(x){const{w,a,b,q,o}=this;
    for(let j=0;j<NH;j++){let z=w[o[1]+j];for(let i=0;i<NI;i++)z+=x[i]*w[i*NH+j];a[j]=z>0?z:0;b[j]=w[o[3]+j]}
    for(let i=0;i<NH;i++){const v=a[i];if(v)for(let j=0,p=o[2]+i*NH;j<NH;j++)b[j]+=v*w[p+j]}
    for(let j=0;j<NH;j++)if(b[j]<0)b[j]=0;
    for(let k=0;k<NA;k++){let z=w[o[5]+k];for(let j=0,p=o[4]+k*NH;j<NH;j++)z+=w[p+j]*b[j];q[k]=z}return q}
  best(x){const q=this.forward(x);let k=0;for(let i=1;i<NA;i++)if(q[i]>q[k])k=i;return k}
  backward(x,k,err){const{w,g,a,b,o}=this,da=new Float32Array(NH),db=new Float32Array(NH);g[o[5]+k]+=err;
    for(let j=0,p=o[4]+k*NH;j<NH;j++){g[p+j]+=err*b[j];if(b[j]){db[j]=err*w[p+j];g[o[3]+j]+=db[j]}}
    for(let i=0;i<NH;i++){if(!a[i])continue;let s=0;for(let j=0,p=o[2]+i*NH;j<NH;j++){g[p+j]+=a[i]*db[j];s+=w[p+j]*db[j]}da[i]=s;g[o[1]+i]+=s}
    for(let i=0;i<NI;i++)for(let j=0;j<NH;j++)g[i*NH+j]+=x[i]*da[j]}
  adam(lr){const{w,g,m,v}=this;this.t++;const c=lr*Math.sqrt(1-Math.pow(.999,this.t))/(1-Math.pow(.9,this.t));
    for(let i=0;i<this.size;i++){const d=g[i];m[i]=.9*m[i]+.1*d;v[i]=.999*v[i]+.001*d*d;w[i]-=c*m[i]/(Math.sqrt(v[i])+1e-8);g[i]=0}}
}
class Agent{
  constructor(w){this.net=new Net(w);this.target=new Net(this.net.w);this.mem=[];this.p=0;this.n=0;this.trips=0;this.recent=[];this.env=new Drive()}
  learn(){const e=this.env,s=e.state(),eps=Math.max(.05,1-this.n/15000);
    // random moves lean on the throttle, so early exploring actually goes somewhere
    const a=Math.random()<eps?(Math.random()*3|0)*3+(Math.random()<.5?0:Math.random()<.5?1:2):this.net.best(s),r=e.step(a);
    const t={s,a,r,s2:e.result==='crash'||e.result==='arrived'?null:e.state()};
    if(this.mem.length<40000)this.mem.push(t);else this.mem[this.p++%40000]=t;
    if(++this.n%4===0&&this.mem.length>500)this.train(32);
    if(e.over){this.trips++;this.recent.push(e.result==='arrived'?1:0);if(this.recent.length>100)this.recent.shift();this.env=new Drive()}}
  train(n){for(let i=0;i<n;i++){const t=this.mem[Math.random()*this.mem.length|0];let y=t.r;
      if(t.s2){const k=this.net.best(t.s2);y+=.95*this.target.forward(t.s2)[k]}
      const err=this.net.forward(t.s)[t.a]-y;this.net.backward(t.s,t.a,Math.max(-2,Math.min(2,err))/n)}
    this.net.adam(Math.max(.0001,.001*Math.pow(.5,this.n/150000)));if(this.net.t%250===0)this.target.w.set(this.net.w)}
}
const $=id=>document.getElementById(id),css=n=>getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const cv=$('map'),ctx=cv.getContext('2d');
let agent,car,running,gps=true,pause=0,flag=false,waiting=false,acc=0,prev=0;
// while training, every drive on screen is one attempt: same start, with the brain as it is then
let fails=[],trail=[],brain=null,attempt=0;
function place(){const goal=car?car.goal:cellAt(440,560);car=new Drive();car.gps=gps;trail=[];
  if(running){Object.assign(car,{x:44,y:44,a:0,v:1});brain=new Net(agent.net.w.slice());attempt++;$('state').textContent=`Attempt ${shown()}`}else brain=agent.net;
  car.setGoal(goal)}
const shown=()=>attempt*10-9;
let speed=5;
// failed attempts stay behind, grey and see-through
function ghosts(){fails.forEach((t,i)=>{const o=.2+.25*(i+1)/fails.length,[x,y,a]=t[t.length-1];ctx.strokeStyle=ctx.fillStyle='#e4e4e4';ctx.lineWidth=2;
  ctx.globalAlpha=o*.6;ctx.beginPath();t.forEach(([px,py],k)=>k?ctx.lineTo(px,py):ctx.moveTo(px,py));ctx.stroke();
  ctx.globalAlpha=o+.15;ctx.save();ctx.translate(x,y);ctx.rotate(a);ctx.fillRect(-10,-6,20,12);ctx.restore()});ctx.globalAlpha=1}
function start(trained){agent=new Agent(trained?new Float32Array(Uint8Array.from(atob(PRETRAINED),c=>c.charCodeAt(0)).buffer):undefined);
  running=!trained;$('run').textContent=running?'Pause training':'Resume training';flag=false;waiting=false;pause=0;car=null;fails=[];attempt=0;place()}
function road(){ctx.lineCap=ctx.lineJoin='round';const draw=()=>{for(const p of STREETS){ctx.beginPath();p.forEach(([x,y],i)=>i?ctx.lineTo(x,y):ctx.moveTo(x,y));ctx.stroke()}ctx.beginPath();ctx.arc(ROUND[0],ROUND[1],ROUND[2],0,7);ctx.stroke()};
  ctx.strokeStyle=css('--road');ctx.lineWidth=HALF*2;draw();ctx.fillStyle=css('--land');ctx.beginPath();ctx.arc(ROUND[0],ROUND[1],18,0,7);ctx.fill();
  ctx.strokeStyle='#ffffff70';ctx.lineWidth=1.5;ctx.setLineDash([8,10]);draw();ctx.setLineDash([])}
function draw(){ctx.fillStyle=css('--land');ctx.fillRect(0,0,W,H);road();
  if(gps){ctx.strokeStyle=css('--c');ctx.lineWidth=4;ctx.globalAlpha=.55;ctx.beginPath();ctx.moveTo(car.x,car.y);for(const[x,y]of car.path(200))ctx.lineTo(x,y);ctx.stroke();ctx.globalAlpha=1}
  ctx.fillStyle='#e34948';ctx.beginPath();ctx.arc(car.gx,car.gy,9,0,7);ctx.fill();ctx.strokeStyle='#fff';ctx.lineWidth=3;ctx.stroke();
  if(car.rays){ctx.strokeStyle='#eda100';ctx.lineWidth=1;RAYS.forEach((o,i)=>{ctx.beginPath();ctx.moveTo(car.x,car.y);ctx.lineTo(car.x+Math.cos(car.a+o)*car.rays[i]*120,car.y+Math.sin(car.a+o)*car.rays[i]*120);ctx.stroke()})}
  ghosts();
  // a crashed car is already among the grey ones
  if(car.over&&car.result!=='arrived')return;
  ctx.save();ctx.translate(car.x,car.y);ctx.rotate(car.a);ctx.fillStyle='#eda100';ctx.fillRect(-10,-6,20,12);ctx.fillStyle='#fff';ctx.fillRect(5,-5,3,10);ctx.restore()}
// one move of the car on screen
function drive(){if(waiting)return;if(pause>0){if(--pause===0){if(car.result==='arrived'&&!running){flag=false;car.setGoal(CELLS[Math.random()*CELLS.length|0])}else place()}return}
  car.step(brain.best(car.state()));trail.push([car.x,car.y,car.a]);
  if(car.over){const how={arrived:'Arrived',crash:'Crashed',lost:'Gave up'}[car.result];
    if(car.result!=='arrived'){fails.push(trail);if(fails.length>14)fails.shift()}
    if(running){$('state').textContent=`Attempt ${shown()} · ${how}`;pause=45}
    else if(car.result==='arrived'&&flag){waiting=true;$('state').textContent='Arrived · tap the next destination'}
    else{$('state').textContent=how;pause=45}}
  else $('state').textContent=(running?`Attempt ${shown()} · `:'')+`Speed ${Math.round(car.v*20)} km/h`+(flag||running?'':' · tap to set a destination')}
cv.onclick=e=>{const r=cv.getBoundingClientRect(),x=(e.clientX-r.left)*W/r.width,y=(e.clientY-r.top)*H/r.height;
  const goal=cellAt(x,y);pause=0;waiting=false;flag=true;
  if(running){car.goal=goal;fails=[];place();return}
  if(car.result==='crash'||car.result==='lost')place();car.setGoal(goal)};
$('speed').onclick=()=>{speed={5:15,15:1,1:5}[speed];$('speed').textContent=`Speed ${speed}×`};
document.querySelectorAll('[data-k]').forEach(i=>{const set=()=>{REWARD[i.dataset.k]=+i.value;$(i.dataset.k+'v').textContent=i.value};i.oninput=set;set()});
$('fresh').onclick=()=>start(false);$('pre').onclick=()=>start(true);
$('run').onclick=()=>{running=!running;$('run').textContent=running?'Pause training':'Resume training';waiting=false;pause=0;if(running)place();else brain=agent.net};
$('gps').onclick=()=>{gps=!gps;car.gps=gps;$('gps').setAttribute('aria-pressed',gps)};
function frame(now){const dt=Math.min(50,now-prev);prev=now;
  if(running){const t0=performance.now();while(agent.trips<attempt*10&&performance.now()-t0<10)agent.learn()}
  acc+=dt*60/1000*(running?speed:1);while(acc>=1){acc--;drive()}
  draw();const r=agent.recent;
  $('stats').textContent=`${agent.trips.toLocaleString()} practice trips`+(r.length?` · ${Math.round(100*r.reduce((a,b)=>a+b)/r.length)}% arrive`:'');
  requestAnimationFrame(frame)}
start(false);requestAnimationFrame(frame);
