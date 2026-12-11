const W=480,H=600,GROUND=540,PAD=44,NI=8,NH=64,NA=6,SKIP=4;
// can be changed with the sliders while it trains
const REWARD={land:10,crash:-6,approach:1,engine:-.004};
class Lander{
  constructor(){this.pad=60+Math.random()*360;if(Math.random()<.45){this.x=30+Math.random()*420;this.y=GROUND;this.vx=this.vy=this.a=0;this.ground=true}else this.fly();this.begin()}
  fly(){this.x=40+Math.random()*400;this.y=60+Math.random()*200;this.vx=(Math.random()-.5)*2;this.vy=Math.random()*.8;this.a=(Math.random()-.5)*.5;this.ground=false}
  begin(){this.t=0;this.over=false;this.result='';this.phi=this.value()}
  setPad(x){this.pad=Math.max(PAD,Math.min(W-PAD,x));this.begin()}
  value(){const dx=(this.x-this.pad)/100,dy=(GROUND-this.y)/100;
    // far from the pad it should stay up, close to it it should come down
    const hover=Math.max(0,Math.min(1.5,Math.abs(dx))-.3);
    return-(Math.abs(dx)*1.6+Math.abs(dy-hover)+Math.hypot(this.vx,this.vy)*.5+Math.abs(this.a))}
  state(){const dx=this.x-this.pad;return[dx/240,Math.max(-1,Math.min(1,dx/50)),(GROUND-this.y)/300,this.vx/2,this.vy/2,this.a,this.ground?1:0,Math.max(-1,Math.min(1,this.vx))]}
  // 0 nothing, 1 engine, 2 turn left, 3 turn right, 4 engine+left, 5 engine+right
  frame(k){const thrust=k===1||k>=4,turn=k===2||k===4?-1:k===3||k===5?1:0;this.thrust=thrust;this.turn=turn;
    if(this.ground){if(!thrust)return;this.ground=false}
    this.a=Math.max(-1.2,Math.min(1.2,this.a+turn*.035));if(thrust){this.vx+=Math.sin(this.a)*.07;this.vy-=Math.cos(this.a)*.07}
    this.vy+=.03;this.x+=this.vx;this.y+=this.vy;
    if(this.x<8||this.x>W-8||this.y<-40){this.over=true;this.result='crash';return}
    if(this.y>=GROUND){this.y=GROUND;const soft=this.vy<1.3&&Math.abs(this.vx)<.8&&Math.abs(this.a)<.3,on=Math.abs(this.x-this.pad)<PAD-6;
      if(!soft){this.over=true;this.result='crash'}else{this.ground=true;this.vx=this.vy=this.a=0;if(on){this.over=true;this.result='landed'}}}}
  // one decision lasts SKIP frames
  settle(){this.t++;const phi=this.value();let r=(phi-this.phi)*REWARD.approach;this.phi=phi;
    if(this.result==='landed')r+=REWARD.land;else if(this.result==='crash')r+=REWARD.crash;else{r+=-.02+(this.thrust?REWARD.engine:0);if(this.t>350){this.over=true;this.result='lost'}}return r}
  step(k){for(let i=0;i<SKIP&&!this.over;i++)this.frame(k);return this.settle()}
}
const $=id=>document.getElementById(id),cv=$('sky'),ctx=cv.getContext('2d');
let agent,ship,running,pause=0,acc=0,prev=0,hold=0,count=0,action=0;
const STARS=Array.from({length:90},(_,i)=>[(i*197.3)%W,(i*83.7+i*i*7.1)%(GROUND-60),i%7?1:2]);
// the latest failed flights, kept as faint trails
let fails=[],brain=null,attempt=0;
const mark=e=>(e.trail||(e.trail=[])).push([e.x,e.y-6,e.a]);
function failed(e){mark(e);fails.push(e.trail);if(fails.length>14)fails.shift()}
const shown=()=>attempt*10-9;
let speed=5;
// failed attempts stay behind, grey and see-through
function ghosts(c){fails.forEach((t,i)=>{const o=.2+.25*(i+1)/fails.length,[x,y,a]=t[t.length-1];c.strokeStyle=c.fillStyle='#b9bcc4';c.lineWidth=2;
  c.globalAlpha=o*.6;c.beginPath();t.forEach(([px,py],k)=>k?c.lineTo(px,py):c.moveTo(px,py));c.stroke();
  c.globalAlpha=o+.1;c.save();c.translate(x,y);c.rotate(a);c.beginPath();c.arc(0,-4,12,Math.PI,0);c.lineTo(12,8);c.lineTo(-12,8);c.fill();c.restore()});c.globalAlpha=1}
// while training, every flight on screen is one attempt: same start, with the brain as it is at take-off
function place(){const pad=ship?ship.pad:340;ship=new Lander();ship.fly();ship.pad=pad;hold=0;
  if(running){Object.assign(ship,{x:80,y:100,vx:.5,vy:0,a:0});brain=snapshot(agent);attempt++;$('state').textContent=`Attempt ${shown()}`}else brain=agent;
  ship.begin()}
// the actor as it is now, frozen for the flight on screen
function snapshot(a){const net=new MLP(a.actor.sizes);net.w.set(a.actor.w);
  return{best(s){const z=net.forward(s);return z.indexOf(Math.max(...z))}}}
function start(trained){agent=new PPOAgent(()=>new Lander(),NI,NA,NH);
  if(trained)agent.actor.w.set(new Float32Array(Uint8Array.from(atob(PRETRAINED),c=>c.charCodeAt(0)).buffer));
  running=!trained;$('run').textContent=running?'Pause training':'Resume training';fails=[];attempt=0;ship=null;pause=0;place()}
function draw(){const c=ctx;c.fillStyle='#0b1020';c.fillRect(0,0,W,H);
  c.fillStyle='#ffffffb0';for(const[x,y,s]of STARS)c.fillRect(x,y,s,s);
  c.fillStyle='#3b6fb6';c.beginPath();c.arc(400,90,34,0,7);c.fill();c.fillStyle='#4f9a68';c.beginPath();c.arc(388,80,12,0,7);c.arc(412,102,9,0,7);c.fill();
  c.fillStyle='#9a9ba3';c.fillRect(0,GROUND+8,W,H-GROUND-8);
  c.fillStyle='#7b7c85';for(const[x,y,r]of[[50,570,16],[170,585,10],[300,566,13],[430,580,20]]){c.beginPath();c.ellipse(x,y,r,r*.45,0,0,7);c.fill()}
  ghosts(c);
  const p=ship.pad;c.fillStyle='#3987e5';c.fillRect(p-PAD,GROUND+8,PAD*2,7);
  for(const x of[p-PAD,p+PAD]){c.fillStyle='#e6e6ea';c.fillRect(x-1,GROUND-18,2,26);c.fillStyle='#eda100';c.beginPath();c.moveTo(x+1,GROUND-18);c.lineTo(x+13,GROUND-13);c.lineTo(x+1,GROUND-8);c.fill()}
  c.save();c.translate(ship.x,ship.y-6);c.rotate(ship.a);
  // a crashed flight is already among the grey ones
  if(ship.over&&ship.result!=='landed')c.globalAlpha=0;
  if(ship.thrust&&!ship.over){c.fillStyle='#eda100';c.beginPath();c.moveTo(-6,8);c.lineTo(0,24+Math.random()*8);c.lineTo(6,8);c.fill()}
  c.strokeStyle='#c9cad1';c.lineWidth=3;c.beginPath();c.moveTo(-8,4);c.lineTo(-15,14);c.moveTo(8,4);c.lineTo(15,14);c.stroke();
  c.fillStyle='#e6e6ea';c.beginPath();c.arc(0,-4,12,Math.PI,0);c.lineTo(12,8);c.lineTo(-12,8);c.fill();
  c.fillStyle='#3987e5';c.beginPath();c.arc(0,-6,5,0,7);c.fill();c.restore();
  if(ship.result==='crash'){c.strokeStyle='#e34948';c.lineWidth=4;c.beginPath();for(let i=0;i<8;i++){const a=i*.785;c.moveTo(ship.x+Math.cos(a)*12,ship.y-6+Math.sin(a)*12);c.lineTo(ship.x+Math.cos(a)*30,ship.y-6+Math.sin(a)*30)}c.stroke()}}
// one frame of the lander on screen; the network decides every few frames
function fly(){if(pause>0){if(--pause===0)place();return}
  if(ship.result==='landed'&&!running)return;
  if(hold===0){action=brain.best(ship.state());count=0;hold=SKIP}
  mark(ship);ship.frame(action);hold--;
  if(hold===0||ship.over){ship.settle();hold=0}
  if(ship.over){const how={landed:'Landed',crash:'Crashed',lost:'Out of time'}[ship.result];
    $('state').textContent=running?`Attempt ${shown()} · ${how}`:ship.result==='landed'?'Landed · tap the next spot':how;
    if(ship.result!=='landed')failed(ship);else ship.trail=[];
    if(running||ship.result!=='landed')pause=60}
  else $('state').textContent=(running?`Attempt ${shown()} · `:'')+`Speed ${Math.hypot(ship.vx,ship.vy).toFixed(1)} · height ${Math.round(GROUND-ship.y)}`}
cv.onclick=e=>{const r=cv.getBoundingClientRect(),x=(e.clientX-r.left)*W/r.width;
  if(running){ship.setPad(x);pause=0;fails=[];place();return}
  if(ship.result==='crash'||ship.result==='lost'){pause=0;place()}ship.setPad(x);hold=0};
$('speed').onclick=()=>{speed={5:15,15:1,1:5}[speed];$('speed').textContent=`Speed ${speed}×`};
document.querySelectorAll('[data-k]').forEach(i=>{const set=()=>{REWARD[i.dataset.k]=+i.value;$(i.dataset.k+'v').textContent=i.value};i.oninput=set;set()});
$('fresh').onclick=()=>start(false);$('pre').onclick=()=>start(true);
$('run').onclick=()=>{running=!running;if(!running)brain=agent;else{pause=0;place()};$('run').textContent=running?'Pause training':'Resume training'};
function frame(now){const dt=Math.min(50,now-prev);prev=now;
  if(running){const t0=performance.now();while(agent.trips<attempt*10&&performance.now()-t0<10)agent.tick()}
  acc+=dt*60/1000*(running?speed:1);while(acc>=1){acc--;fly()}
  draw();const r=agent.recent;
  $('stats').textContent=`${agent.trips.toLocaleString()} practice flights`+(r.length?` · ${Math.round(100*r.reduce((a,b)=>a+b)/r.length)}% land`:'');
  requestAnimationFrame(frame)}
start(false);requestAnimationFrame(frame);
