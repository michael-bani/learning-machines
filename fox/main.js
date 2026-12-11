// ---- the game ----
const W=720,H=240,GROUND=200,FX=70,NI=6,NO=2;
// a slide lasts SLIDE frames; the small cost makes foxes slide only when it pays
const SLIDE=24,CROUCH_COST=.2;
// bottom and top are heights above the ground
const KINDS={log:{w:34,bottom:0,top:22},rock:{w:26,bottom:0,top:46},wall:{w:46,bottom:28,top:1000}};
// a seeded random generator, so that all foxes of a generation meet the same course
function random(seed){return()=>{seed=seed+0x6D2B79F5|0;let t=Math.imul(seed^seed>>>15,1|seed);t^=t+Math.imul(t^t>>>7,61|t);return((t^t>>>14)>>>0)/4294967296}}
class Course{
  constructor(seed){this.rnd=random(seed);this.speed=6;this.t=0;this.obstacles=[];this.next=420}
  step(){this.t++;this.speed=Math.min(13,6+this.t/600);
    for(const o of this.obstacles)o.x-=this.speed;
    while(this.obstacles.length&&this.obstacles[0].x<-60)this.obstacles.shift();
    this.next-=this.speed;
    if(this.next<=0){const r=this.rnd(),kind=r<.4?'log':r<.7?'rock':'wall';
      this.obstacles.push({kind,x:W,...KINDS[kind]});
      // always far enough apart to land before the next one
      this.next=this.speed*42+this.rnd()*260}}
  ahead(){return this.obstacles.find(o=>o.x+o.w>FX-18)}
}
class Fox{
  constructor(){this.y=0;this.vy=0;this.duck=false;this.dead=false;this.score=0;this.crouched=0;this.slide=0;this.held=false}
  get fitness(){return this.score-CROUCH_COST*this.crouched}
  sense(c){const o=c.ahead();
    return[o?(o.x-FX)/(c.speed*30):3,o?Math.min(o.top,60)/60:0,o?o.bottom/28:0,o?o.w/40:0,c.speed/13,this.y/100]}
  step(c,jump,duck){if(this.dead)return;
    if(jump&&this.y===0)this.vy=11.5;
    // a slide starts when the output switches on, so holding it down does nothing more
    if(duck&&!this.held&&this.y===0)this.slide=SLIDE;
    this.held=duck;this.duck=this.slide>0&&this.y===0;
    if(this.slide>0){this.slide--;this.crouched++}
    if(duck&&this.y>0)this.vy-=1.2;
    this.y+=this.vy;this.vy-=.65;if(this.y<=0){this.y=0;this.vy=0}
    const height=this.duck?22:40;
    for(const o of c.obstacles)if(o.x<FX+16&&o.x+o.w>FX-16&&this.y<o.top&&this.y+height>o.bottom)this.dead=true;
    if(!this.dead)this.score++}
}
function think(genome,fox,course){const[j,d]=activate(genome,fox.sense(course),NI,NO);fox.step(course,j>0,d>0&&j<=0)}

// ---- the page ----
const $=id=>document.getElementById(id),ctx=$('run').getContext('2d'),LIMIT=20000;
let pop,foxes,course,champion,training,history,record,speed=1,acc=0,prev=0;
function load(){const b=BRAIN;return new Genome(b.conns.map(([from,to,w])=>({from,to,w,on:true,id:0})),b.order)}
function newRound(){course=new Course(Math.random()*1e9|0);foxes=(training?pop.genomes:[champion]).map(g=>({g,f:new Fox()}))}
function start(trained){training=!trained;history=[];record=0;
  if(training){pop=new Population(NI,NO);champion=pop.genomes[0]}else champion=load();
  $('pause').hidden=$('fast').hidden=trained;newRound();network();chart()}
function tick(){course.step();let alive=0,leader=null;
  for(const p of foxes){if(p.f.dead)continue;think(p.g,p.f,course);if(!p.f.dead){alive++;leader=p}}
  if(leader&&leader.g!==champion&&training&&course.t%30===0){champion=leader.g;network()}
  if(alive&&course.t<LIMIT)return;
  const best=Math.max(...foxes.map(p=>p.f.score));record=Math.max(record,best);
  if(training){for(const p of foxes)p.g.fitness=p.f.fitness;
    champion=foxes.reduce((a,b)=>b.f.fitness>a.f.fitness?b:a).g;history.push(best);pop.evolve();network();chart()}
  newRound()}

// ---- drawing ----
ctx.scale(2,2);
function shape(c,color,...pts){c.fillStyle=color;c.beginPath();pts.forEach(([x,y],i)=>i?c.lineTo(x,y):c.moveTo(x,y));c.closePath();c.fill()}
function oval(c,color,x,y,rx,ry,turn=0){c.fillStyle=color;c.beginPath();c.ellipse(x,y,rx,ry,turn,0,7);c.fill()}
// calls fn for every copy of a pattern that repeats while it scrolls past
function scroll(gap,pace,fn){const gone=course.t*6*pace;
  for(let i=Math.floor(gone/gap)-1;i*gap-gone<W+gap;i++)fn(i*gap-gone,Math.abs(i*7919%97)/97)}
function pine(c,x,h,color){c.fillStyle=color;c.fillRect(x-2,GROUND-h*.2,4,h*.2);
  for(let k=0;k<3;k++){const y=GROUND-h*.12-k*h*.24,w=h*(.32-k*.07);shape(c,color,[x-w,y],[x,y-h*.42],[x+w,y])}}
function background(c){
  const sky=c.createLinearGradient(0,0,0,GROUND);sky.addColorStop(0,'#33406b');sky.addColorStop(.55,'#b56b82');sky.addColorStop(1,'#ffc68a');
  c.fillStyle=sky;c.fillRect(0,0,W,GROUND);
  oval(c,'#ffe2a840',560,112,46,46);oval(c,'#ffe7b3',560,112,28,28);
  scroll(260,.05,(x,r)=>shape(c,'#7d5f85',[x-180,GROUND],[x,70+r*45],[x+180,GROUND]));
  scroll(64,.18,(x,r)=>pine(c,x+r*24,55+r*35,'#574a70'));
  scroll(118,.4,(x,r)=>pine(c,x+r*40,70+r*55,'#33405a'));
  c.fillStyle='#4b3527';c.fillRect(0,GROUND,W,H-GROUND);c.fillStyle='#5f8a45';c.fillRect(0,GROUND,W,7);
  scroll(23,1,(x,r)=>shape(c,'#7aa655',[x,GROUND+1],[x+3,GROUND-3-r*5],[x+6,GROUND+1]));
  scroll(57,1,(x,r)=>oval(c,'#6a4d39',x+r*30,GROUND+17+r*18,3+r*4,2+r*2))}
function obstacle(c,o){const x=o.x,m=x+o.w/2;
  if(o.kind==='log'){const y=GROUND-o.top;
    c.fillStyle='#7a4a28';c.beginPath();c.roundRect(x,y,o.w,o.top,10);c.fill();
    c.fillStyle='#98603a';c.fillRect(x+9,y+3,o.w-15,4);c.fillStyle='#5c371e';c.fillRect(x+13,y+12,o.w-19,2);
    oval(c,'#e0bb8a',x+8,y+o.top/2,8,o.top/2);c.strokeStyle='#a97a4e';c.lineWidth=1.2;
    for(const k of[.65,.3]){c.beginPath();c.ellipse(x+8,y+o.top/2,8*k,o.top/2*k,0,0,7);c.stroke()}}
  else if(o.kind==='rock'){const y=GROUND-o.top;
    shape(c,'#767c8c',[x-3,GROUND],[x+2,y+17],[x+11,y],[x+20,y+7],[x+o.w+2,y+20],[x+o.w+4,GROUND]);
    shape(c,'#9aa1b1',[x+2,y+17],[x+11,y],[x+13,y+22],[x+7,GROUND-8]);
    shape(c,'#6d9a4e',[x+6,y+7],[x+11,y],[x+20,y+7],[x+15,y+10],[x+10,y+7])}
  else{const low=GROUND-o.bottom,left=x-5,w=o.w+10,top=46;
    // an old stone wall with a passage at the bottom: too high to clear, so the fox ducks through
    c.fillStyle='#241a22';c.beginPath();c.roundRect(left+3,low-4,w-6,o.bottom+5,[12,12,0,0]);c.fill();
    shape(c,'#6f6a72',[left,low],[left,top+8],[left+12,top+8],[left+12,top],[left+30,top],[left+30,top+13],[left+43,top+13],[left+43,top+4],[left+w,top+4],[left+w,low]);
    // rows of blocks, each row shifted by half a block
    for(let row=0,y=top+15;y<low-12;row++,y+=14)for(let bx=row%2?-9:0;bx<w;bx+=19){
      const from=Math.max(bx+1,1),to=Math.min(bx+18,w-1);
      c.fillStyle=(row+bx/19&1)?'#8d8790':'#827c86';c.fillRect(left+from,y,to-from,12)}
    // a stone lintel over the passage, and two posts beside it
    c.fillStyle='#a8a1a8';c.fillRect(left-3,low-11,w+6,9);
    c.fillStyle='#6f6a72';c.fillRect(left,low-2,5,o.bottom+3);c.fillRect(left+w-5,low-2,5,o.bottom+3);
    for(const[dx,dy,r]of[[4,top+9,5],[11,top+8,4],[w-6,top+5,5],[w-12,low-12,3]])oval(c,'#6d9a4e',left+dx,dy,r*1.3,r*.7)}}
function fox(c,f){const air=f.y>0,low=f.duck&&!air,y=GROUND-f.y,phase=course.t*.55;
  c.save();c.translate(FX,y);
  if(air)c.rotate(Math.max(-.25,Math.min(.25,-f.vy*.025)));
  c.scale(1,low?.62:1);
  // legs
  c.strokeStyle='#5a2c18';c.lineWidth=4;c.lineCap='round';
  [[-11,0],[-6,2.2],[8,3.4],[13,1.2]].forEach(([x,o])=>{const swing=air?(x>0?7:-7):Math.sin(phase+o)*7,lift=air?6:Math.max(0,Math.cos(phase+o))*4;
    c.beginPath();c.moveTo(x,-15);c.lineTo(x+swing,-2-lift);c.stroke()});
  // tail
  const wag=Math.sin(phase*.5)*3;
  c.fillStyle='#e8742c';c.beginPath();c.moveTo(-14,-24);c.bezierCurveTo(-28,-40+wag,-46,-34+wag,-47,-23+wag);c.bezierCurveTo(-38,-14+wag,-25,-14,-13,-17);c.fill();
  c.fillStyle='#fff3e0';c.beginPath();c.moveTo(-39,-32+wag);c.quadraticCurveTo(-49,-29+wag,-47,-23+wag);c.quadraticCurveTo(-42,-18+wag,-38,-19+wag);c.quadraticCurveTo(-42,-26+wag,-39,-32+wag);c.fill();
  oval(c,'#e8742c',-1,-21,18,10);oval(c,'#fff3e0',3,-16,12,4);
  // head
  shape(c,'#c4561c',[9,-34],[10,-45],[17,-36]);
  oval(c,'#e8742c',15,-29,10,9);
  shape(c,'#e8742c',[13,-35],[19,-47],[23,-33]);shape(c,'#3a1d10',[17,-40],[19,-45],[21,-38]);
  shape(c,'#fff3e0',[13,-27],[33,-26],[20,-20]);shape(c,'#e8742c',[18,-34],[33,-27],[19,-27]);
  oval(c,'#2b1a10',33,-26.5,2.4,2.4);oval(c,'#2b1a10',20,-30.5,1.7,2.1);
  c.restore()}
function draw(){const c=ctx;background(c);
  for(const o of course.obstacles)obstacle(c,o);
  const alive=foxes.filter(p=>!p.f.dead);
  // the others are faint, and only a few are drawn
  c.globalAlpha=.22;for(const p of alive.slice(1,13))fox(c,p.f);c.globalAlpha=1;
  if(alive.length)fox(c,alive[0].f);
  $('stats').textContent=training
    ?`Generation ${pop.generation} · ${alive.length} of ${NEAT.size} running · ${pop.species.length||1} species · score ${course.t} · record ${record}`
    :`Score ${course.t}${record?` · record ${record}`:''}`}

// the network of the current champion
function network(){const cv=$('net'),c=cv.getContext('2d'),g=champion,css=getComputedStyle(document.documentElement);
  const names=['distance','top','bottom','width','speed','height','bias'],depth={};
  for(let i=0;i<=NI;i++)depth[i]=0;
  for(const n of g.order)depth[n]=1+Math.max(0,...g.conns.filter(k=>k.on&&k.to===n).map(k=>depth[k.from]||0));
  const last=Math.max(2,...Object.values(depth)),pos={};
  const columns={};for(const n of[...Array(NI+1).keys(),...g.order]){const out=n>NI&&n<=NI+NO,d=out?last:Math.min(depth[n],last-1);(columns[d]||(columns[d]=[])).push(n)}
  for(const d in columns)columns[d].forEach((n,i)=>pos[n]=[90+d/last*480,(i+.5)*220/columns[d].length]);
  c.clearRect(0,0,720,220);
  for(const k of g.conns){if(!k.on)continue;c.strokeStyle=k.w>0?'#2a78d6':'#e34948';c.lineWidth=Math.min(5,.5+Math.abs(k.w));c.globalAlpha=.7;
    c.beginPath();c.moveTo(...pos[k.from]);c.lineTo(...pos[k.to]);c.stroke()}
  c.globalAlpha=1;c.font='13px system-ui';
  for(const n in pos){const[x,y]=pos[n];c.fillStyle=css.getPropertyValue('--ink');c.beginPath();c.arc(x,y,7,0,7);c.fill();c.fillStyle=css.getPropertyValue('--mute');
    if(+n<=NI)c.fillText(names[n],x-80,y+4);else if(+n<=NI+NO)c.fillText(['jump','duck'][n-NI-1],x+14,y+4)}
  const hidden=g.order.length-NO,links=g.conns.filter(k=>k.on).length;
  $('shape').textContent=`${hidden} hidden neuron${hidden===1?'':'s'}, ${links} connections. Blue excites, red inhibits.`}
function chart(){const cv=$('chart'),c=cv.getContext('2d'),css=getComputedStyle(document.documentElement);
  $('progress').hidden=!history.length;c.clearRect(0,0,720,140);if(!history.length)return;
  const max=Math.max(...history);c.strokeStyle=css.getPropertyValue('--c');c.lineWidth=3;c.beginPath();
  history.forEach((v,i)=>c.lineTo(10+700*i/Math.max(1,history.length-1),130-110*v/max));c.stroke();
  c.fillStyle=css.getPropertyValue('--mute');c.font='13px system-ui';c.fillText(`best score ${max}`,10,14)}

$('fresh').onclick=()=>start(false);$('pre').onclick=()=>start(true);
$('pause').onclick=()=>{training=!training;$('pause').textContent=training?'Pause evolution':'Watch the champion';
  record=0;newRound()};
$('fast').onclick=()=>{speed={1:5,5:50,50:1}[speed];$('fast').textContent=`Speed ${speed}×`};
function frame(now){acc+=Math.min(50,now-prev)*60/1000*(training?speed:1);prev=now;
  const t0=performance.now();while(acc>=1&&performance.now()-t0<25){tick();acc--}acc=Math.min(acc,1);
  draw();requestAnimationFrame(frame)}
start(false);requestAnimationFrame(frame);
