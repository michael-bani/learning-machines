// ---- the game ----
const W=720,H=240,GROUND=200,FX=70,NI=6,NO=2;
// bottom and top are heights above the ground
const KINDS={log:{w:34,bottom:0,top:22},rock:{w:26,bottom:0,top:46},owl:{w:36,bottom:28,top:58}};
// a seeded random generator, so that all foxes of a generation meet the same course
function random(seed){return()=>{seed=seed+0x6D2B79F5|0;let t=Math.imul(seed^seed>>>15,1|seed);t^=t+Math.imul(t^t>>>7,61|t);return((t^t>>>14)>>>0)/4294967296}}
class Course{
  constructor(seed){this.rnd=random(seed);this.speed=6;this.t=0;this.obstacles=[];this.next=420}
  step(){this.t++;this.speed=Math.min(13,6+this.t/600);
    for(const o of this.obstacles)o.x-=this.speed;
    while(this.obstacles.length&&this.obstacles[0].x<-60)this.obstacles.shift();
    this.next-=this.speed;
    if(this.next<=0){const r=this.rnd(),kind=r<.4?'log':r<.7?'rock':'owl';
      this.obstacles.push({kind,x:W,...KINDS[kind]});
      // always far enough apart to land before the next one
      this.next=this.speed*42+this.rnd()*260}}
  ahead(){return this.obstacles.find(o=>o.x+o.w>FX-18)}
}
class Fox{
  constructor(){this.y=0;this.vy=0;this.duck=false;this.dead=false;this.score=0}
  sense(c){const o=c.ahead();
    return[o?(o.x-FX)/(c.speed*60):2,o?o.top/60:0,o?o.bottom/60:0,o?o.w/40:0,c.speed/13,this.y/100]}
  step(c,jump,duck){if(this.dead)return;
    if(jump&&this.y===0)this.vy=11.5;
    this.duck=duck;if(duck&&this.y>0)this.vy-=1.2;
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
  if(training){for(const p of foxes)p.g.fitness=p.f.score;
    champion=foxes.reduce((a,b)=>b.f.score>a.f.score?b:a).g;history.push(best);pop.evolve();network();chart()}
  newRound()}

function draw(){const c=ctx;c.fillStyle='#f6d7b0';c.fillRect(0,0,W,H);
  // two rows of pine trees moving at different speeds
  for(const[color,gap,size,pace]of[['#b9a58f',90,70,.2],['#7e8f6a',130,100,.45]]){c.fillStyle=color;
    const shift=(course.t*6*pace)%gap;for(let x=-shift;x<W+gap;x+=gap){c.beginPath();c.moveTo(x-size*.35,GROUND);c.lineTo(x,GROUND-size);c.lineTo(x+size*.35,GROUND);c.fill()}}
  c.fillStyle='#5b4632';c.fillRect(0,GROUND,W,H-GROUND);
  for(const o of course.obstacles){const y=GROUND-o.top,h=o.top-o.bottom;
    if(o.kind==='log'){c.fillStyle='#8a5a32';c.beginPath();c.roundRect(o.x,y,o.w,h,10);c.fill();c.fillStyle='#d9b382';c.beginPath();c.ellipse(o.x+7,y+h/2,6,h/2-2,0,0,7);c.fill()}
    else if(o.kind==='rock'){c.fillStyle='#6f7378';c.beginPath();c.moveTo(o.x,GROUND);c.lineTo(o.x+5,y+10);c.lineTo(o.x+15,y);c.lineTo(o.x+o.w,y+16);c.lineTo(o.x+o.w,GROUND);c.fill()}
    else{const mx=o.x+o.w/2,my=y+h/2,flap=course.t%20<10?-10:6;c.fillStyle='#6b4f3a';
      c.beginPath();c.moveTo(o.x-6,my+flap);c.lineTo(mx,my-4);c.lineTo(o.x+o.w+6,my+flap);c.lineTo(mx,my+10);c.fill();
      c.beginPath();c.ellipse(mx,my,12,h/2,0,0,7);c.fill();c.fillStyle='#ffd34d';c.beginPath();c.arc(mx-5,my-5,4,0,7);c.arc(mx+5,my-5,4,0,7);c.fill()}}
  const alive=foxes.filter(p=>!p.f.dead);
  alive.forEach((p,i)=>{c.globalAlpha=i===alive.length-1?1:.18;fox(c,p.f)});c.globalAlpha=1;
  $('stats').textContent=training
    ?`Generation ${pop.generation} · ${alive.length} of ${NEAT.size} running · ${pop.species.length||1} species · score ${course.t} · record ${record}`
    :`Score ${course.t}${record?` · record ${record}`:''}`}
function fox(c,f){const h=f.duck?22:40,y=GROUND-f.y-h,run=f.y===0&&course.t%12<6;
  c.fillStyle='#e8702a';
  c.beginPath();c.moveTo(FX-14,y+h*.55);c.quadraticCurveTo(FX-44,y+h*.1,FX-36,y+h*.75);c.fill();
  c.beginPath();c.ellipse(FX-2,y+h*.62,18,h*.26,0,0,7);c.fill();
  c.beginPath();c.moveTo(FX+6,y+h*.2);c.lineTo(FX+10,y-2);c.lineTo(FX+16,y+h*.2);c.lineTo(FX+28,y+h*.45);c.lineTo(FX+8,y+h*.6);c.fill();
  c.fillStyle='#fff';c.beginPath();c.arc(FX-35,y+h*.62,5,0,7);c.fill();
  c.fillStyle='#2b1a10';c.fillRect(FX+15,y+h*.3,3,3);
  for(const x of[FX-14,FX+8])c.fillRect(x+(run?4:-2),y+h*.75,5,h*.25)}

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
