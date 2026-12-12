const $=id=>document.getElementById(id),cv=$('world'),ctx=cv.getContext('2d'),W=720,H=300;
let evo=null,stage=0,record=0,reach=0,next=0,line=[],shown=null,creature,follow=true,training=false,speed=1,acc=0,prev=0,cam=0;
ctx.scale(2,2);
function show(i){shown=i;const e=line[i];creature=new Creature(unpack(e.net),e.max,e.stage);cam=-100;
  $('age').max=line.length-1;$('age').value=i;
  const parts=creature.nodes.length,muscles=creature.links.filter(l=>l.muscle).length;
  $('who').textContent=`Generation ${e.gen} · ${parts} part${parts===1?'':'s'}, ${muscles} muscle${muscles===1?'':'s'} · score ${e.score}`}
function start(saved){training=!saved;follow=true;next=0;
  if(saved){evo=null;line=BRAIN;show(line.length-1)}
  else{evo=new Evolution();stage=0;record=0;line=[{gen:1,max:sizeAt(1),stage:0,score:0,net:pack(evo.genomes[0])}];show(0)}
  $('pause').hidden=saved;$('pause').textContent='Pause evolution';status()}
// evolve in the time left over by the animation, one creature at a time
function evolve(ms){const t0=performance.now();
  while(performance.now()-t0<ms){const g=evo.genomes[next],max=sizeAt(evo.generation);const r=evaluate(g,max,stage);g.fitness=r.fitness;reach=Math.max(reach,r.reach);
    if(++next<evo.genomes.length)continue;
    const best=evo.genomes.reduce((a,b)=>b.fitness>a.fitness?b:a);
    if(best.fitness>record*1.08+15){record=best.fitness;line.push({gen:evo.generation,max,stage,score:Math.round(best.fitness),net:pack(best)});$('age').max=line.length-1}
    // crossed the first pit with room to spare: make the pits wider
    if(stage<LAST_STAGE&&reach>COURSE[2].x+COURSE[2].w*PIT_SCALE[stage]+30){stage++;record=0}
    reach=0
    evo.evolve();next=0}
  status()}
function status(){$('stats').textContent=evo?`Evolving generation ${evo.generation} · pits ${Math.round(PIT_SCALE[stage]*100)}% · creature ${next+1} of ${evo.genomes.length} · record ${line[line.length-1].score}`:''}
function draw(){const c=ctx,base=H-50;
  cam+=(creature.middle()-W*.35-cam)*.08;
  const sky=c.createLinearGradient(0,0,0,base);sky.addColorStop(0,'#10243d');sky.addColorStop(1,'#3d6f8e');c.fillStyle=sky;c.fillRect(0,0,W,H);
  c.fillStyle='#ffffff18';for(let i=Math.floor(cam*.3/90)-1;i*90-cam*.3<W+90;i++){const x=i*90-cam*.3;c.beginPath();c.arc(x,60+Math.abs(i*53%90),18+Math.abs(i*31%20),0,7);c.fill()}
  c.fillStyle='#3a2f2a';c.fillRect(0,base,W,H-base);c.fillStyle='#69a05a';c.fillRect(0,base,W,6);
  c.fillStyle='#ffffff60';c.font='11px system-ui';for(let m=Math.floor(cam/100)*100;m<cam+W;m+=100)c.fillText(m/100+' m',m-cam,base+24);
  for(const o of creature.walls){const x=o.x-cam,y=base-o.h;
    if(o.h<0){c.fillStyle='#0d141c';c.fillRect(x,base,o.w,H-base);c.fillStyle='#69a05a';c.fillRect(x-3,base,3,H-base);c.fillRect(x+o.w,base,3,H-base);continue}
    if(!o.hp){c.fillStyle='#8a5a32';c.beginPath();c.roundRect(x,y,o.w,o.h,6);c.fill();continue}
    if(o.left<=0){c.fillStyle='#b4685a';for(let k=0;k<9;k++)c.fillRect(x-14+k*13%46,base-6-k%3*4,8,6);continue}
    c.fillStyle='#b4685a';c.fillRect(x,y,o.w,o.h);c.strokeStyle='#6e3a32';c.lineWidth=1;
    for(let by=y;by<base;by+=12){c.beginPath();c.moveTo(x,by);c.lineTo(x+o.w,by);c.moveTo(x+((by-y)/12%2?5:12),by);c.lineTo(x+((by-y)/12%2?5:12),Math.min(base,by+12));c.stroke()}
    // cracks grow as the wall takes damage
    const hurt=1-o.left/o.hp;c.strokeStyle='#1d0f0c';c.lineWidth=2;
    for(let k=0;k<Math.ceil(hurt*6);k++){const cy=y+12+k*(o.h-24)/6;c.beginPath();c.moveTo(x,cy);c.lineTo(x+7,cy+6);c.lineTo(x+11,cy-3);c.lineTo(x+o.w,cy+5);c.stroke()}}
  const at=n=>[n.x-cam,base-n.y];c.lineCap='round';
  for(const l of creature.links){if(l.brace)continue;c.strokeStyle=l.muscle?`hsl(${350-l.pull*30},75%,${60+l.pull*12}%)`:'#e8e1d4';c.lineWidth=l.muscle?9+l.pull*-3:7;
    c.beginPath();c.moveTo(...at(creature.nodes[l.a]));c.lineTo(...at(creature.nodes[l.b]));c.stroke()}
  creature.nodes.forEach((n,i)=>{const[x,y]=at(n);c.fillStyle=i?'#f3ead9':'#ffd34d';c.beginPath();c.arc(x,y,RADIUS,0,7);c.fill()});
  // the first ball carries the eye
  const[x,y]=at(creature.nodes[0]);c.fillStyle='#14202e';c.beginPath();c.arc(x+2,y-1,2.6,0,7);c.fill()}
$('age').oninput=()=>{follow=false;show(+$('age').value)};
$('latest').onclick=()=>{follow=true;show(line.length-1)};
$('fast').onclick=()=>{speed={1:2,2:5,5:1}[speed];$('fast').textContent=`Speed ${speed}×`};
$('fresh').onclick=()=>start(false);$('pre').onclick=()=>start(true);
$('pause').onclick=()=>{training=!training;$('pause').textContent=training?'Pause evolution':'Resume evolution'};
function frame(now){acc+=Math.min(50,now-prev)*60/1000*speed;prev=now;
  while(acc>=1){acc--;creature.step();
    // replay over: move on to the newest creature, or run the same one again
    if(creature.t>=STEPS||creature.fell&&creature.t>creature.fellAt+90||creature.nodes.length===1&&creature.t>120){show(follow?line.length-1:shown);acc=0}}
  draw();if(training&&evo)evolve(20);requestAnimationFrame(frame)}
start(true);requestAnimationFrame(frame);
