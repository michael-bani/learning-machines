import{BRAINS,JOINTS}from'./brain.js';
const MUJOCO='https://cdn.jsdelivr.net/npm/@mujoco/mujoco@4.1.0/mujoco.js';
const $=id=>document.getElementById(id),cv=$('view'),g=cv.getContext('2d');
let mj;
try{mj=await(await import(MUJOCO)).default()}catch(e){$('state').textContent='The physics engine could not load. Check the connection and reload.';throw e}
let model,data,N,joint,qadr,vadr,lo,hi,vel,grip,goal,cube,cubeGeom,hand,cubeQ,cubeV,handGeom,partOf,palm;
const loaded={};
async function setup(file,arm){
  if(!loaded[file])loaded[file]=await(await fetch(file)).text();
  model=mj.MjModel.from_xml_string(loaded[file]);data=new mj.MjData(model);
  const id=(type,name)=>mj.mj_name2id(model,type.value,name),OBJ=mj.mjtObj;
  N=model.nu;
  joint=Array.from({length:N},(_,i)=>model.actuator_trnid[2*i]);
  qadr=joint.map(j=>model.jnt_qposadr[j]);vadr=joint.map(j=>model.jnt_dofadr[j]);
  lo=joint.map(j=>model.jnt_range[2*j]);hi=joint.map(j=>model.jnt_range[2*j+1]);
  vel=joint.map((_,i)=>i<4?arm:i<6?2.5:4);
  grip=id(OBJ.mjOBJ_SITE,'presa');goal=id(OBJ.mjOBJ_SITE,'meta');cube=id(OBJ.mjOBJ_BODY,'cubo');cubeGeom=id(OBJ.mjOBJ_GEOM,'cubo');hand=id(OBJ.mjOBJ_BODY,'mano');
  cubeQ=model.jnt_qposadr[model.body_jntadr[cube]];cubeV=model.jnt_dofadr[model.body_jntadr[cube]];
  const fingers=['indice','medio','anulare','mignolo','pollice'].map(n=>id(OBJ.mjOBJ_BODY,n));
  palm=id(OBJ.mjOBJ_GEOM,'palmo');handGeom=new Set();partOf=new Array(model.ngeom).fill(0);
  for(let i=0;i<model.ngeom;i++)for(let b=model.geom_bodyid[i];b;b=model.body_parentid[b]){
    if(b===hand)handGeom.add(i);const f=fingers.indexOf(b);if(f>=0)partOf[i]=f+1}
  partOf[palm]=6;
}

// the trained networks: two tanh layers, then four scores per joint
class Net{
  constructor(b64,nobs,nh){const w=new Float32Array(Uint8Array.from(atob(b64),c=>c.charCodeAt(0)).buffer);let p=0;
    this.layers=[[nobs,nh],[nh,nh],[nh,4*N]].map(([ni,no])=>{const W=w.subarray(p,p+=ni*no),b=w.subarray(p,p+=no);return{ni,no,W,b}})}
  act(x){let v=x;this.layers.forEach((l,n)=>{const out=new Float32Array(l.no);
      for(let j=0;j<l.no;j++){let z=l.b[j];for(let i=0;i<l.ni;i++)z+=l.W[j*l.ni+i]*v[i];out[j]=n<2?Math.tanh(z):z}v=out});
    return Array.from({length:N},(_,i)=>{let k=0;for(let j=1;j<4;j++)if(v[4*i+j]>v[4*i+k])k=j;return k})}
}

let ready=false,running=true,speed=1,moveGoal=false,TURNS=60,tenuta=0,target=[],turn=0,action=new Array(N).fill(1),reached=false,tries=0,wins=0,task,brain;
const touching=()=>{const c=data.contact;for(let i=0;i<data.ncon;i++){const k=c.get(i),a=k.geom1,b=k.geom2;k.delete();
  if(a===cubeGeom&&handGeom.has(b)||b===cubeGeom&&handGeom.has(a)){c.delete?.();return true}}c.delete?.();return false};
const at=(arr,i)=>[arr[3*i],arr[3*i+1],arr[3*i+2]];
function observe(){const m=at(data.site_xpos,grip),c=at(data.xpos,cube),t=at(data.site_xpos,goal),q=data.qpos,v=data.qvel;
  return[...qadr.map(a=>q[a]),...vadr.map(a=>v[a]*.1),...qadr.map((a,i)=>target[i]-q[a]),...m,...c,
    ...c.map((x,i)=>x-m[i]),...t.map((x,i)=>x-c[i]),data.cvel[6*cube+3],data.cvel[6*cube+4],data.cvel[6*cube+5],touching()?1:0]}
function observeBall(){const X=data.xmat,H=9*hand,col=k=>[X[H+k],X[H+3+k],X[H+6+k]],R=v=>[0,1,2].map(r=>X[H+3*r]*v[0]+X[H+3*r+1]*v[1]+X[H+3*r+2]*v[2]);
  const o=at(data.xpos,hand),off=R([.055,0,-.04]),c=[o[0]+off[0],o[1]+off[1],o[2]+off[2]],p=at(data.xpos,cube),d=[p[0]-c[0],p[1]-c[1],p[2]-c[2]],q=data.qpos,v=data.qvel;
  const contacts=[0,0,0,0,0,0];const C=data.contact;
  for(let i=0;i<data.ncon;i++){const k=C.get(i),a=k.geom1,b=k.geom2;k.delete();
    if(a===cubeGeom&&partOf[b])contacts[partOf[b]-1]=1;else if(b===cubeGeom&&partOf[a])contacts[partOf[a]-1]=1}
  C.delete?.();
  const n=col(2),x=col(0);
  return{obs:[...qadr.map(a=>q[a]),...vadr.map(a=>v[a]*.1),...qadr.map((a,i)=>target[i]-q[a]),...c,...p,...d,
    ...[0,1,2].map(k=>10*(d[0]*col(k)[0]+d[1]*col(k)[1]+d[2]*col(k)[2])),v[cubeV],v[cubeV+1],v[cubeV+2],-n[0],-n[1],-n[2],...x,...contacts,turn/100],
    d,p,c,up:-n[2],touch:contacts.some(Boolean)}}
const rand=(a,b)=>a+Math.random()*(b-a);
function reset(){mj.mj_resetData(model,data);const q=data.qpos,start=[0,-.3,0,1,.3,0];
  qadr.forEach((a,i)=>q[a]=Math.max(lo[i],Math.min(hi[i],(start[i]||0)+(task.id==='pick'?rand(-.05,.05):0)))+(task.id==='pick'?0:rand(-.05,.05)));
  if(task.id==='pick'){const a=rand(-.6,.6),d=rand(.34,.46);q[cubeQ]=d*Math.cos(a);q[cubeQ+1]=d*Math.sin(a);q[cubeQ+2]=.029;model.site_pos[3*goal+2]=-1;
    target=qadr.map(a=>q[a]);mj.mj_forward(model,data);turn=0;reached=false;tenuta=0;return}
  const a=rand(-.7,.7),d=rand(.32,.48);q[cubeQ]=d*Math.cos(a);q[cubeQ+1]=d*Math.sin(a);q[cubeQ+2]=.026;
  let x,y;do{const b=rand(-.9,.9),p=rand(.3,.48);x=p*Math.cos(b);y=p*Math.sin(b)}while(Math.hypot(x-q[cubeQ],y-q[cubeQ+1])<.12);
  model.site_pos[3*goal]=x;model.site_pos[3*goal+1]=y;
  target=qadr.map(a=>q[a]);mj.mj_forward(model,data);turn=0;reached=false}
let sub=0;
// one physics step; the network decides every 20 steps, exactly as in training
function tick(){
  const q=data.qpos;
  if(sub===0){action=brain.act(task.id==='pick'?observeBall().obs:observe());if(task.hold)action.forEach((k,i)=>{if(k===1)target[i]=q[qadr[i]]})}
  if(sub%4===0){const ctrl=data.ctrl;for(let i=0;i<N;i++){const p=q[qadr[i]],dir=action[i]===2?1:action[i]===3?-1:0;
      let t=target[i]+dir*vel[i]*model.opt.timestep*4;
      t=Math.min(Math.max(t,Math.max(lo[i],p-.4)),Math.min(hi[i],p+.4));
      target[i]=action[i]===0?p:t;ctrl[i]=target[i]}}
  mj.mj_step(model,data);
  if(++sub===20){sub=0;mj.mj_forward(model,data);turn++;
    const c=at(data.xpos,cube),t=at(data.site_xpos,goal);
    if(task.id==='pick'){const s=observeBall(),held=Math.hypot(...s.d)<.05&&s.touch&&s.p[2]-.028>.08&&s.up>.8&&s.p[2]-s.c[2]>-.015;
      tenuta=held?tenuta+1:0;if(tenuta>=10)reached=true}
    else if(task.id==='push'?Math.hypot(c[0]-t[0],c[1]-t[1])<.05:touching())reached=true;
    show();
    if(turn>=TURNS||Math.hypot(c[0],c[1])>.8){tries++;if(reached)wins++;reset()}}
}

/* drawing: a small 3D projection on the 2D canvas */
let yaw=-.87,pitch=.55;const DIST=1.15,LOOK=[.24,0,.14],F=1.55*960/1.4;
const sub3=(a,b)=>[a[0]-b[0],a[1]-b[1],a[2]-b[2]],add=(a,b,s=1)=>[a[0]+b[0]*s,a[1]+b[1]*s,a[2]+b[2]*s],dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
function camera(){const f=[-Math.cos(pitch)*Math.cos(yaw),-Math.cos(pitch)*Math.sin(yaw),-Math.sin(pitch)],r=[-Math.sin(yaw),Math.cos(yaw),0],
  u=[r[1]*f[2]-r[2]*f[1],r[2]*f[0]-r[0]*f[2],r[0]*f[1]-r[1]*f[0]];return{f,r,u,eye:add(LOOK,f,-DIST)}}
let cam;
const project=p=>{const v=sub3(p,cam.eye),z=dot(v,cam.f);return{x:480+F*dot(v,cam.r)/z,y:400-F*dot(v,cam.u)/z,z}};
const shade=(rgb,k)=>`rgb(${rgb.map(v=>Math.round(Math.min(255,v*k))).join()})`;
function polygon(pts,fill){g.beginPath();pts.forEach((p,i)=>i?g.lineTo(p.x,p.y):g.moveTo(p.x,p.y));g.closePath();g.fillStyle=fill;g.fill()}
const ring=(c,r)=>Array.from({length:32},(_,i)=>project([c[0]+r*Math.cos(i*Math.PI/16),c[1]+r*Math.sin(i*Math.PI/16),c[2]]));
const LIGHT=[.35,-.45,.82];
function draw(){cam=camera();g.fillStyle='#1b2028';g.fillRect(0,0,960,800);
  polygon(ring([0,0,0],.62),'#343b47');
  g.strokeStyle='#4a5261';g.lineWidth=2;for(const r of[.3,.5]){const p=ring([0,0,0],r);g.beginPath();p.forEach((q,i)=>i?g.lineTo(q.x,q.y):g.moveTo(q.x,q.y));g.closePath();g.stroke()}
  if(task.id==='push')polygon(ring(at(data.site_xpos,goal),.048),'#35c76f');
  const items=[],xp=data.geom_xpos,xm=data.geom_xmat;
  for(let i=1;i<model.ngeom;i++){const c=at(xp,i),m=xm.slice(9*i,9*i+9),s=at(model.geom_size,i),type=model.geom_type[i];
    const col=i===cubeGeom?(task.id==='pick'?[235,85,70]:[55,150,240]):handGeom.has(i)&&type===3?[232,184,150]:[200,204,214];
    const axis=k=>[m[k],m[3+k],m[6+k]];
    // shadow on the floor
    g.fillStyle='#00000030';const sh=project([c[0],c[1],0]),rs=F*Math.max(s[0],.012)/sh.z;g.beginPath();g.ellipse(sh.x,sh.y,rs*1.4,rs*.8,0,0,7);g.fill();
    if(type===6){const ax=[0,1,2].map(axis);
      for(let k=0;k<3;k++)for(const sign of[-1,1]){const n=ax[k].map(v=>v*sign),fc=add(c,n,s[k]);
        if(dot(n,sub3(cam.eye,fc))<=0)continue;const a=(k+1)%3,b=(k+2)%3;
        const pts=[[1,1],[-1,1],[-1,-1],[1,-1]].map(([p,q])=>project(add(add(fc,ax[a],p*s[a]),ax[b],q*s[b])));
        items.push({z:project(fc).z,paint:()=>polygon(pts,shade(col,.62+.42*Math.max(0,dot(n,LIGHT))))})}
    }else{const r=s[0],h=type===2?0:s[1],z=axis(2),n=1;
      for(let k=0;k<n;k++){const a=project(add(c,z,-h+2*h*k/n)),b=project(add(c,z,-h+2*h*(k+1)/n)),mid=(a.z+b.z)/2,w=2*F*r/mid;
        items.push({z:mid,paint:()=>{g.lineCap='round';
          for(const[kw,ks,off]of[[1,.7,0],[.72,.9,.08],[.34,1.08,.17]]){g.strokeStyle=shade(col,ks);g.lineWidth=w*kw;g.beginPath();g.moveTo(a.x+w*off*.4,a.y-w*off);g.lineTo(b.x+w*off*.4+.01,b.y-w*off);g.stroke()}}})}}
  }
  items.sort((a,b)=>b.z-a.z).forEach(i=>i.paint())}

const NAMES={spalla_rotazione:'shoulder turn',spalla_alzata:'shoulder lift',braccio_torsione:'arm twist',gomito:'elbow',polso_piega:'wrist bend',polso_rotazione:'wrist turn'};
const FINGERS={indice:'index',medio:'middle',anulare:'ring',mignolo:'little',pollice:'thumb'},PARTS={base:'base',mezzo:'middle',punta:'tip',opposizione:'across'};
const names=JOINTS.map(n=>NAMES[n]||FINGERS[n.split('_')[0]]+' '+PARTS[n.split('_')[1]]);
const cells=names.map(n=>{const d=document.createElement('div');d.innerHTML=`<span>${n}</span><b></b>`;$('joints').append(d);return d.lastChild});
const STATES=['relax','hold','contract','extend'];
function show(){cells.forEach((c,i)=>c.textContent=STATES[action[i]]);
  $('state').textContent=reached?task.done:task.goal;
  $('stats').textContent=`Attempts: ${tries} · successful: ${wins}${tries?` (${Math.round(100*wins/tries)}%)`:''} · turn ${turn}/${TURNS}`}

const TASKS={touch:{label:'Touch the cube',goal:'Goal: touch the blue cube',done:'Cube touched',file:'braccio.xml',arm:1.5,nobs:82,nh:128,turns:60,hold:true},
  push:{label:'Push to the circle',goal:'Goal: push the cube onto the green circle',done:'Cube on the circle',file:'braccio.xml',arm:1.5,nobs:82,nh:128,turns:60,hold:true},
  pick:{label:'Pick up the ball',goal:'Goal: pick up the ball, turn the hand over and keep it on the palm',done:'Ball held on the palm',file:'ball.xml',arm:.7,nobs:94,nh:256,turns:100,hold:false}};
async function choose(k){task={id:k,...TASKS[k]};ready=false;await setup(task.file,task.arm);TURNS=task.turns;
  brain=new Net(BRAINS[k],task.nobs,task.nh);tries=wins=0;sub=0;reset();ready=true;
  for(const b of $('tasks').children)b.setAttribute('aria-pressed',b.dataset.k===k);
  $('place').hidden=k!=='push';if(k!=='push'){moveGoal=false;label()}show()}
for(const k in BRAINS){const b=document.createElement('button');b.textContent=TASKS[k].label;b.dataset.k=k;b.onclick=()=>choose(k);$('tasks').append(b)}

const label=()=>{$('place').textContent=`Tap moves: ${moveGoal?'circle':'cube'}`;$('place').setAttribute('aria-pressed',moveGoal)};
$('run').onclick=()=>{running=!running;$('run').textContent=running?'Pause':'Resume'};
$('speed').onclick=()=>{speed=speed===1?3:speed===3?.25:1;$('speed').textContent=`Speed ${speed}×`};
$('again').onclick=()=>{sub=0;reset();show()};
$('place').onclick=()=>{moveGoal=!moveGoal;label()};

// drag rotates the view, a tap moves the cube (or the circle) to that spot on the floor
let down=null;
cv.onpointerdown=e=>{down={x:e.clientX,y:e.clientY,px:e.clientX,py:e.clientY,drag:false};cv.setPointerCapture(e.pointerId)};
cv.onpointermove=e=>{if(!down)return;if(Math.hypot(e.clientX-down.x,e.clientY-down.y)>6)down.drag=true;
  if(down.drag){yaw-=(e.clientX-down.px)*.008;pitch=Math.max(.12,Math.min(1.45,pitch+(e.clientY-down.py)*.008))}down.px=e.clientX;down.py=e.clientY};
cv.onpointerup=e=>{if(down&&!down.drag){const b=cv.getBoundingClientRect(),x=(e.clientX-b.left)*960/b.width-480,y=400-(e.clientY-b.top)*800/b.height;
    const dir=add(add(cam.f,cam.r,x/F),cam.u,y/F),k=-cam.eye[2]/dir[2];
    if(k>0){let[px,py]=add(cam.eye,dir,k);const d=Math.hypot(px,py),c=Math.max(.2,Math.min(.5,d))/d;px*=c;py*=c;
      if(moveGoal){model.site_pos[3*goal]=px;model.site_pos[3*goal+1]=py}else{const q=data.qpos,v=data.qvel,a=model.jnt_dofadr[model.body_jntadr[cube]];
        q[cubeQ]=px;q[cubeQ+1]=py;q[cubeQ+2]=task.id==='pick'?.029:.026;q[cubeQ+3]=1;q[cubeQ+4]=q[cubeQ+5]=q[cubeQ+6]=0;for(let i=0;i<6;i++)v[a+i]=0}
      mj.mj_forward(model,data);turn=0;reached=false}}down=null};
cv.onpointercancel=()=>down=null;

await choose(Object.keys(BRAINS)[0]);
let last=performance.now(),owed=0;
function loop(now){const dt=Math.min(.05,(now-last)/1000);last=now;
  if(running&&ready){owed+=dt*speed/model.opt.timestep;for(;owed>=1;owed--)tick()}
  if(ready)draw();requestAnimationFrame(loop)}
requestAnimationFrame(loop);
