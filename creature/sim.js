// A creature is two NEAT networks: one grows the body, one drives the muscles.
const GROUND=0,CELL=22,RADIUS=7,STEPS=1200,SUB=2,DT=1/60/SUB,MAXNODES=18,PART_COST=1,JUMP_BONUS=3,CONTACT_COST=25;
// the pits start narrow and widen, stage by stage, as creatures learn to cross them
const PIT_SCALE=[.3,.4,.5,.6,.7,.8,.9,1],LAST_STAGE=PIT_SCALE.length-1;
// obstacles along the course; a wall breaks when it is hit hard enough, often enough; a negative height is a pit
const COURSE=[{x:260,w:22,h:16},{x:520,w:40,h:30},{x:620,w:70,h:-60},{x:800,w:18,h:90,hp:250},{x:1080,w:40,h:46},{x:1190,w:110,h:-60},{x:1360,w:18,h:120,hp:800}];
// triangular grid around the first ball: the places where a body part may grow
const SPOTS=[];for(let q=-3;q<=3;q++)for(let r=-3;r<=3;r++){const s=-q-r;if(Math.abs(s)<=3)SPOTS.push({q,r,x:(q+r/2),y:r*.866,d:(Math.abs(q)+Math.abs(r)+Math.abs(s))/2})}
SPOTS.sort((a,b)=>a.d-b.d||a.y-b.y||a.x-b.x);
const NEXT=[[1,0],[-1,0],[0,1],[0,-1],[1,-1],[-1,1]];

// the body network is asked about every place and every link
// the allowed size starts at a few parts and rises with the generations
function grow(genome,max=MAXNODES){const ask=(x,y)=>activate(genome.body,[x/3,Math.abs(x)/3,y/3,Math.hypot(x,y)/3],4,3);
  const nodes=[{x:0,y:0,q:0,r:0}],at={'0,0':0},links=[];
  for(const p of SPOTS){if(!p.d||nodes.length>=max)continue;
    // a part can only grow next to one that is already there
    if(!NEXT.some(([a,b])=>(p.q+a)+','+(p.r+b) in at))continue;
    if(ask(p.x,p.y)[0]<=0)continue;
    at[p.q+','+p.r]=nodes.length;nodes.push({x:p.x,y:p.y,q:p.q,r:p.r})}
  nodes.forEach((n,i)=>{for(const[a,b]of NEXT){const j=at[(n.q+a)+','+(n.r+b)];if(j===undefined||j<=i)continue;
      const m=nodes[j],o=ask((n.x+m.x)/2,(n.y+m.y)/2);links.push({a:i,b:j,muscle:o[1]>0,phase:o[2]*Math.PI})}});
  // weak braces keep thin limbs from folding up
  const near=nodes.map(()=>new Set());for(const l of links){near[l.a].add(l.b);near[l.b].add(l.a)}
  const braces=[];for(let i=0;i<nodes.length;i++)for(let j=i+1;j<nodes.length;j++)if(!near[i].has(j)&&[...near[i]].some(k=>near[k].has(j)))braces.push({a:i,b:j,brace:true});
  return{nodes,links:links.concat(braces)}}

class Creature{
  constructor(genome,max,stage=LAST_STAGE){this.genome=genome;const body=grow(genome,max);
    const low=Math.min(...body.nodes.map(n=>n.y*CELL));
    this.nodes=body.nodes.map(n=>({x:n.x*CELL,y:n.y*CELL-low+RADIUS,vx:0,vy:0,touch:0,bx:n.x/3,by:n.y/3}));
    this.links=body.links.map(l=>{const a=this.nodes[l.a],b=this.nodes[l.b];return{...l,len:Math.hypot(a.x-b.x,a.y-b.y),pull:0,want:0}});
    this.walls=COURSE.map(o=>({...o,w:o.h<0?o.w*PIT_SCALE[stage]:o.w,left:o.hp}));this.lift=0;this.contact=0;this.pits=this.walls.filter(o=>o.h<0);this.fell=false;this.fellAt=0;this.t=0;this.best=this.middle();this.start=this.best;this.broken=0;this.damage=0}
  middle(){let s=0;for(const n of this.nodes)s+=n.x;return s/this.nodes.length}
  ahead(x){return this.walls.find(o=>o.x+o.w>x&&!(o.hp&&o.left<=0))}
  // one frame of 1/60 s
  step(){const N=this.nodes;
    if(this.t%4===0){const mx=this.middle(),o=this.ahead(mx);
      for(const l of this.links){if(!l.muscle)continue;const a=N[l.a],b=N[l.b],clock=this.t/60*Math.PI*3+l.phase;
        l.want=activate(this.genome.brain,[(a.bx+b.bx)/2,(a.by+b.by)/2,Math.sin(clock),Math.cos(clock),a.touch||b.touch?1:0,Math.min(1,(a.y+b.y)/200),o?Math.min(2,(o.x-mx)/100):2,o?o.h/60:0],8,1)[0]}}
    // muscles cannot jump to a new length at once
    for(const l of this.links)if(l.muscle)l.pull+=Math.max(-.12,Math.min(.12,l.want-l.pull));
    for(let s=0;s<SUB;s++){
      for(const l of this.links){const a=N[l.a],b=N[l.b],dx=b.x-a.x,dy=b.y-a.y,d=Math.hypot(dx,dy)||1,ux=dx/d,uy=dy/d;
        const len=l.len*(1+.4*l.pull),k=l.brace?60:900,c=l.brace?2:14,f=(k*(d-len)+c*((b.vx-a.vx)*ux+(b.vy-a.vy)*uy))*DT;
        a.vx+=f*ux;a.vy+=f*uy;b.vx-=f*ux;b.vy-=f*uy}
      for(const n of N){n.vy-=700*DT;n.vx*=.9995;n.vy*=.9995;
        const v=Math.hypot(n.vx,n.vy);if(v>600){n.vx*=600/v;n.vy*=600/v}
        n.x+=n.vx*DT;n.y+=n.vy*DT;n.touch=0;
        if(n.y<GROUND+RADIUS&&!this.pits.some(o=>n.x>o.x&&n.x<o.x+o.w)){n.y=GROUND+RADIUS;n.touch=1;if(n.vy<0)n.vy=0;n.vx*=.8}
        for(const o of this.walls){if(o.h<0||o.hp&&o.left<=0)continue;
          const l=o.x-RADIUS,r=o.x+o.w+RADIUS,top=o.h+RADIUS;if(n.x<=l||n.x>=r||n.y>=top)continue;
          // push out by the shortest way: left, right or up
          const left=n.x-l,right=r-n.x,up=top-n.y;
          if(up<left&&up<right){n.y=top;n.touch=1;if(n.vy<0)n.vy=0;n.vx*=.9}
          else{const side=left<right?-1:1;n.x=side<0?l:r;const hit=-n.vx*side;
            if(o.hp&&hit>35){const dealt=Math.min(o.left,hit-35);o.left-=dealt;this.damage+=dealt/o.hp;if(o.left<=0)this.broken++}
            if(hit>0)n.vx=-n.vx*.3}}}}
    for(const n of N)this.contact+=n.touch;
    this.t++;this.best=Math.max(this.best,this.middle());
    // near a pit, reward every pixel the lowest part rises above the ground
    const m=this.middle();for(const o of this.pits)if(m>o.x-80&&m<o.x+o.w)this.lift=Math.max(this.lift,Math.min(40,Math.min(...N.map(n=>n.y))-RADIUS));
    if(!this.fell&&N.reduce((s,n)=>s+n.y,0)/N.length<0){this.fell=true;this.fellAt=this.t}}
  // distance covered, plus a bonus for damaging walls, minus a little for every part
  get fitness(){return Math.max(0,this.best-this.start)+this.damage*120+JUMP_BONUS*this.lift-this.nodes.length*PART_COST-CONTACT_COST*this.contact/Math.max(1,this.t)}
  get reach(){return Math.max(0,this.best-this.start)}
}

// ---- evolution: NEAT on the two networks together ----
class Pair{constructor(body,brain){this.body=body;this.brain=brain;this.fitness=0}copy(){return new Pair(this.body.copy(),this.brain.copy())}}
class Evolution extends Population{
  constructor(){super(1,1);this.bodies=new Population(4,3);this.brains=new Population(8,1);
    // creatures start as a single ball: growing is something to be discovered
    for(const g of this.bodies.genomes)for(const c of g.conns){c.w*=.5;if(c.from===4&&c.to===5)c.w=-1}
    this.genomes=this.bodies.genomes.map((b,i)=>new Pair(b,this.brains.genomes[i]));this.threshold=1.5}
  mutate(g){this.bodies.mutate(g.body);this.brains.mutate(g.brain);return g}
  cross(a,b){if(b.fitness>a.fitness)[a,b]=[b,a];a.body.fitness=a.brain.fitness=1;b.body.fitness=b.brain.fitness=0;
    return new Pair(this.bodies.cross(a.body,b.body),this.brains.cross(a.brain,b.brain))}
  distance(a,b){return(this.bodies.distance(a.body,b.body)+this.brains.distance(a.brain,b.brain))/2}
}
const sizeAt=generation=>Math.min(MAXNODES,3+Math.floor(generation/3));
// returns the fitness and how far the creature got
function evaluate(genome,max,stage){const c=new Creature(genome,max,stage);
  if(c.nodes.length===1)return{fitness:0,reach:0};let mark=0;
  for(let i=0;i<STEPS;i++){c.step();if(c.fell)break;
    // give up on creatures that have stopped getting anywhere
    if(i%360===359){const now=c.best+c.damage*100;if(now-mark<8)break;mark=now}}return Number.isFinite(c.fitness)?{fitness:c.fitness,reach:c.reach}:{fitness:0,reach:0}}
// genomes as plain data, to save them
const pack=g=>[g.body,g.brain].map(n=>({o:n.order,c:n.conns.filter(c=>c.on).map(c=>[c.from,c.to,c.w])}));
const unpack=d=>{const[body,brain]=d.map(n=>new Genome(n.c.map(([from,to,w])=>({from,to,w,on:true,id:0})),n.o));return new Pair(body,brain)};
if(typeof module!=='undefined')module.exports={Creature,Evolution,evaluate,sizeAt,pack,unpack,COURSE,PIT_SCALE,LAST_STAGE};
