// NEAT (NeuroEvolution of Augmenting Topologies): networks evolve their weights and their shape.
// A genome is a list of connection genes. Nodes 0..ni-1 are inputs, ni is a bias, then the outputs;
// hidden nodes are added by mutation.
const NEAT={size:150,survive:.3,mutateWeights:.8,addConnection:.08,addNode:.04,stagnation:15,species:8};

class Genome{
  constructor(conns,order){this.conns=conns;this.order=order;this.fitness=0;this.plan=null}
  copy(){return new Genome(this.conns.map(c=>({...c})),this.order.slice())}
}

class Population{
  constructor(ni,no){this.ni=ni;this.no=no;this.first=ni+1+no;this.nextNode=this.first;
    // the same new structure gets the same id in every genome, so genes can be lined up
    this.innov=new Map();this.splits=new Map();this.species=[];this.threshold=1.5;this.generation=1;
    const outputs=[...Array(no)].map((_,i)=>ni+1+i);
    this.genomes=[...Array(NEAT.size)].map(()=>{const conns=[];
      for(let i=0;i<=ni;i++)for(const o of outputs)conns.push({from:i,to:o,w:Math.random()*4-2,on:true,id:this.id(i,o)});
      // order: hidden nodes and outputs, each one after everything that feeds it
      return new Genome(conns,outputs.slice())})}
  id(from,to){const k=from+'>'+to;if(!this.innov.has(k))this.innov.set(k,this.innov.size);return this.innov.get(k)}

  // ---- mutation ----
  mutate(g){
    if(Math.random()<NEAT.mutateWeights)for(const c of g.conns){
      if(Math.random()<.1)c.w=Math.random()*4-2;else c.w+=(Math.random()*2-1)*.4}
    if(Math.random()<NEAT.addConnection)this.addConnection(g);
    if(Math.random()<NEAT.addNode)this.addNode(g);
    g.plan=null;return g}
  addConnection(g){
    const sources=[...Array(this.ni+1).keys(),...g.order];
    for(let tries=0;tries<20;tries++){
      const from=sources[Math.random()*sources.length|0],to=g.order[Math.random()*g.order.length|0];
      const a=g.order.indexOf(from),b=g.order.indexOf(to);
      // no loops (only forward in the order), no duplicates, nothing out of an output
      if((a>=0&&a>=b)||(from>this.ni&&from<this.first))continue;
      if(g.conns.some(c=>c.from===from&&c.to===to))continue;
      g.conns.push({from,to,w:Math.random()*4-2,on:true,id:this.id(from,to)});return}}
  addNode(g){
    const on=g.conns.filter(c=>c.on);if(!on.length)return;
    const old=on[Math.random()*on.length|0];
    if(!this.splits.has(old.id))this.splits.set(old.id,this.nextNode++);
    const n=this.splits.get(old.id);if(g.order.includes(n))return;
    old.on=false;
    g.conns.push({from:old.from,to:n,w:1,on:true,id:this.id(old.from,n)});
    g.conns.push({from:n,to:old.to,w:old.w,on:true,id:this.id(n,old.to)});
    g.order.splice(g.order.indexOf(old.to),0,n)}

  // ---- crossover: matching genes from either parent, the rest from the fitter one ----
  cross(a,b){if(b.fitness>a.fitness)[a,b]=[b,a];
    const other=new Map(b.conns.map(c=>[c.id,c])),child=a.copy();
    for(const c of child.conns){const d=other.get(c.id);if(d&&Math.random()<.5)c.w=d.w}
    return child}

  // ---- species: similar networks compete mostly among themselves ----
  distance(a,b){const other=new Map(b.conns.map(c=>[c.id,c]));let same=0,diff=0;
    for(const c of a.conns){const d=other.get(c.id);if(d){same++;diff+=Math.abs(c.w-d.w)}}
    const apart=a.conns.length+b.conns.length-2*same;
    return apart/Math.max(1,a.conns.length,b.conns.length)*4+(same?diff/same*.6:0)}

  // call after every genome has a fitness
  evolve(){
    for(const s of this.species)s.members=[];
    for(const g of this.genomes){let s=this.species.find(s=>this.distance(g,s.leader)<this.threshold);
      if(!s)this.species.push(s={leader:g,members:[],best:0,stale:0});s.members.push(g)}
    this.species=this.species.filter(s=>s.members.length);
    this.threshold=Math.max(.3,this.threshold+(this.species.length>NEAT.species?.15:-.15));
    for(const s of this.species){s.members.sort((a,b)=>b.fitness-a.fitness);const top=s.members[0].fitness;
      if(top>s.best){s.best=top;s.stale=0}else s.stale++;s.leader=s.members[0]}
    // drop species that stopped improving, but always keep the strongest one
    this.species.sort((a,b)=>b.members[0].fitness-a.members[0].fitness);
    this.species=this.species.filter((s,i)=>i===0||s.stale<NEAT.stagnation);
    // fitness sharing: a species gets children in proportion to its average, not its size
    const avg=this.species.map(s=>s.members.reduce((t,g)=>t+g.fitness,0)/s.members.length),total=avg.reduce((a,b)=>a+b,0)||1;
    const next=[this.species[0].members[0].copy()];
    this.species.forEach((s,i)=>{const kids=Math.round(avg[i]/total*NEAT.size),
        pool=s.members.slice(0,Math.max(1,Math.ceil(s.members.length*NEAT.survive))),
        pick=()=>pool[Math.random()*pool.length|0];
      for(let k=0;k<kids&&next.length<NEAT.size;k++)
        next.push(k===0&&s.members.length>4?s.members[0].copy():this.mutate(this.cross(pick(),pick())))});
    while(next.length<NEAT.size)next.push(this.mutate(this.species[0].members[0].copy()));
    this.genomes=next;this.generation++}
}

// run a genome: inputs -> one value between -1 and 1 for every node
function activate(g,inputs,ni,no){
  if(!g.plan){g.plan={};for(const n of g.order)g.plan[n]=g.conns.filter(c=>c.on&&c.to===n)}
  const v=g.values||(g.values={});for(let i=0;i<ni;i++)v[i]=inputs[i];v[ni]=1;
  for(const n of g.order){let z=0;for(const c of g.plan[n])z+=(v[c.from]||0)*c.w;v[n]=Math.tanh(z)}
  const out=[];for(let i=0;i<no;i++)out.push(v[ni+1+i]);return out}

if(typeof module!=='undefined')module.exports={NEAT,Genome,Population,activate};
