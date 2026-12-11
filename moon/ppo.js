// Proximal Policy Optimization with discrete actions, in plain JavaScript.
// Two small networks: the actor picks actions, the critic judges states.

// a network: inputs -> hidden (tanh) -> hidden (tanh) -> outputs
class MLP{
  constructor(sizes,outScale=1){this.sizes=sizes;let n=0;this.off=[];
    for(let l=0;l<sizes.length-1;l++){this.off.push(n);n+=(sizes[l]+1)*sizes[l+1]}
    this.w=new Float32Array(n);this.g=new Float32Array(n);this.m=new Float32Array(n);this.v=new Float32Array(n);this.t=0;
    this.h=sizes.map(s=>new Float32Array(s));this.d=sizes.map(s=>new Float32Array(s));
    for(let l=0;l<sizes.length-1;l++){const ni=sizes[l],no=sizes[l+1],k=Math.sqrt(3/ni)*(l===sizes.length-2?outScale:1);
      for(let i=0;i<ni*no;i++)this.w[this.off[l]+i]=(Math.random()*2-1)*k}}
  forward(x){const{w,h,sizes,off}=this;h[0].set(x);
    for(let l=0;l<sizes.length-1;l++){const ni=sizes[l],no=sizes[l+1],a=h[l],b=h[l+1],bias=off[l]+ni*no;
      for(let j=0,p=off[l];j<no;j++,p+=ni){let z=w[bias+j];for(let i=0;i<ni;i++)z+=w[p+i]*a[i];b[j]=l<sizes.length-2?Math.tanh(z):z}}
    return h[sizes.length-1]}
  // dOut: gradient of the loss on each output; call right after forward
  backward(dOut){const{w,g,h,d,sizes,off}=this;d[sizes.length-1].set(dOut);
    for(let l=sizes.length-2;l>=0;l--){const ni=sizes[l],no=sizes[l+1],a=h[l],db=d[l+1],da=d[l],bias=off[l]+ni*no;da.fill(0);
      for(let j=0,p=off[l];j<no;j++,p+=ni){const e=db[j];g[bias+j]+=e;for(let i=0;i<ni;i++){g[p+i]+=e*a[i];da[i]+=e*w[p+i]}}
      if(l>0)for(let i=0;i<ni;i++)da[i]*=1-a[i]*a[i]}}
  adam(lr){const{w,g,m,v}=this;this.t++;const c=lr*Math.sqrt(1-Math.pow(.999,this.t))/(1-Math.pow(.9,this.t));
    for(let i=0;i<w.length;i++){const d=g[i];m[i]=.9*m[i]+.1*d;v[i]=.999*v[i]+.001*d*d;w[i]-=c*m[i]/(Math.sqrt(v[i])+1e-5);g[i]=0}}
}

// turns the actor's outputs into probabilities
function softmax(z,p){let max=-Infinity,sum=0;for(const v of z)if(v>max)max=v;
  for(let i=0;i<z.length;i++){p[i]=Math.exp(z[i]-max);sum+=p[i]}for(let i=0;i<z.length;i++)p[i]/=sum;return p}
function sample(p){let r=Math.random(),k=0;while(k<p.length-1&&(r-=p[k])>0)k++;return k}

const PPO={gamma:.99,lambda:.95,clip:.2,entropy:.01,steps:2048,batch:64,epochs:6,lr:1e-3};

class PPOAgent{
  constructor(makeEnv,ni,na,hidden=64){this.makeEnv=makeEnv;this.na=na;
    this.actor=new MLP([ni,hidden,hidden,na],.01);this.critic=new MLP([ni,hidden,hidden,1]);
    this.p=new Float32Array(na);this.env=makeEnv();this.mem=[];this.steps=0;this.trips=0;this.recent=[]}
  best(s){const z=this.actor.forward(s);let k=0;for(let i=1;i<this.na;i++)if(z[i]>z[k])k=i;return k}
  value(s){return this.critic.forward(s)[0]}

  // 1. play one decision with the current policy and remember what happened
  collect(){const e=this.env,s=e.state(),p=softmax(this.actor.forward(s),this.p),a=sample(p),prob=p[a],v=this.value(s),r=e.step(a);
    const terminal=e.result==='crash'||e.result==='landed';
    this.mem.push({s,a,prob,v,r,end:e.over,next:terminal?0:this.value(e.state())});
    this.steps++;
    if(e.over){this.trips++;this.recent.push(e.result==='landed'?1:0);if(this.recent.length>100)this.recent.shift();this.env=this.makeEnv()}
    if(this.mem.length>=PPO.steps)this.job=this.update()}

  // one small piece of work, so a web page stays responsive
  tick(){if(!this.job)this.collect();else if(this.job.next().done)this.job=null}

  // 2. advantage: was each action better than the critic expected? (GAE)
  advantages(){const m=this.mem;let adv=0;
    for(let i=m.length-1;i>=0;i--){const t=m[i];if(t.end)adv=0;
      const delta=t.r+PPO.gamma*t.next-t.v;adv=delta+PPO.gamma*PPO.lambda*adv;t.adv=adv;t.ret=adv+t.v}
    let mean=0,sd=0;for(const t of m)mean+=t.adv/m.length;for(const t of m)sd+=(t.adv-mean)**2/m.length;
    sd=Math.sqrt(sd)+1e-8;for(const t of m)t.adv=(t.adv-mean)/sd}

  // 3. several passes over the same data, never moving the policy too far
  *update(){this.advantages();const m=this.mem,na=this.na,dz=new Float32Array(na),lr=PPO.lr*Math.max(.1,1-this.steps/1.5e6);
    for(let epoch=0;epoch<PPO.epochs;epoch++){
      for(let i=m.length-1;i>0;i--){const j=Math.random()*(i+1)|0;[m[i],m[j]]=[m[j],m[i]]}
      for(let from=0;from+PPO.batch<=m.length;from+=PPO.batch){
        for(let b=from;b<from+PPO.batch;b++){const t=m[b],p=softmax(this.actor.forward(t.s),this.p);
          const ratio=p[t.a]/(t.prob+1e-8);
          // the clip: once the ratio has moved 20% in the useful direction, stop pushing
          const clipped=t.adv>0?ratio>1+PPO.clip:ratio<1-PPO.clip;
          let H=0;for(let k=0;k<na;k++)H-=p[k]*Math.log(p[k]+1e-8);
          for(let k=0;k<na;k++){const policy=clipped?0:-t.adv*ratio*((k===t.a?1:0)-p[k]);
            const explore=PPO.entropy*p[k]*(Math.log(p[k]+1e-8)+H);
            dz[k]=(policy+explore)/PPO.batch}
          this.actor.backward(dz);
          this.critic.backward([(this.value(t.s)-t.ret)/PPO.batch])}
        this.actor.adam(lr);this.critic.adam(lr);yield}}
    this.mem=[]}
}
if(typeof module!=='undefined')module.exports={MLP,PPOAgent,PPO,softmax,sample};
