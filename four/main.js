// cell = column*6+row, row 0 at the bottom
const TUPLES=[];
for(const[dx,dy]of[[1,0],[0,1],[1,1],[1,-1]])for(let c=0;c<7;c++)for(let r=0;r<6;r++){const ec=c+3*dx,er=r+3*dy;if(ec<7&&er>=0&&er<6)TUPLES.push([0,1,2,3].map(i=>(c+i*dx)*6+r+i*dy))}
for(let c=0;c<5;c++)for(let r=0;r<5;r++)TUPLES.push([c*6+r,(c+1)*6+r,(c+2)*6+r,c*6+r+1,(c+1)*6+r+1,(c+2)*6+r+1]);
for(let c=0;c<6;c++)for(let r=0;r<4;r++)TUPLES.push([c*6+r,c*6+r+1,c*6+r+2,(c+1)*6+r,(c+1)*6+r+1,(c+1)*6+r+2]);
// each group of cells has its own table, and is also read mirrored
const READ=[];let size=0;for(const t of TUPLES){for(const m of[t,t.map(p=>(6-(p/6|0))*6+p%6)])READ.push([size,m]);size+=1<<2*t.length}
let W=new Float32Array(size);const F=new Int32Array(READ.length);
// cell states: 0 empty, 1 empty and playable, 2 first player, 3 second player
const empty=()=>{const g={b:new Uint8Array(42),h:[0,0,0,0,0,0,0],n:0};for(let c=0;c<7;c++)g.b[c*6]=1;return g};
const copy=g=>({b:g.b.slice(),h:g.h.slice(),n:g.n});
function drop(g,c){g.b[c*6+g.h[c]]=2+(g.n&1);g.h[c]++;g.n++;if(g.h[c]<6)g.b[c*6+g.h[c]]=1}
function undo(g,c){if(g.h[c]<6)g.b[c*6+g.h[c]]=0;g.h[c]--;g.n--;g.b[c*6+g.h[c]]=1}
function line(g,c){const r=g.h[c]-1,p=g.b[c*6+r];for(const[dx,dy]of[[1,0],[0,1],[1,1],[1,-1]]){const cells=[c*6+r];for(const s of[-1,1]){let x=c+s*dx,y=r+s*dy;while(x>=0&&x<7&&y>=0&&y<6&&g.b[x*6+y]===p){cells.push(x*6+y);x+=s*dx;y+=s*dy}}if(cells.length>=4)return cells}return null}
function sum(g){let v=0;for(let i=0;i<READ.length;i++){const[off,t]=READ[i];let x=0;for(let k=0;k<t.length;k++)x|=g.b[t[k]]<<2*k;F[i]=off+x;v+=W[off+x]}return v}
const value=g=>Math.tanh(sum(g));
function learn(g,target){const y=Math.tanh(sum(g)),d=.4*(target-y)*(1-y*y)/READ.length;for(let i=0;i<F.length;i++)W[F[i]]+=d}
const free=g=>[3,2,4,1,5,0,6].filter(c=>g.h[c]<6);
function winning(g){for(let c=0;c<7;c++)if(g.h[c]<6){drop(g,c);const w=line(g,c);undo(g,c);if(w)return c}return -1}
function negamax(g,d,al,be,net){if(winning(g)>=0)return 10+d;if(g.n===42)return 0;if(d===0)return net?(g.n&1?-1:1)*value(g):Math.random()*1e-6;
  let best=-1e9;for(const c of free(g)){drop(g,c);const v=g.n===42?0:-negamax(g,d-1,-be,-al,net);undo(g,c);if(v>best)best=v;if(v>al)al=v;if(al>=be)break}return best}
// a score for every column, looking `depth` moves ahead
function scores(g,depth,net=true){return[0,1,2,3,4,5,6].map(c=>{if(g.h[c]>=6)return null;drop(g,c);const v=line(g,c)?100:g.n===42?0:-negamax(g,depth-1,-1e9,1e9,net);undo(g,c);return v})}
const argmax=s=>s.reduce((b,v,c)=>v!==null&&(b<0||v+Math.random()*1e-6>s[b])?c:b,-1);
// one practice game against itself, then learn backwards from the result
function selfPlay(){const g=empty(),hist=[];let result=0;
  for(;;){let c=winning(g);if(c<0){g.n++;c=winning(g);g.n--}
    if(c<0){const m=free(g);if(Math.random()<.1)c=m[Math.random()*m.length|0];else{const s=g.n&1?-1:1;let best=-1e9;for(const x of m){drop(g,x);const v=s*value(g)+Math.random()*1e-6;undo(g,x);if(v>best){best=v;c=x}}}}
    drop(g,c);hist.push(copy(g));if(line(g,c)){result=g.n&1?1:-1;break}if(g.n===42)break}
  let G=result;for(let i=hist.length-2;i>=0;i--){G=.7*G+.3*value(hist[i+1]);learn(hist[i],G)}}
// test: the network against a player that only looks two moves ahead
function exam(){let wins=0;for(let i=0;i<20;i++){const g=empty(),me=i&1;for(let k=0;k<2;k++)drop(g,Math.random()*7|0);
    for(;;){const mine=(g.n&1)===me,c=argmax(scores(g,mine?1:2,mine));drop(g,c);if(line(g,c)){wins+=mine;break}if(g.n===42)break}}return wins*5}
const $=id=>document.getElementById(id),LEVELS=[['easy',1],['medium',3],['hard',7]];
let game,human=0,level=2,watching=false,training=false,games=0,history=[],hint=[],fall=null,over=null,wait=0,prev=0,nextExam=0;
const myTurn=()=>!watching&&!over&&!fall&&(game.n&1)===human;
function newGame(){game=empty();over=null;fall=null;wait=0;hint=[];if(!watching)think();show()}
function think(){hint=myTurn()?scores(game,4):[]}
function put(c){const row=game.h[c],who=game.n&1;drop(game,c);fall={c,row,who,start:performance.now()};const w=line(game,c);if(w)over={who,cells:w};else if(game.n===42)over={who:-1,cells:[]};hint=[];show()}
function show(){const b=argmax(hint.length?hint:[null]);
  $('scores').innerHTML=[0,1,2,3,4,5,6].map(c=>{const v=hint[c];return`<div class="${c===b?'best':''}">${v==null?'&nbsp;':v>=10?'win':v<=-10?'lose':Math.round(v*100)}</div>`}).join('');
  $('state').textContent=over?(over.who<0?'Draw':watching?(over.who?'Yellow wins':'Red wins'):over.who===human?'You win':'AI wins'):watching?'Playing against itself':(game.n&1)===human?'Your turn':'Thinking…'}
function draw(now){const c=$('board').getContext('2d'),S=140,col=['#e5484d','#f5c518'],css=getComputedStyle(document.documentElement);
  c.clearRect(0,0,980,840);c.fillStyle='#2563c9';c.beginPath();c.roundRect(0,0,980,840,36);c.fill();
  const t=fall?(now-fall.start)/(120+(6-fall.row)*45):1;
  const disc=(x,y,color,glow)=>{c.fillStyle=color;c.beginPath();c.arc(x,y,56,0,7);c.fill();c.strokeStyle=glow?'#fff':'#00000030';c.lineWidth=glow?10:6;c.beginPath();c.arc(x,y,glow?56:40,0,7);c.stroke()};
  for(let x=0;x<7;x++)for(let y=0;y<6;y++){const px=x*S+70,py=(5-y)*S+70,v=game.b[x*6+y],falling=fall&&fall.c===x&&fall.row===y&&t<1;
    c.fillStyle=css.getPropertyValue('--bg');c.beginPath();c.arc(px,py,58,0,7);c.fill();
    if(v>1&&!falling)disc(px,py,col[v-2],over&&!fall&&over.cells.includes(x*6+y))}
  if(fall){if(t<1)disc(fall.c*S+70,-70+((5-fall.row)*S+140)*t*t,col[fall.who]);else{fall=null;if(!watching&&!over)think();show()}}}
function chart(){const cv=$('chart'),W2=cv.clientWidth,r=devicePixelRatio||1;cv.width=W2*r;cv.height=120*r;const c=cv.getContext('2d');c.scale(r,r);
  const css=getComputedStyle(document.documentElement),Y=v=>108-v;c.font='11px system-ui';c.fillStyle=css.getPropertyValue('--mute');c.strokeStyle=css.getPropertyValue('--line');
  for(const v of[0,50,100]){c.beginPath();c.moveTo(34,Y(v));c.lineTo(W2,Y(v));c.stroke();c.fillText(v+'%',0,Y(v)+4)}
  c.strokeStyle=css.getPropertyValue('--c');c.lineWidth=2;c.beginPath();history.forEach((v,i)=>c.lineTo(34+(W2-36)*i/Math.max(1,history.length-1),Y(v)));c.stroke();
  $('stats').textContent=watching?`${games.toLocaleString()} practice games`+(history.length?` · wins ${history[history.length-1]}%`:''):''}
function start(trained){W=new Float32Array(size);if(trained){const q=new Int16Array(Uint8Array.from(atob(BRAIN),c=>c.charCodeAt(0)).buffer);for(let i=0;i<q.length;i++)W[i]=q[i]/92964.43}
  watching=training=!trained;games=0;history=[];nextExam=0;$('run').hidden=trained;$('progress').hidden=trained;$('run').textContent='Pause training';
  for(const id of['side','level'])$(id).hidden=!trained;newGame();chart()}
$('fresh').onclick=()=>start(false);$('pre').onclick=()=>start(true);$('again').onclick=newGame;
$('run').onclick=()=>{training=!training;$('run').textContent=training?'Pause training':'Resume training'};
$('side').onclick=()=>{human=1-human;$('side').textContent=human?'You start':'AI starts';newGame()};
$('level').onclick=()=>{level=(level+1)%3;$('level').textContent=`Level: ${LEVELS[level][0]}`};
$('board').onclick=e=>{if(!myTurn())return;const r=$('board').getBoundingClientRect(),c=Math.min(6,(e.clientX-r.left)/r.width*7|0);if(game.h[c]<6)put(c)};
function frame(now){const dt=Math.min(50,now-prev);prev=now;
  if(training){if(games>=nextExam){history.push(exam());nextExam=games<2000?games+200:games+1000;if(history.length>300)history=history.filter((_,i)=>i%2);chart()}
    const t0=performance.now();while(performance.now()-t0<8&&games<nextExam){selfPlay();games++}}
  draw(now);
  if(!fall){wait+=dt;
    if(over){if(watching&&wait>1800)newGame()}
    else if(watching){if(wait>260){wait=0;let c=winning(game);if(c<0){game.n++;c=winning(game);game.n--}put(c>=0?c:argmax(scores(game,1)))}}
    // a short pause so the "thinking" message is painted first
    else if((game.n&1)!==human&&wait>200){wait=0;put(argmax(scores(game,LEVELS[level][1])))}}
  else wait=0;
  requestAnimationFrame(frame)}
start(true);requestAnimationFrame(frame);
