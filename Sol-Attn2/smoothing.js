'use strict';
// The film's block and score geometry in a 1920-unit coordinate system.
// Every frame is a function of time, so jump, scrub and playback agree.
(() => {
const panel=$('blocks'), canvas=$('aasPlot'), g=canvas.getContext('2d');
const W=1920, lime='#abef39', mint='#58e2c2', snow='#fafbf9', dim='#bdccc9';
let compact, labelSize;
const clamp=x=>Math.max(0,Math.min(1,x)),mix=(a,b,t)=>a+(b-a)*t;
function s(x){x=clamp(x);return x*x*(3-2*x)}
const ramp=(t,a,b)=>s((t-a)/(b-a)),ease=x=>1-(1-clamp(x))**4,entr=(t,a,d=.66)=>ease((t-a)/d);
const PI=Math.PI;
function layer(k,f){if(k<=0)return;g.save();g.globalAlpha*=clamp(k);f();g.restore()}
function box(x,y,w,h,c,r=0){if(w<=0||h<=0)return;g.fillStyle=c;if(!r){g.fillRect(x,y,w,h);return}g.beginPath();g.roundRect(x,y,w,h,Math.min(w/2,h/2,r));g.fill()}
function line(x1,y1,x2,y2,c,w=2){g.beginPath();g.moveTo(x1,y1);g.lineTo(x2,y2);g.lineWidth=w;g.strokeStyle=c;g.stroke()}
function dot(x,y,r,c){if(r<=0)return;g.beginPath();g.arc(x,y,r,0,2*PI);g.fillStyle=c;g.fill()}
function grad(x1,y1,x2,y2,stops){const p=g.createLinearGradient(x1,y1,x2,y2);stops.forEach(([t,c])=>p.addColorStop(t,c));return p}
function haze(x,y,r,c){const p=g.createRadialGradient(x,y,0,x,y,r);p.addColorStop(0,c);p.addColorStop(1,'#00000000');box(x-r,y-r,r*2,r*2,p)}
function type(str,x,y,px,weight=500,c=snow,align='left',maxWidth=1800){
  g.font=weight+' '+px+'px "Helvetica Neue", Helvetica, Arial, sans-serif';
  g.textAlign=align;
  g.fillStyle=c;
  g.fillText(str,x,y,maxWidth);
}
function glowLine(x,y,r,c){layer(r,()=>{line(x-72,y,x+72,y,grad(x-72,0,x+72,0,[[0,'#ffffff00'],[.5,c],[1,'#ffffff00']]),2);haze(x,y,60,'#b6ff4638');dot(x,y,3,snow)})}
function poly(a,c,b=null,l=1.5){
 g.beginPath();a.forEach(([x,y],i)=>i?g.lineTo(x,y):g.moveTo(x,y));g.closePath();g.fillStyle=c;g.fill();
 if(b){g.strokeStyle=b;g.lineWidth=l;g.stroke()}
}
const coral='#ff7658';
function cross(x,y,size,p,w,col) {
  layer(Math.min(1,p*6),()=>{
    g.save();g.lineCap='round';
    for(const d of [1,-1]){
      const a=s((p-(d===1?0:.34))/.6);
      if(!a)continue;
      const ex=x+d*(2*a-1)*size,ey=y+(2*a-1)*size;
      line(x-size*d,y-size,ex,ey,'#120d0fd9',w+6);
      line(x-size*d,y-size,ex,ey,col,w);
    }
    g.restore()
  })
}
function routedBar(x,y,h,w,p){
  barAt(x,y,h,w,lime);
  layer(p,()=>{
    g.save();g.beginPath();g.roundRect(x-w/2,y-h,w,h,6);g.clip();
    box(x-w/2,y-h,w,h,coral);
    for(let j=-w;j<h+w;j+=18)line(x-w/2,y-j,x+w/2,y-j-w,'#6d170f60',7);
    g.restore();
    cross(x,y-h/2,13,p,5,snow);
  })
}
const pal={
 reject:['#ffd0b2','#e46e50','#88392c','#592922','#ff9879'],
 gray:['#ced9e4','#8997a7','#4c5f70','#2f4153','#c9d5e4'],
 key:['#c7fb77','#88c51b','#486e12','#679d0f','#e4ff99'],
 blue:['#b4fff2','#52d8ce','#20776e','#126059','#a7fff2']
};
function book(x,y,howWide,col,k=1){
 // An oblique stack of key vectors. Thin lines delineate groups of four.
 g.save();g.translate(x,y);g.scale(k,k);
 const [hi,face,edge,side,gloss]=pal[col],d=howWide,w=70,h=155,v=35;
 let u=-(w+d)*.5,a=-(h-v)*.5;
 const p=(start)=>[[start,a],[start+w,a-v],[start+w,a+h-v],[start,a+h]];
 poly([[u,a],[u+d,a],[u+w+d,a-v],[u+w,a-v]],hi,gloss);
 poly([[u,a],[u+d,a],[u+d,a+h],[u,a+h]],grad(u,0,u+d,0,[[0,edge],[.98,side]]),gloss);
 for(let j=1;j<16&&d>25;j++){
   const x=u+d*j/16;
   line(x,a,x,a+h,'#05162880',1.6);line(x,a,x+w,a-v,'#162b3844',1.25)
 }
 poly(p(u+d),grad(u+d,a,u+d+w,a+h,[[0,hi],[.72,face],[1,edge]]),gloss,2);
 for(let j=1;j<8;j++)line(u+d,a+h*j/8,u+d+w,a+h*j/8-v,'#ffffff38',1.4);
 g.restore();
}


// Five illustrative routing scores. The center block is selected.
// In the close-up we follow just one query, not the routing average.
const heights=[89,148,244,60,203],cutoff=172;
const nKeys=64,delta=Array.from({length:nKeys},(_,i)=>
  24*Math.sin(i*.43+.2)+19*Math.cos(i*.201)+14*Math.cos(i*.93)+9*Math.sin(i*2.17));
const mu=delta.reduce((p,q)=>p+q,0)/nKeys;
for(let i=0;i<nKeys;i++)delta[i]-=mu;
const L=374,M=960,R=1546,bottom=901,baseHeight=125,pitch=6.62;
const offset=i=>(i-(nKeys-1)*.5)*pitch;
function dash(x,y,end,c,width=2,d=12,b=10){
 g.save();g.setLineDash([d,b]);line(x,y,end,y,c,width);g.restore()
}
function stem(x,a,b,c){
 g.save();g.setLineDash([4,8]);line(x,a,x,b,c,2);g.restore();
}
function barAt(x,y,h,w,c){
 if(h>0)box(x-w/2,y-h,w,h,c,Math.min(w*.1,6))
}
function chevron(x,y,end,c){
 line(x,y,end-8,y,c,5);poly([[end-19,y-13],[end+2,y],[end-19,y+13]],c);
}
function lower(t){
 // A single offset is first seen as one bar under the selected mean key.
 // Clone its height into all 64 slots, keeping the residual index fixed.
 const showDiff=ramp(t,7.39,8.07),start=ramp(t,9.13,9.64),
   copy=ramp(t,9.23,10.5),glow=ramp(t,10.98,11.52),add=ramp(t,11.39,12.58);
 const x=M,y=bottom,zero=y-baseHeight,base=zero;
 const k=ramp(t,6.68,7.2);
 layer(k,()=>{
   stem(M,compact?635:613,zero-18,'#bdf8637a');
   type('· q',M+28,680,labelSize,500,'#d0dece');
   type(compact?'s = q · c':'Mean-key score  s = q · c',M,compact?1012:990,labelSize,500,lime,'center');
   line(M-219,y+2,M+219,y+2,'#dce9e653',2.5)
 });
 layer(showDiff,()=>{
    stem(R,compact?635:613,base-76,'#9eead384');
    type('· q',R+28,680,labelSize,500,'#d0dece');
    type('Residual scores',R,compact?1012:990,labelSize,500,mint,'center');
    line(R-221,base,R+221,base,'#b5edeb98',2.2);
    for(let i=0;i<nKeys;i++){
      const r=delta[i]*ramp(t,7.60+.62*i/64,8.1+.62*i/64);
      const x=R+offset(i);
      box(x-2.56,base-Math.max(0,r),5.12,Math.abs(r),r>=0?mint:'#36bab5',1);
    }
 });
 // The bar moves into the centre of the next diagram without losing identity.
 const ww=mix(78,5.15,start);
 if(start<1)barAt(x, y,baseHeight,ww,lime);
 for(let i=0;i<nKeys;i++){
    const xx=M+offset(i);
    const amplitude=ramp(copy,Math.abs(i-31.5)/37-.01,Math.abs(i-31.5)/37+.125)*start;
    layer(amplitude,()=>barAt(xx,y,baseHeight,5.12,lime));
 }
 layer(ramp(t,9.48,10.21)*(1-ramp(t,10.49,11.16)),()=>{
   let v=211*copy;
   if(v>25){
    line(M-3,zero-24,M-v+9,zero-24,lime,2.4);
    poly([[M-v-2,zero-24],[M-v+15,zero-33],[M-v+15,zero-15]],lime);
    line(M+3,zero-24,M+v-9,zero-24,lime,2.4);
    poly([[M+v+2,zero-24],[M+v-15,zero-33],[M+v-15,zero-15]],lime);
   }
 });
 layer(entr(t,10.7,.46),()=>{
   type('+',(M+R)/2,849,81,400,snow,'center');
   type('=',(M+L)/2,849,81,400,snow,'center');
 });
 // Reveal a column at a time in the left stack. The same turquoise variation
 // appears above/below the shared green baseline in the final scores.
 layer(glow,()=>{
    line(L-219,y+2,L+219,y+2,'#dce9e653',2.5);
    type('64 scores',L,compact?1012:990,labelSize,600,snow,'center');
 });
 for(let i=0;i<nKeys;i++){
    const f=i/63,transfer=ramp(t,10.88+f*.29,11.18+f*.29);
    const x1=L+offset(i);
    const r=delta[i]*ramp(add,f*.84,f*.84+.16);
    if(transfer>0){
       const p=x1,h=baseHeight*transfer;

       layer(transfer,()=>{
         barAt(p,y,h+Math.min(0,r),5.12,lime);
         if(r>=0)barAt(p,zero,r,5.12,mint);
         else box(p-2.56,zero,5.12,-r,'#245955',.9);
         if(Math.abs(r)>0)box(p-2.56,zero-r-1.4,5.12,3.3,mint,1)
       });
    }
 }
 layer(add,()=>dash(L-219,zero,L+219,'#dfefa4be',1.85,6,6));
 if(add>0&&add<1){
   const a=Math.sin(add*PI);
   for(const x of [L,M,R]){
     const xx=x+(add*2-1)*221;
     line(xx,zero-70,xx,903,'#e7fff8bd',3*a);haze(xx,809,75,'#9ffddd4a');dot(xx,zero-72,5*a,snow)
   }
 }
}
function smooth(t){
 const legendY=compact?197:221;
 layer(1-ramp(t,5.76,6.24),()=>{
    book(94+labelSize*.6,legendY-15,134,'gray',labelSize/108);
    type('64 keys',100+labelSize*1.95,legendY,labelSize,500,snow);
    book(104+labelSize*6.8,legendY-15,14,'key',labelSize/108);
    type('Mean key  c',104+labelSize*7.55,legendY,labelSize,500,lime);
 });
 layer(ramp(t,6.14,6.75),()=>type('One selected block  /  One query',91,legendY,labelSize,500,dim));
 const z=ramp(t,5.99,6.96),out=1-ramp(t,5.78,6.37);
 const reveal=ramp(t,2,2.65),threshold=ramp(t,3.23,3.98);
 const focus=ramp(t,5.34,5.86)*(1-ramp(t,5.94,6.62));
 const floor=914;
 const xs=i=>417+344*i;
 layer(reveal*out,()=>{
   line(294,floor+2,1815,floor+2,'#9aacab85',2.5);
   type('Block scores averaged over queries',960,compact?1022:1005,labelSize,500,dim,'center')
 });
 for(let i=0;i<5;i++){
    const chosen=i===2,kept=heights[i]>cutoff;
    const pull=ramp(t,.6+.107*i,1.51+.107*i);
    const meanX=xs(i),keyX=meanX-181;
    const dt=Math.min(i,3)*.048;
    const signal=kept?0:ramp(t,3.84+dt,4.10+dt);
    const strike=kept?0:ramp(t,4.04+dt,4.32+dt);
    const fall=kept?0:ramp(t,4.45+dt,4.91+dt);
    const rise=ramp(t,1.82+i*.145,2.55+i*.145);
    const centered=chosen?z:0;
    const X=mix(keyX,L,centered),c=mix(meanX,M,centered),Y=418;
    layer(chosen?1:out,()=>{
      if(chosen)layer(focus,()=>{haze(meanX-99,421,239,'#85e05454');line(keyX-93,544,meanX+46,544,lime,4)});
      // The block stays above its own bar until the threshold selects the mean alone.
      if(fall<1){
        g.save();g.beginPath();g.rect(X-166,268,338,kept?285:255);g.clip();
        const bx=X+72*(1-pull),by=Y+211*fall-14*Math.sin(PI*fall);
        const sz=.785+.375*centered;
        book(bx,by,134,'gray',sz);
        layer(strike,()=>book(bx,by,134,'reject',sz));
        cross(bx,by,49,strike,13,coral);
        g.restore()
      }
      const explain=ramp(pull,.935,1)*(1-ramp(t,3.34,3.80));
      layer(explain,()=>{
        const mx=X+113;
        chevron(mx-24,Y,mx+24,lime)
      });
      if(!kept && fall>0 && fall<1) {
        layer(Math.sin(PI*fall),()=>{
          line(X-80,522,X+80,522,coral,4);
          haze(c,Y,147,'#b4ff454a')
        });
      }
      const a=ramp(pull,.03,.48);
      layer(a,()=>{
        const e=mix(99,13,pull);
        book(mix(keyX+23,c,pull),Y,e,'key',.86+.30*centered+.115*Math.sin(PI*fall));
      });
      if(i!==4)layer((1-z)*.72,()=>line(meanX+60,299,meanX+60,549,'#b4d0e25e',2));
      const height=mix(heights[i]*rise,baseHeight,centered),y=mix(floor,bottom,centered);
      layer(rise*(1-z),()=>stem(c,526,y-height-12,signal>.5?'#ff8868cb':'#a6d55977'));
      if(!chosen||z<1){
        routedBar(c,y,height,78,signal)
      }
    });
 }
 layer(out*threshold,()=>{
   const lineY=floor-cutoff;
   type('Threshold',345,lineY+labelSize*.33,labelSize,500,snow,'right',295);
   const end=360+1468*threshold;
   dash(360,lineY,end,'#ffffffde',3.6,17,13);
   if(threshold<1)glowLine(end,lineY,.95,snow)
 });
 layer(ramp(t,6.64,7.04),()=>{
    type('64 keys',L,compact?605:590,labelSize,600,snow,'center');
    type('Mean key  c',M,compact?605:590,labelSize,600,lime,'center');
    type('−',(L+M)*.5,446,88,400,snow,'center');
 });
 const residual=ramp(t,6.84,7.55);
 layer(residual,()=>{
    chevron(1207,418,1299,snow);
    book(R,418,134,'blue',1.16);
    type('4-bit residuals',R,compact?605:590,labelSize,600,mint,'center')
 });
 if(z===1)lower(t);
}


// Chapter buttons land on the result of each operation. Moving the scrubber
// also pauses, leaving enough time to compare corresponding bars.
const steps=$('aasSteps'), caption=$('aasCaption'), play=$('aasPlay');
const seek=$('aasTime'), clock=$('aasClock'), zoom=$('aasZoom'), expand=$('aasExpand');
const chapters=[
  [0,    3.18, 'Find each block’s mean key.'],
  [3.31, 5.30, 'Below threshold, keep only the mean.'],
  [5.97, 8.82, 'Subtract the mean before quantizing.'],
  [8.91,10.57, 'Share one score across all 64 keys.'],
  [10.88,13.5, 'Add each key’s residual score.']
];
const duration=Number(seek.max), rate=14.4/duration;
let time=motion.matches?chapters[1][1]/rate:0, chapter=-1;
let playing=!motion.matches, visible=false, frame=0, lastTick;
function paint(){
  const t=time*rate;
  const n=chapters.reduce((i,[start],j)=>t>=start?j:i,0);
  if(n!==chapter){
    chapter=n;
    caption.textContent=chapters[n][2];
    setPressed(steps,n);
  }
  seek.value=time;
  const seconds='0:'+n2(Math.floor(time));
  if(clock.textContent!==seconds)clock.textContent=seconds;
  seek.style.setProperty('--played',pct(100*time/duration));
  seek.setAttribute('aria-valuetext',seconds+' — '+chapters[n][2]);
  g.clearRect(0,0,canvas.width,canvas.height);
  g.save();
  const scale=canvas.width/W;
  g.scale(scale,scale);
  g.translate(0,compact?-85:-145);
  smooth(t);
  g.restore();
}
function resize(){
  const width=canvas.clientWidth;
  if(!width)return;
  compact=width<=490;
  labelSize=Math.min(71,Math.max(39,(compact?12:14)*W/width));
  const ratio=Math.min(3,Math.max(2,window.devicePixelRatio||1));
  canvas.width=Math.round(width*ratio);
  canvas.height=Math.round(canvas.clientHeight*ratio);
  paint();
}
function tick(now){
  if(lastTick!==undefined)time=(time+Math.min(100,now-lastTick)/1000)%duration;
  lastTick=now;
  paint();
  frame=requestAnimationFrame(tick);
}
function schedule(){
  cancelAnimationFrame(frame);
  lastTick=undefined;
  if(playing && (visible||zoom.open) && !document.hidden)frame=requestAnimationFrame(tick);
}
function update(next,live){
  time=next;
  playing=live;
  setPlayIcon(play,playing,'animation');
  play.title=playing?'Pause':'Play';
  paint();
  schedule();
}
Array.from(steps.children).forEach((button,i)=>{
  button.title=chapters[i][2];
  button.onclick=()=>update(chapters[i][1]/rate,false);
});
play.onclick=()=>update(time>=duration?0:time,!playing);
$('aasReplay').onclick=()=>update(0,true);
seek.oninput=()=>update(seek.valueAsNumber,false);
seek.onkeydown=e=>{
  if(e.key==='ArrowLeft'||e.key==='ArrowRight'){
    e.preventDefault();
    update(Math.max(0,Math.min(duration,time+(e.key==='ArrowLeft'?-.25:.25))),false);
  }
};

// Move the same canvas into the modal so the playhead never jumps.
const slot=panel.parentElement;
function setExpanded(open){
  expand.innerHTML=icon(open?'close':'expand');
  expand.title=open?'Close':'Expand';
  expand.setAttribute('aria-label',expand.title+' animation');
  resize();
  schedule();
  expand.focus({preventScroll:true});
}
expand.onclick=()=>{
  if(zoom.open){zoom.close();return}
  slot.style.minHeight=panel.offsetHeight+'px';
  zoom.append(panel);
  zoom.showModal();
  setExpanded(true);
};
zoom.onclose=()=>{
  slot.insertBefore(panel,zoom);
  slot.style.minHeight='';
  setExpanded(false);
};
zoom.onclick=e=>{if(e.target===zoom)zoom.close()};
document.addEventListener('visibilitychange',schedule);
motion.addEventListener?.('change',e=>{if(e.matches)update(time,false)});
new ResizeObserver(resize).observe(canvas);
resize();
update(time,playing);
observe(slot,on=>{visible=on;schedule()},.42);
})();
