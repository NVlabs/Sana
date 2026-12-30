'use strict';
// A single query and two blocks from one chunk. One scalar projection and
// a subset of tokens are visible. Heights illustrate scores before softmax.
// This is the mathematical decomposition, not a per-token add in the kernel.
const aasBlocks = [
  [52,63,79,72,49,38,45,69,87,74,54,40,49,65,78,57],
  [55,73,91,103,77,56,47,60,81,98,83,70,39,57,90,84]
].map((keys,index)=>{
  const q=1.125, full=index===1;
  const round4=(v,unit)=>unit*Math.max(-7,Math.min(7,Math.round(v/unit)));
  const c=round4(keys.reduce((sum,k)=>sum+k,0)/keys.length,12);
  // The residual uses the same rounded center that the query scores.
  const s=q*c, delta=keys.map(k=>round4(k-c,5));
  const scores=delta.map(d=>full?s+q*d:s);
  return {keys,full,c,s,delta,scores};
});
function aasState(t){
  function rise(a,b){
    const x=Math.min(1,Math.max(0,(t-a)/(b-a)));
    return x*x*(3-2*x);
  }
  return {center:rise(.01,.125),subtract:rise(.12,.32),share:rise(.16,.344),
    refine:i=>rise(.43+.011*i,.523+.011*i)};
}
function drawChunk(t){
  const {center,subtract,share,refine}=aasState(t);
  const ink='#1e332e',muted='#50675f',light='#bbcbc5',green='#548800',lime='#83be1d',teal='#007e76';
  const f=x=>Math.round(100*x)/100, mix=(a,b,u)=>a+(b-a)*u;
  let pic='<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 394" font-family="Arial, Helvetica, sans-serif">';
  function rect(x,y,w,h,fill,opacity=1,rx=2){
    if(h<=0||w<=0||opacity<=0)return;
    pic+='<rect x="'+f(x)+'" y="'+f(y)+'" width="'+f(w)+'" height="'+f(h)+'" rx="'+rx+'" fill="'+fill+'" opacity="'+f(opacity)+'"/>';
  }
  function label(x,y,str,col=ink,px=22,bold=600,anchor='middle'){
    pic+='<text x="'+x+'" y="'+f(y)+'" text-anchor="'+anchor+'" font-weight="'+bold+'" font-size="'+px+'" fill="'+col+'">'+str+'</text>';
  }
  function line(x,y,w,color,alpha=1,dashed=false){
    pic+='<path d="M'+f(x)+' '+f(y)+'h'+f(w)+'" stroke="'+color+'" stroke-width="2" stroke-linecap="round" opacity="'+f(alpha)+'"'+(dashed?' stroke-dasharray="5 6"':'')+'/>';
  }
  function arrow(x,y,color){
    pic+='<path d="M'+x+' '+y+'v30m-8 -8 8 8 8 -8" stroke="'+color+'" stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round" fill="none"/>';
  }
  label(3,122,'Keys',muted,21,600,'start');
  label(3,335,'Scores',muted,21,600,'start');
  for(const {keys,full,c,s,delta,scores} of aasBlocks){
    const x=full?448:119, w=248, mid=x+w/2, dx=w/keys.length;
    const keyBase=171,scoreBase=376, top=keyBase-c,base=scoreBase-s;
    const color=full?teal:green;
    label(mid,30,full?'Full block':'Skipped block',color,25,700);
    line(x-5,keyBase,w+10,'#e2eae6');
    line(x-5,scoreBase,w+10,'#e2eae6');
    // The pale bars are the original keys. On the full side only the
    // signed distances from the green center remain in saturated color.
    keys.forEach((k,i)=>{
      const left=x+i*dx+1.7, width=dx-3.4;
      const u=full?refine(i):0;
      rect(left,keyBase-k,width,k,light,1-.51*subtract);
      if(full){
        const d=mix(k-c,delta[i],subtract);
        rect(left,top-Math.max(d,0),width,Math.abs(d),teal,subtract*(.48+.52*u));
      }
      // Ghost the final profile at the start so the diagram also makes
      // sense as a still. Both blocks first receive their own center score.
      const h=scores[i],score=mix(s,h,u);
      rect(left,scoreBase-h,width,h,full?teal:lime,.25*(1-share));
      rect(left,scoreBase-score,width,score,lime,share);
      if(full)rect(left,scoreBase-score,width,score,teal,u);
    });
    line(x-5,top,w+10,green,.36);
    line(x-5,top,(w+10)*center,green);
    label(x-23,top+7,'c',green,24,700);
    line(x-5,base,w+10,green,.56,true);
    label(x-23,base+7,'s',green,24,700);
    // A narrow path beside each column carries the center to its score.
    const p=share;
    if(p>0&&p<1){
      rect(x-27,mix(top+12,base-16,p),8,8,green,Math.sin(p*Math.PI),4);
    }
    arrow(x+9,193,color);
    label(mid+14,217,full?'s + residual scores':'s for every token',color,21,600);
  }
  return pic+'</svg>';
}
const aasSpan=8000;
let aasPos=motion.matches ? .85 : 0,aasLive=!motion.matches,aasOnscreen=false,aasLast=0,aasRequest=null;
function paintAAS(p){
  aasPos=Math.min(1,Math.max(0,p));
  $('aasPlot').innerHTML=drawChunk(aasPos);
  $('aasTime').value=Math.round(aasPos*1000);
  $('aasTime').setAttribute('aria-valuetext',(aasPos*8).toFixed(1)+' seconds');
}
function aasTick(now){
  aasRequest=null;
  if(!aasLive||!aasOnscreen||document.hidden)return;
  if(!aasLast)aasLast=now;
  if(now-aasLast>=33){
    paintAAS((aasPos+Math.min(120,now-aasLast)/aasSpan)%1);
    aasLast=now;
  }
  aasRequest=requestAnimationFrame(aasTick);
}
function runAAS(play){
  aasLive=play;aasLast=0;
  setPlayIcon($('aasPlay'),play,'animation');
  if(aasLive&&aasOnscreen&&!document.hidden&&aasRequest==null)aasRequest=requestAnimationFrame(aasTick);
}
$('aasPlay').onclick=()=>runAAS(!aasLive);
$('aasReplay').onclick=()=>{paintAAS(0);runAAS(true)};
$('aasTime').oninput=e=>{runAAS(false);paintAAS(Number(e.target.value)/1000)};
paintAAS(aasPos);
observe($('blocks'),active=>{aasOnscreen=active;runAAS(aasLive)},.1);
document.addEventListener('visibilitychange',()=>runAAS(aasLive));
motion.addEventListener?.('change',e=>{if(e.matches){runAAS(false);paintAAS(.85)}});
