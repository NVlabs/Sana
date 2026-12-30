'use strict';
// Classic scripts also run directly under file:// without a development server.
const $ = id => document.getElementById(id);
const all = selector => Array.from(document.querySelectorAll(selector));
const motion = matchMedia('(prefers-reduced-motion: reduce)');
const icon = name => '<svg aria-hidden="true"><use href="#'+name+'"/></svg>';
const pct = n => n.toFixed(2)+'%';
const n2 = n => String(n).padStart(2,'0');
function setPlayIcon(button, playing, label) {
  button.innerHTML = icon(playing ? 'pause' : 'play');
  button.setAttribute('aria-label',(playing ? 'Pause ' : 'Play ')+label);
}
function setPressed(group, idx) {
  Array.from(group.children).forEach((b,i)=>b.setAttribute('aria-pressed',String(i===idx)));
}
function buttonFor(parent, label, html, handler) {
  const b = document.createElement('button');
  b.type='button'; b.setAttribute('aria-label',label);
  b.innerHTML=html; b.addEventListener('click',handler); parent.append(b);
  return b;
}
const bar=$('bar'), menu=$('menu'), links=all('#nav a');
const targets=links.map(a=>$(a.hash.slice(1)));
function showMenu(show) {
  bar.classList.toggle('open',show);
  menu.setAttribute('aria-expanded',String(show));
}
menu.addEventListener('click',()=>showMenu(!bar.classList.contains('open')));
document.addEventListener('click',e=>{if(!menu.contains(e.target))showMenu(false)});
let ticking=false;
function markNav() {
  ticking=false;
  bar.classList.toggle('solid',$('top').getBoundingClientRect().bottom<=76);
  const threshold=Math.min(220,innerHeight*.32);
  let active=-1;
  targets.forEach((s,i)=>{if(s.getBoundingClientRect().top<=threshold)active=i});
  if (window.scrollY+innerHeight>=document.documentElement.scrollHeight-4) active=links.length-1;
  links.forEach((a,i)=>i===active ? a.setAttribute('aria-current','location') : a.removeAttribute('aria-current'));
}
function onScroll() {if(!ticking){ticking=true;requestAnimationFrame(markNav)}}
addEventListener('scroll',onScroll,{passive:true}); addEventListener('resize',onScroll); markNav();

// Values are transcribed from the paper. Ratios use the paper's reported
// speedups, which can differ slightly from ratios of rounded display values.
const metrics=[
  {label:'Attention', title:'Faster attention',speed:'8.3',spec:'MiniMax H3 · 76.5K tokens · 10 s video · 80% sparsity',unit:'ms',axis:'Attention latency',ref:'Figure 1d',page:1,
   rows:[['Dense BF16',112.2],['Block-sparse BF16',24.3],['Sol-Attn2 NVFP4',13.5]],
   note:'Time per attention call. The other stages of video generation are timed separately.'},
  {label:'Text to video',title:'Faster denoising',speed:'1.73',spec:'MiniMax H3 · 50 steps · 10 s video · 80.0% sparsity',ref:'Table 1',page:7,
   rows:[['Dense FA4',380.6],['Sol-Attn',282.9],['Sol-Attn2',219.8]],
   note:'Training-free generation from a text prompt. Sol-Attn2 saves 160.8 seconds over dense attention during denoising.'},
  {label:'First + last frame',title:'Faster denoising',speed:'1.62',spec:'HyperFlow · 8 steps · 10 s video · 80.2% sparsity',ref:'Table 1',page:7,
   rows:[['Dense FA4',64.3],['Sol-Attn',49.3],['Sol-Attn2',39.7]],
   note:'The first and last frames condition the generated video. All three runs use the same eight-step backbone.'},
  {label:'Reference to video',title:'Faster denoising',speed:'2.05',spec:'Pika-H3-Flex · 6 steps · 10 s video · 80.2% sparsity',ref:'Table 1',page:7,
   rows:[['Dense FA4',83.2],['Sol-Attn',57.5],['Sol-Attn2',40.5]],
   note:'Reference-conditioned generation. The measurements cover the six denoising steps and exclude video decoding.'},
  {label:'2K refinement',title:'Faster video refinement',speed:'3.32',spec:'Open-H3-Regenerate-2K · 3 steps · 2560 × 1440 · 90.2% sparsity',axis:'DiT latency',ref:'Table 2',page:8,
   rows:[['Dense FA4',71.3],['Sol-Attn',33.7],['Sol-Attn2',21.4]],
   note:'Latency covers the diffusion transformer at 2K resolution. The base video is already available.'},
  {label:'4K editing',title:'Faster image editing',speed:'1.38',spec:'MiniMax-H3-Image · 6 steps · 4096 × 4096 · 79.2% sparsity',axis:'Editing latency',ref:'Table 3',page:8,
   rows:[['Dense FA4',15.3],['Sol-Attn',13.3],['Sol-Attn2',11.1]],
   note:'Each edit uses four reference images. The same optimizations outside attention apply to every method.'},
  {label:'Full stack',title:'Faster with Sol-Engine and QAD',speed:'4.69',spec:'MiniMax H3 · 8 steps · 10 s video · 90% sparsity',axis:'Denoising latency',ref:'Figure 1f',page:1,
   rows:[['Dense baseline',62.2],['Sol-Attn2 + Sol-Engine',26.5],['+ W4A4 QAD',13.3]],
   note:'The full-stack result includes quantization-aware distillation (QAD) for the linear layers. The other video benchmarks use training-free attention.'}
];
// Table 1, 2 and 3 use B300 task baselines. Text-to-image comes from the
// matching six-step B300 generation benchmark (eight prompts).
const sampleTasks={
  T2VA:metrics[1], FL2VA:metrics[2], Ref2VA:metrics[3], refine:metrics[4], edit:metrics[5],
  image:{speed:'1.23',rows:[['Dense FA4',5.10],['Sol-Attn2',4.15]]}
};
function showTaskSpeed(target,task){
  const m=sampleTasks[task],rows=m.rows;
  const digits=task==='image'?2:1;
  const phase=['T2VA','FL2VA','Ref2VA'].includes(task)?'Denoising':'DiT';
  const from=rows[0][1].toFixed(digits),to=rows[rows.length-1][1].toFixed(digits);
  const el=$(target);
  el.innerHTML='<strong>'+m.speed+'×</strong><span>'+phase+' · '+from+' s → '+to+' s<small>B300 task benchmark vs. Dense FA4</small></span>';
  el.setAttribute('aria-label',phase+' speedup '+m.speed+' times on B300. Task benchmark, '+from+' seconds with Dense FA4, '+to+' seconds with Sol-Attn2.');
}

// Audio lives in each video so it follows native seeking and buffering.
// At most one track can be heard, including when two players are visible.
const soundChoices=[];
let listening=null;
function setSound(video) {
  if (listening) listening.muted=true;
  listening=video;
  for (const item of soundChoices) {
    const active=item.video===listening;
    item.video.muted=!active;
    item.button.innerHTML=icon(active?'soundOn':'soundOff')+item.caption;
    item.button.setAttribute('aria-pressed',String(active));
    item.button.setAttribute('aria-label',item.label);
    item.button.title=(active?'Mute ':'Listen to ')+item.label;
  }
}
function bindSound(id,video,label,caption,resume){
  const button=$(id);
  const item={video,button,label,caption};
  soundChoices.push(item);
  button.onclick=()=>{
    const on=listening!==item.video;
    setSound(on?item.video:null);
    if(on)resume();
  };
  setSound(listening);
  return item;
}

// Playback is suspended offscreen. Each clip retains the user's play/pause choice.
let reel=$('reel'),standby=$('reelBuffer');
const player=$('player'), sol=$('sol'), dense=$('dense');
const streams=[dense,sol];
let reelIndex=0,reelLive=!motion.matches,reelVisible=true;
let pairIndex=-1,pairLive=!motion.matches,pairVisible=false,expanded=false;
let pairGeneration=0,scrubbing=false;
const mediaRoot='https://huggingface.co/datasets/Efficient-Large-Model/Sana-assets/resolve/main/Sol-Attn2/assets/';
const src=(c,mode)=>mediaRoot+c.id+'-'+mode+'.mp4';
// Link each hero clip to the matching pair, independent of gallery order.
const reelPicks=['whale','ice','tea','express'].map(id=>clips.findIndex(c=>c.id===id));
function reelWanted(){return reelLive && !document.hidden && reelVisible && !expanded}
// Keep the outgoing video opaque. Fading just the upper layer avoids a dark dip.
const automaticFade=820,manualFade=520;
const leadTime=automaticFade/1000+.1; // timeupdate is less frequent than video frames.
let reelTarget=0,automatic=false,blend=null,reelToken=0;
const unavailable=new Set();
function describeReel(){
  $('counter').textContent=n2(reelIndex+1)+' / '+n2(reelPicks.length);
  $('reelName').textContent=clips[reelPicks[reelIndex]].name;
  $('reelProgress').style.transform='scaleX(0)';
  setPressed($('film'),reelIndex);
}
function loadScene(video,i){
  const c=clips[reelPicks[i]];
  if(video.dataset.scene===c.id&&!video.error)return;
  video.pause();
  video.muted=true;
  video.dataset.scene=c.id;
  video.poster=mediaRoot+c.id+'.jpg';
  video.src=src(c,'sol');
  video.load();
}
function nextScene(){
  for(let n=1;n<reelPicks.length;n++){
    const i=(reelIndex+n)%reelPicks.length;
    if(!unavailable.has(i))return i;
  }
  return reelIndex;
}
function showClip(i,auto=false){
  reelTarget=(i+reelPicks.length)%reelPicks.length;
  automatic=auto;
  if(!auto)unavailable.delete(reelTarget);
  prepareReel();
}
function prepareReel(){
  if(blend)return; // During a dissolve only the latest selection is queued.
  if(reelTarget===reelIndex){standby.pause();return}
  const incoming=standby,target=reelTarget;
  incoming.preload='auto';
  loadScene(incoming,reelTarget);
  if(!reelLive){
    if(incoming.readyState>=2)startBlend(incoming);
  }else if(reelWanted()){
    incoming.play().catch(err=>{
      if(err.name==='AbortError'||incoming!==standby||blend||incoming.error)return;
      if(target!==reelTarget||!reelWanted())return;
      reelLive=false;runReel();
    });
  }
}
function startBlend(video){
  if(blend||video!==standby||reelIndex===reelTarget||video.readyState<2||
     video.dataset.scene!==clips[reelPicks[reelTarget]].id)return;
  ++reelToken;
  [reel,standby]=[standby,reel];
  reelIndex=reelTarget;
  describeReel();
  standby.style.zIndex='0';
  reel.style.zIndex='1';
  const duration=motion.matches?0:(automatic?automaticFade:manualFade);
  const fade={start:performance.now(),duration};
  blend=fade;
  drawBlend(fade,fade.start);
}
function drawBlend(fade,now){
  if(blend!==fade)return;
  const t=fade.duration&&!motion.matches&&reelVisible&&!document.hidden&&!expanded
    ? Math.min(1,Math.max(0,(now-fade.start)/fade.duration)) : 1;
  reel.style.opacity=String(t*t*(3-2*t));
  // Fade through silence. Even on devices with fixed volume, only one track is unmuted.
  standby.volume=Math.max(0,1-2*t);
  reel.volume=Math.max(0,2*t-1);
  if(t>=.5&&reelSound.video!==reel){
    reelSound.video=reel;
    if(listening===standby)setSound(reel);
    if(reelWanted()&&(reel.paused||listening===reel))runReel();
  }
  if(t<1){requestAnimationFrame(time=>drawBlend(fade,time));return}
  standby.pause();
  standby.muted=true;
  standby.volume=1;
  standby.style.opacity='0';
  standby.removeAttribute('src');
  standby.removeAttribute('poster');
  delete standby.dataset.scene;
  standby.load();
  blend=null;
  if(reelTarget!==reelIndex)prepareReel();
}
function advanceReel(){
  if(blend||reelIndex!==reelTarget||!reelWanted())return;
  const next=nextScene();
  if(next!==reelIndex){showClip(next,true);return}
  // Stay on the playable clip when every other source failed.
  reel.currentTime=0;
  reel.play().catch(()=>{if(reel.ended){reelLive=false;runReel()}});

}
function runReel(){
  const on=reelWanted(),token=++reelToken;
  setPlayIcon($('reelPlay'),on,'showcase');
  if(!on){
    reel.pause();standby.pause();
    if(blend&&(motion.matches||document.hidden||!reelVisible||expanded))drawBlend(blend,blend.start+blend.duration);
    if(!reelLive&&reelTarget!==reelIndex)prepareReel();
    return;
  }
  if(reelTarget!==reelIndex)prepareReel();
  if(reel.ended){
    advanceReel();
    return;
  }
  reel.muted=listening!==reel;
  reel.play().catch(err=>{
    if(token!==reelToken||err.name==='AbortError')return;
    if(err.name==='NotAllowedError'&&listening===reel){setSound(null);runReel();return}
    reelLive=false;runReel();
  });
}
for(const video of [reel,standby]){
  video.addEventListener('playing',()=>{if(reelWanted())startBlend(video)});
  video.addEventListener('loadeddata',()=>{if(!reelLive)startBlend(video)});
  video.addEventListener('timeupdate',()=>{
    if(video!==reel||!(video.duration>0))return;
    const left=video.duration-video.currentTime;
    const span=motion.matches?video.duration:Math.max(.1,video.duration-leadTime);
    $('reelProgress').style.transform='scaleX('+Math.min(1,video.currentTime/span)+')';
    if(blend||reelTarget!==reelIndex||!reelWanted()||motion.matches||left>3.5)return;
    const next=nextScene();
    if(next===reelIndex)return;
    if(left<=leadTime)showClip(next,true);
    else if(!window.navigator?.connection?.saveData){
      standby.preload='auto';
      loadScene(standby,next);
    }
  });
  video.addEventListener('ended',()=>{
    if(video===reel)advanceReel();
  });
  video.addEventListener('error',()=>{
    if(!video.error||video!==standby||blend||!video.dataset.scene)return;
    const failed=reelPicks.findIndex(id=>clips[id].id===video.dataset.scene);
    unavailable.add(failed);
    if(reelTarget!==failed)return;
    const next=nextScene();
    if(automatic&&next!==reelIndex)showClip(next,true);
    else {reelTarget=reelIndex;if(reel.ended&&reelWanted())advanceReel()}
  });
}
const reelSound=bindSound('reelSound',reel,'showcase audio','',()=>{
  reelLive=true;reelVisible=true;runReel();
});
$('reelPrev').onclick=()=>showClip(reelTarget-1);
$('reelNext').onclick=()=>showClip(reelTarget+1);
$('reelPlay').onclick=()=>{reelLive=!reelLive;runReel()};
$('compareLink').onclick=()=>{filterVideos(0,false);choosePair(reelPicks[reelTarget])};
reelPicks.forEach((id,i)=>{
  const c=clips[id];
  buttonFor($('film'),'Show '+c.name,'<img src="'+mediaRoot+c.id+'.jpg" alt="" draggable="false">',()=>showClip(i));
});
const tasks=['All','Ref2VA','FL2VA','T2VA'];
const taskNotes={
  Ref2VA:'Pika-H3-Flex · Reference to video',
  FL2VA:'HyperFlow · First and last frames to video',
  T2VA:'MiniMax H3 · Text to video'
};
function filterVideos(index,select=true){
  const match=c=>index===0||c.task===tasks[index];
  setPressed($('videoTasks'),index);
  Array.from($('picks').children).forEach((button,i)=>button.hidden=!match(clips[i]));
  if(select&&(pairIndex<0||!match(clips[pairIndex])))choosePair(clips.findIndex(match));
}
tasks.forEach((task,i)=>buttonFor($('videoTasks'),i?'Show '+task+' videos':'Show all videos',task,()=>filterVideos(i)));
clips.forEach((c,i)=>{
  const thumb='<img src="'+mediaRoot+c.id+'.jpg" alt="" draggable="false">';
  buttonFor($('picks'),'Compare '+c.name+', '+c.task,'<span class="pic">'+thumb+'<small>'+c.task+'</small></span>'+c.name,()=>{
    choosePair(i);
    if(player.getBoundingClientRect().top<50) $('filmCases').scrollIntoView({block:'start'});
  });
});
filterVideos(0,false);
loadScene(reel,0);
describeReel();
runReel();

// Keep the audible track at its native playback rate. Correct only the silent follower.
function pairClock(){return listening===sol?sol:dense}
function hearPair(){
  if(pairIndex<0)choosePair(0);
  pairLive=true;pairVisible=true;
  streams.forEach(v=>v.playbackRate=1);
  if(dense.ended||sol.ended)seekPair(0);
  report('');runPair();
}
bindSound('denseSound',dense,'Dense audio','Dense',hearPair);
bindSound('solSound',sol,'Sol-Attn2 audio','Sol-Attn2',hearPair);
const frames=243,fps=24,last=frames-1;
let playCycle=0,starting=false,stalled=false;
function report(message) {
  $('mediaStatus').hidden=!message;
  $('mediaStatus').textContent=message;
}
function readTime(t) {
  const frame=Math.max(0,Math.min(Math.round(t*fps),last));
  $('seek').value=frame;
  $('seek').style.setProperty('--percent',100*frame/last+'%');
  $('seek').setAttribute('aria-valuetext','Frame '+(frame+1)+' of '+frames);
  $('clock').textContent=(frame/fps).toFixed(2)+' / '+(frames/fps).toFixed(2);
}
function pauseTracks() {
  starting=false;playCycle++;
  streams.forEach(v=>{v.pause();v.playbackRate=1});
  setPlayIcon($('playPair'),false,'comparison');
}
function seekPair(frame) {
  const t=Math.max(0,Math.min(last,frame))/fps;
  streams.forEach(v=>{if(v.readyState>=1)v.currentTime=t});
  readTime(t);
}
function wanted(){return pairLive&&!scrubbing&&!document.hidden&&(pairVisible||expanded)}
function syncFrame(cycle) {
  if(cycle!==playCycle || !wanted())return;
  if(!dense.paused && !sol.paused && !sol.seeking && !dense.seeking){
    const lead=pairClock(),follow=lead===sol?dense:sol;
    if(lead.playbackRate!==1)lead.playbackRate=1;
    const dt=lead.currentTime-follow.currentTime;
    if(Math.abs(dt)>.085){follow.currentTime=lead.currentTime;follow.playbackRate=1}
    else follow.playbackRate=Math.abs(dt)>.021?1+dt*.55:1;
    readTime(lead.currentTime);
  }
  requestAnimationFrame(()=>syncFrame(cycle));
}
async function runPair() {
  if(!wanted()) {pauseTracks();return}
  if(starting || streams.some(v=>v.readyState<3) || streams.every(v=>!v.paused))return;
  const cycle=++playCycle;
  starting=true;stalled=false;
  const lead=pairClock(),follow=lead===sol?dense:sol;
  if(Math.abs(lead.currentTime-follow.currentTime)>1/fps)follow.currentTime=lead.currentTime;
  try {
    await Promise.all(streams.map(v=>{v.muted=listening!==v;return v.play()}));
    if(cycle!==playCycle)return;
    starting=false;report('');setPlayIcon($('playPair'),true,'comparison');
    syncFrame(cycle);
  } catch(error) {
    if(cycle!==playCycle)return;
    starting=false;pauseTracks();
    if(error.name!=='AbortError') {pairLive=false;report('Press play to start both videos.')}
  }
}
function choosePair(i) {
  if(i===pairIndex)return;
  const c=clips[i];pairIndex=i; const gen=++pairGeneration;
  pauseTracks();readTime(0);report('');stalled=false;
  $('clipName').textContent=c.name;
  $('clipSpec').textContent=c.task+' · '+taskNotes[c.task]+' · 1344 × 768 · '+frames+' frames · '+fps+' fps';
  const note=$('audioNote');
  note.hidden=c.task==='T2VA';
  note.textContent=note.hidden ? '' : c.task==='Ref2VA' && c.id!=='whale'
    ? 'We recovered the Dense audio by rerunning the model with the original seed.'
    : 'Both audio tracks come from runs with the same inputs and seeds as the videos.';
  showTaskSpeed('clipMetrics',c.task);
  setPressed($('picks'),i);
  streams.forEach((v,j)=>{
    v.preload='auto';v.src=src(c,j?'sol':'dense');v.load();
  });
  setTimeout(()=>{if(gen===pairGeneration && streams.some(v=>v.readyState<2) && !streams.some(v=>v.error)) report('Loading both clips…')},700);
}
streams.forEach(v=>{
  v.addEventListener('canplay',()=>{if(streams.every(x=>x.readyState>=3)){report('');runPair()}});
  v.addEventListener('waiting',()=>{
    if(!starting && wanted() && !stalled && !streams.some(x=>x.seeking) && v.readyState<3) {
      stalled=true;pauseTracks();
    }
  });
  v.addEventListener('error',()=>{
    pauseTracks();report('Video unavailable. Please try again.');
  });
  v.addEventListener('ended',()=>{
    if(!wanted() || pairClock().currentTime<9.9)return;
    pauseTracks();seekPair(0);runPair();
  });
});
$('playPair').onclick=()=>{
  pairLive=dense.paused||sol.paused;
  if(pairLive) {pairVisible=true;report('');if(dense.ended || sol.ended)seekPair(0)}
  runPair();
};
function stepFrame(n) {pairLive=false;pauseTracks();seekPair(Math.round(pairClock().currentTime*fps)+n)}
$('previousFrame').onclick=()=>stepFrame(-1);
$('nextFrame').onclick=()=>stepFrame(1);
$('seek').oninput=e=>{scrubbing=true;pauseTracks();seekPair(Number(e.target.value))};
function finishSeek(){if(scrubbing){scrubbing=false;runPair()}}
$('seek').onchange=finishSeek;$('seek').onblur=finishSeek;
function wipeAt(n) {
  const v=Math.max(0,Math.min(n,100));
  $('wipe').value=v;
  $('wipe').setAttribute('aria-valuetext',Math.round(v)+'% dense');
  player.style.setProperty('--pos',v+'%');
}
$('wipe').oninput=e=>wipeAt(+e.target.value);
// Safari can make the native range thumb the only reliable drag target.
function dragWipe(e) {
  const box=$('screens').getBoundingClientRect();
  wipeAt(Math.round(100*(e.clientX-box.left)/box.width));
}
$('wipe').addEventListener('pointerdown',e=>{
  if(e.button!==0 || !e.isPrimary)return;
  e.preventDefault();
  $('wipe').setPointerCapture(e.pointerId);
  dragWipe(e);
});
$('wipe').addEventListener('pointermove',e=>{
  if($('wipe').hasPointerCapture(e.pointerId))dragWipe(e);
});
function layout(name) {
  player.dataset.layout=name;
  setPressed($('viewButtons'),name==='wipe'?0:1);
  $('wipe').disabled=name!=='wipe';
}
all('[data-layout][aria-pressed]').forEach(b=>b.onclick=()=>layout(b.dataset.layout));
layout('pair');
function expand(value) {
  expanded=value;
  $('results').style.minHeight=value ? $('results').offsetHeight+'px' : '';
  document.body.classList.toggle('locked',value);
  player.classList.toggle('expanded',value);
  const b=$('expandPair');
  b.setAttribute('aria-label',value?'Close expanded comparison':'Expand video comparison');
  b.innerHTML=icon(value?'close':'expand');
  if(value){player.setAttribute('role','dialog');player.setAttribute('aria-modal','true')}
  else {player.setAttribute('role','region');player.removeAttribute('aria-modal')}
  b.focus({preventScroll:true}); runReel(); runPair();
}
$('expandPair').onclick=()=>expand(!expanded);
document.addEventListener('keydown',e=>{
  if(e.key==='Escape'){if(expanded)expand(false);else showMenu(false)}
  if(!expanded)return;
  if(e.key==='Tab'){
    const active=Array.from(player.querySelectorAll('button,input:not(:disabled)'));
    const a=active[0],b=active[active.length-1];
    if(e.shiftKey && document.activeElement===a){e.preventDefault();b.focus()}
    else if(!e.shiftKey && document.activeElement===b){e.preventDefault();a.focus()}
  }
  if(e.target.tagName!=='INPUT' && (e.key==='ArrowLeft'||e.key==='ArrowRight')) {
    e.preventDefault();stepFrame(e.key==='ArrowLeft'?-1:1);
  }
});
function observe(el, f, threshold) {
  if(!window.IntersectionObserver){f(true);return}
  new IntersectionObserver(([event])=>f(event.isIntersecting && event.intersectionRatio>=threshold),{threshold:[0,threshold]}).observe(el);
}
observe($('top'),visible=>{reelVisible=visible;runReel()},.1);
observe(player,visible=>{
  pairVisible=visible;
  if(visible && pairIndex===-1)choosePair(0);
  runPair();
},.05);
document.addEventListener('visibilitychange',()=>{runPair();runReel()});
motion.addEventListener?.('change',e=>{if(e.matches){pairLive=false;reelLive=false;runPair();runReel()}});
if(motion.matches)reel.preload='metadata';

const values=[0,.5,1,1.5,2,3,4,6];
$('book').innerHTML='<div>Code<br>FP4</div>'+values.map((v,k)=>'<div>'+k+'<br>'+v+'</div>').join('');
function predict(gap) {
  const u=6.95+1.5*gap;
  const a=Math.floor(u), tie=Math.abs(u-a-.5)<1e-9;
  const k=Math.max(0,Math.min(7,tie ? a+(a&1) : Math.round(u)));
  return {u,k,w:values[k]};
}
const X=x=>40+(x+5)*89, Y=y=>166-y*24.5;
function makePlot(){
  let grid='',stepped='M40 166',exact='';
  for(let i=0;i<=6;i+=2){
    grid+='<path stroke="#dce4d9" d="M40 '+Y(i)+'H485"/><text x="22" y="'+(Y(i)+4)+'" text-anchor="end">'+i+'</text>';
  }
  for(let i=-5;i<=0;i++)grid+='<text x="'+X(i)+'" y="189" text-anchor="middle">'+i+'</text>';
  for(let i=1;i<=7;i++)stepped+='H'+X((i-.5-6.95)/1.5)+'V'+Y(values[i]);
  for(let i=0;i<=150;i++){const t=-5+i/30;exact+=(i?'L':'M')+X(t)+','+Y(6*2**t)}
  $('curve').innerHTML=grid+'<path d="'+exact+'" fill="none" stroke="#42505c" stroke-width="2" stroke-dasharray="5 6"/><path d="'+stepped+'H485" stroke="#5c9900" stroke-width="3" fill="none"/><path id="cursor" stroke="#547615" stroke-dasharray="2 4"/><circle id="cursorPoint" r="5.5" stroke="#ffffff" stroke-width="2" fill="#5c9900"/>';
}
function showCode(x) {
  const {u,k,w}=predict(x);
  $('cursor').setAttribute('d','M'+X(x)+' 10V166');
  $('cursorPoint').setAttribute('cx',X(x));$('cursorPoint').setAttribute('cy',Y(w));
  $('gap').style.setProperty('--percent',(x+5)*20+'%');
  $('gapValue').textContent=x.toFixed(2).replace('-','−');
  $('fit').textContent=Number(u.toFixed(3)).toFixed(3).replace(/0$/,'');
  $('ordinal').textContent=k;
  Array.from($('book').children).forEach((el,i)=>el.classList.toggle('lit',i===k+1));
  $('code').textContent=k.toString(2).padStart(4,'0');
  $('decoded').textContent=w;
  $('gap').setAttribute('aria-valuetext',x.toFixed(2)+' from peak, code '+k+', weight '+w);
}
makePlot();showCode(-1);$('gap').oninput=e=>showCode(+e.target.value);

// A group keeps related timings visible together. Each latency chart starts at zero.
const gpuRows=[
  ['B300',10.1,10.9,18.4],['RTX PRO 6000',12.0,12.1,21.3],['RTX 5090',19.6,18.1,33.7]
];
const groups=[
  ['Highlights',[0,3,6],'B300 · Each chart compares its own timing against the dense baseline. Shorter bars mean less time.'],
  ['Video generation',[1,2,3],'B300 · Denoising time for a 10-second video at 1344 × 768. Shorter is better.'],
  ['Refinement & editing',[4,5],'B300 · The two tasks use different models and resolutions. Compare times within each chart.'],
  ['Blackwell GPUs',[],'Attention kernel speedup over dense FlashAttention-4 on the same GPU. All charts use a shared scale. Longer is better.']
];
function barRow(name,value,fraction){
  return '<div class="barLine"><div class="barText"><span>'+name+'</span><b>'+value+'</b></div><div class="barTrack" aria-hidden="true"><div style="--len:'+(100*fraction)+'%"></div></div></div>';
}
const attentionRows=metrics[0].rows;
$('overviewBars').innerHTML=attentionRows.map(([name,cost],index)=>{
  const ratio=attentionRows[0][1]/cost;
  return barRow(name,(index===2?metrics[0].speed:ratio.toFixed(1))+'×',attentionRows[2][1]/cost);
}).join('');
function chartPanel(name,num,spec,axis,rows,note,page,ref,focused=false){
  return '<article class="chartPanel'+(focused?' picked':'')+'"><h3>'+name+'</h3><div class="ratio">'+num+'<span>×</span></div><div class="spec">'+spec+'</div><h4>'+axis+'</h4><div class="bars">'+rows+'</div><p>'+note+'</p><a class="textlink" target="_blank" rel="noopener" href="https://arxiv.org/pdf/2612.45446#page='+page+'">'+ref+icon('upRight')+'</a></article>';
}
function showBench(g,focus=-1){
  const [,list,caption]=groups[g];
  setPressed($('workloads'),g);
  $('benchNote').textContent=caption;
  const charts=list.length ? list.map(i=>{
    const m=metrics[i];
    const rows=m.rows.map(([name,cost])=>barRow(name,cost.toFixed(1)+' '+(m.unit||'s'),cost/m.rows[0][1])).join('');
    return chartPanel(m.label,m.speed,m.spec,m.axis||'Denoising latency',rows,m.note,m.page,m.ref,i===focus);
  }) : gpuRows.map(([name,...vals])=>{
    const rows=vals.map((v,i)=>barRow(['32K · 80% sparse','64K · 80% sparse','64K · 90% sparse'][i],v.toFixed(1)+'×',v/35)).join('');
    return chartPanel(name,vals[2].toFixed(1),'64K tokens · 90% sparsity','Speedup over FA4',rows,'',6,'Figure 5');
  });
  $('chartGroup').style.setProperty('--cols',charts.length);
  $('chartGroup').innerHTML=charts.join('');
}
groups.forEach(([name],i)=>buttonFor($('workloads'),name,name,()=>showBench(i)));
all('[data-metric]').forEach(b=>b.onclick=()=>{
  const i=+b.dataset.metric;
  showBench([0,1,1,1,2,2,0][i],i);
});
showBench(0);
const quality=[
  [['0.0','84.69','—','—'],['80.3','84.71','20.53','0.244'],['80.0','84.43','23.66','0.156']],
  [['0.0','85.50','—','—'],['80.0','85.45','22.60','0.169'],['80.2','85.50','24.40','0.133']],
  [['0.0','87.20','—','—'],['80.6','87.06','20.39','0.212'],['80.2','87.12','21.94','0.167']]
];
$('resultsTable').innerHTML=quality.map((task,t)=>{
  const {label,rows}=metrics[t+1];
  return task.map(([sp,vb,psnr,lpips],m)=>{
    const [name,s]=rows[m];
    return '<tr class="'+(m===2?'best':'')+'">'+[label,name,sp+'%',vb,psnr,lpips,s.toFixed(1)+' s'].map(value=>'<td>'+value+'</td>').join('')+'</tr>';
  }).join('');
}).join('');
let copyTimer;
$('copyBib').onclick=async()=>{
  const target=$('copyBib').querySelector('span'), bib=$('bib');
  let done=false;
  try {await navigator.clipboard.writeText(bib.textContent);done=true}
  catch {
    const r=document.createRange();r.selectNodeContents(bib);
    const sel=window.getSelection();sel.removeAllRanges();sel.addRange(r);
    try {done=document.execCommand('copy')} catch {}
    if(done)sel.removeAllRanges();
  }
  target.textContent=done?'Copied':'Selected · copy manually';
  clearTimeout(copyTimer);copyTimer=setTimeout(()=>target.textContent='Copy BibTeX',2400);
};
