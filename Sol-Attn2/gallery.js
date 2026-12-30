'use strict';
// Both members of a pair share a position in image coordinates. No canvas or
// server needed, so a local copy keeps the full-size files accessible.
const sampleDir=mediaRoot+'samples/';
const refineDir=mediaRoot+'refine/';
function bindViewer(prefix,channels,videoTracks=null) {
  const grid=$(prefix+'Grid'), zoom=$(prefix+'Zoom');
  let scale=1,x=50,y=50;
  function pan(u,v) {
    x=Math.max(0,Math.min(100,u));y=Math.max(0,Math.min(100,v));
    grid.style.setProperty('--x',x+'%');grid.style.setProperty('--y',y+'%');
  }
  function magnify(i) {
    scale=[1,2,4][i];
    setPressed(zoom,i);
    grid.dataset.zoom=scale;
    grid.style.setProperty('--zoom',scale);
    if(scale===1)pan(50,50);
  }
  [1,2,4].forEach((n,i)=>buttonFor(zoom,'Zoom to '+n+'×',n+'×',()=>magnify(i)));
  magnify(0);
  const panes=channels.map(([suffix,name])=>{
    const figure=document.createElement('figure'),head=document.createElement('figcaption');
    const source=document.createElement('a'),frame=document.createElement('div'),img=document.createElement(videoTracks?'video':'img');
    source.target='_blank';source.rel='noopener';source.innerHTML=name+icon('upRight');
    source.title='Open full file in a new tab';
    head.append(source);
    frame.className='panView';frame.tabIndex=0;
    frame.setAttribute('role','group');frame.setAttribute('aria-label',name+' · use arrow keys to pan when zoomed in');
    if(videoTracks){
      img.muted=true;img.playsInline=true;img.preload='none';videoTracks.push(img);
    }else{img.loading='lazy';img.decoding='async'}
    img.draggable=false;
    frame.append(img);figure.append(head,frame);grid.append(figure);
    function move(e) {
      if(scale===1)return;
      const r=frame.getBoundingClientRect();
      pan(100*(e.clientX-r.left)/r.width,100*(e.clientY-r.top)/r.height);
    }
    frame.onpointerdown=e=>{if(scale>1){frame.setPointerCapture?.(e.pointerId);move(e)}};
    frame.onpointermove=move;
    frame.onkeydown=e=>{
      if(scale===1||!e.key.startsWith('Arrow'))return;
      e.preventDefault();
      pan(x+({ArrowLeft:-5,ArrowRight:5}[e.key]||0),y+({ArrowUp:-5,ArrowDown:5}[e.key]||0));
    };
    return (key,title)=>{
      if(videoTracks){
        const url=refineDir+key+'-'+suffix+'.mp4';
        img.setAttribute('aria-label',title+' · '+name);
        img.src=url;source.href=url;img.preload='auto';img.load();
      }else{
        const url=sampleDir+key+'-'+suffix+'.jpg';
        img.alt=title+' · '+name;img.src=url;source.href=url;
      }
    };
  });
  return (key,title)=>panes.forEach(update=>update(key,title));
}
function scenePicker(target,items,onChoose) {
  target.replaceChildren();
  items.forEach((c,i)=>{
    const key=c.id;
    buttonFor(target,c.title,'<span class="pic"><img loading="lazy" decoding="async" alt="" src="'+sampleDir+key+'-sol.jpg"></span>'+c.title,()=>onChoose(i));
  });
}
// Use the dense output as the clock for the sparse output and the low-res
// preview. The 768p drafts run longer than the 121-frame refinement window.
function setupRefinement(){
  const pane=$('refineCompare'),picks=$('refinePicks'),seek=$('refineSeek');
  const output=[];
  const view=bindViewer('refine',[['dense','Dense · 2K'],['sol','Sol-Attn2 · 2K']],output);
  const draft=document.createElement('video');
  draft.muted=true;draft.playsInline=true;draft.preload='none';draft.setAttribute('aria-hidden','true');
  const tracks=[...output,draft],clock=output[0];
  const duration=121/24;
  let active=-1,live=!motion.matches,visible=false,drag=false,wide=false,playing=false,token=0;
  showTaskSpeed('refineRate','refine');
  function note(s){
    $('refineStatus').textContent=s;
    $('refineStatus').hidden=!s;
  }
  function read(t){
    const n=Math.max(0,Math.min(120,Math.round(t*24)));
    seek.value=n;seek.style.setProperty('--percent',100*n/120+'%');
    seek.setAttribute('aria-valuetext','Frame '+(n+1)+' of 121');
    $('refineClock').textContent=(n/24).toFixed(2)+' / '+duration.toFixed(2);
  }
  function stop(){
    token++;playing=false;
    tracks.forEach(v=>{v.pause();v.playbackRate=1});
    setPlayIcon($('refinePlay'),false,'refinement');
  }
  function position(n){
    const t=Math.max(0,Math.min(120,n))/24;
    tracks.forEach(v=>{if(v.readyState>0)v.currentTime=t});
    read(t);
  }
  function wantedNow(){return active>=0&&live&&(visible||wide)&&!document.hidden&&!drag}
  function sync(cycle){
    if(cycle!==token||!playing)return;
    const t=clock.currentTime;
    if(!clock.seeking){
      for(const v of [output[1],draft]){
        if(v.seeking)continue;
        const delta=t-v.currentTime;
        if(Math.abs(delta)>1.5/24){v.currentTime=t;v.playbackRate=1}
        else v.playbackRate=Math.abs(delta)>.015?1+delta*.75:1;
      }
      read(t);
    }
    requestAnimationFrame(()=>sync(cycle));
  }
  async function run(){
    if(!wantedNow()){if(playing)stop();return}
    if(playing||tracks.some(v=>v.readyState<3))return;
    if(clock.ended||clock.currentTime>=duration)position(0);
    const cycle=++token;
    playing=true;
    try{
      tracks.forEach(v=>{if(Math.abs(v.currentTime-clock.currentTime)>1/24)v.currentTime=clock.currentTime});
      clock.muted=listening!==clock;
      await Promise.all(tracks.map(v=>v.play()));
      if(cycle!==token)return;
      note('');setPlayIcon($('refinePlay'),true,'refinement');sync(cycle);
    }catch(err){
      if(cycle!==token)return;
      live=false;stop();note('Press play to start the synchronized videos.');
    }
  }
  function choose(i){
    if(active===i)return;
    stop();active=i;drag=false;
    setPressed(picks,i);
    const c=samples.refine[i];
    $('refineScene').textContent=c.title;
    picks.children[i].children[0].append(draft);
    draft.poster=refineDir+c.id+'.jpg';
    draft.src=refineDir+c.id+'-src.mp4';
    draft.preload='auto';draft.load();
    read(0);note('');
    view(c.id,c.title);
    run();
  }
  samples.refine.forEach((c,i)=>{
    const b=buttonFor(picks,'Refine '+c.title,'',()=>choose(i));
    const pic=document.createElement('span'),img=document.createElement('img'),label=document.createElement('span');
    pic.className='pic';img.alt='';img.loading='lazy';img.src=refineDir+c.id+'.jpg';
    label.textContent=c.title;pic.append(img);b.append(pic,label);
  });
  setPressed(picks,0);
  tracks.forEach(v=>{
    v.addEventListener('canplay',run);
    v.addEventListener('waiting',()=>{
      if(playing&&!drag&&!v.seeking&&v.readyState<3){stop();note('Buffering…')}
    });
    v.addEventListener('ended',()=>{
      if(wantedNow()&&clock.currentTime>=duration-.12){stop();position(0);run()}
    });
    v.addEventListener('error',()=>{stop();note('Video unavailable. Please try again.')});
  });
  // Both 2K videos carry the same input audio. Only the master plays it.
  bindSound('refineSound',clock,'768p input audio','Input audio',()=>{
    if(active<0)choose(0);
    visible=true;live=true;note('');run();
  });
  $('refinePlay').onclick=()=>{
    if(active<0)choose(0);
    live=!playing;visible=true;note('');run();
  };
  function step(n){live=false;stop();position(Math.round(clock.currentTime*24)+n)}
  $('refineBack').onclick=()=>step(-1);
  $('refineNext').onclick=()=>step(1);
  seek.oninput=e=>{drag=true;stop();position(+e.target.value)};
  seek.onchange=seek.onblur=()=>{if(drag){drag=false;run()}};
  function expandRefine(yes){
    wide=yes;pane.classList.toggle('expanded',wide);
    document.body.classList.toggle('locked',wide);
    $('refineExpand').innerHTML=icon(wide?'close':'expand');
    $('refineExpand').setAttribute('aria-label',wide?'Close refinement':'Expand refinement');
    $('refineExpand').title=wide?'Close':'Expand comparison';
    $('refineExpand').focus({preventScroll:true});
    if(wide){pane.setAttribute('role','dialog');pane.setAttribute('aria-modal','true');pane.setAttribute('aria-label','2K refinement')}
    else{pane.removeAttribute('role');pane.removeAttribute('aria-modal');pane.removeAttribute('aria-label')}
    run();
  }
  $('refineExpand').onclick=()=>expandRefine(!wide);
  document.addEventListener('keydown',e=>{
    if(!wide)return;
    if(e.key==='Escape')expandRefine(false);
    if(e.key==='Tab'){
      const items=Array.from(pane.querySelectorAll('a,button,input,[tabindex="0"]'));
      const first=items[0],last=items[items.length-1];
      if(e.shiftKey&&document.activeElement===first){e.preventDefault();last.focus()}
      if(!e.shiftKey&&document.activeElement===last){e.preventDefault();first.focus()}
    }
  });
  document.addEventListener('visibilitychange',run);
  motion.addEventListener?.('change',e=>{if(e.matches){live=false;run()}});
  observe($('refine'),shown=>{visible=shown;if(shown&&active===-1)choose(0);run()},.08);
}
setupRefinement();

const imageView=bindViewer('image',[['dense','Dense'],['sol','Sol-Attn2']]);
const savedScene={image:0,edit:0};
function setImageMode(kind) {
  const edit=kind==='edit',list=samples[kind],picks=$('imagePicks');
  $('images').dataset.kind=kind;
  showTaskSpeed('imageRate',kind);
  setPressed($('imageMode'),edit?1:0);
  function choose(i) {
    const c=list[i];
    savedScene[kind]=i;
    setPressed(picks,i);
    $('imageScene').textContent=c.title;
    $('refs').hidden=!edit;
    $('refs').innerHTML=edit?'References'+c.refs.map((file,j)=>'<a href="'+sampleDir+file+'" target="_blank" rel="noopener"><img loading="lazy" alt="Reference '+(j+1)+'" src="'+sampleDir+file+'"></a>').join(''):'';
    $('imageScore').textContent='PSNR vs. dense '+c.psnr.toFixed(2)+' dB';
    $('imageSpec').textContent=edit?'4096 × 4096 output · 1024 × 1024 preview':'4096 × 4096 original · Click a label to open the full image.';
    imageView(c.id,c.title);
  }
  scenePicker(picks,list,choose);
  choose(savedScene[kind]);
}
all('#imageMode button').forEach(b=>b.onclick=()=>setImageMode(b.dataset.kind));
all('[data-open]').forEach(b=>b.onclick=()=>setImageMode(b.dataset.open));
setImageMode('image');
