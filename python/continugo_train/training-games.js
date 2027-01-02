'use strict';
function scoreStripe(mean, sigma) {
  // Read from the Black end (bottom on desktop, left on mobile). Compute the
  // colors at the visible edges rather than pulling off-screen stops inward.
  const grayAt=p=>Math.round(127.5*(1+Math.max(-1,Math.min(1,(2*p-100-mean)/sigma))));
  const low=50+(mean/2-sigma/2),high=50+(mean/2+sigma/2);
  const stops=[[0,grayAt(0)]];
  if(low>0&&low<100)stops.push([low,0]);
  if(high>0&&high<100)stops.push([high,255]);
  stops.push([100,grayAt(100)]);
  return {
    stops:stops.map(([p,g])=>`rgb(${g},${g},${g}) ${p}%`).join(', '),
    textColor:grayAt(mean<0?96:4)<118?'#fff':'#171717',
  };
}
function gameIterationKey({family,run,iteration}) { return `${family}/${run}/${iteration}`; }
// Recorded SGFs only: browsing never starts an inference worker.
class TrainingGames {
  constructor(panel) {
    this.panel=panel;this.iteration=null;this.game=null;this.viewer=null;this.serial=0;
    panel.innerHTML='<aside class="games-list" aria-label="Iterations and games"></aside><section class="games-replay"><p><span class="games-message">Choose an iteration.</span><span class="games-info" hidden> · <span class="games-komi"></span> · <span class="games-pass"></span></span></p><div class="games-position"><div class="games-board"></div><div class="games-gauges" aria-label="Recorded estimates, Black perspective"><div class="games-gauge" data-estimate="win"><output>—</output><div class="games-track" role="meter" aria-label="Black win probability" aria-valuemin="0" aria-valuemax="100"><div class="games-black"></div></div></div><div class="games-gauge" data-estimate="score"><output><span class="games-score-value">—</span><span class="games-score-stddev" hidden></span></output><div class="games-track" role="meter" aria-label="Black score margin, bar capped at 100 points" aria-valuemin="-100" aria-valuemax="100"><div class="games-black"></div></div></div></div><div class="games-controls" hidden><button data-step="-1" aria-label="Previous move">◀</button><input type="range" min="0" value="0" aria-label="Move"><button data-step="1" aria-label="Next move">▶</button><span class="games-move"></span><button class="games-copy" aria-label="Copy SGF">SGF</button><span class="games-copy-status" role="status"></span></div></div></section>';
    this.list=panel.querySelector('.games-list');this.message=panel.querySelector('.games-message');
    this.board=panel.querySelector('.games-board');this.controls=panel.querySelector('.games-controls');
    this.slider=this.controls.querySelector('input');
    this.slider.oninput=()=>this.move(Number(this.slider.value));
    panel.tabIndex=0;
    panel.addEventListener('keydown',event=>{
      if(!this.viewer||event.altKey||event.ctrlKey||event.metaKey||event.shiftKey)return;
      if(event.target.matches('input,textarea,select')||event.target.isContentEditable)return;
      if(event.key==='ArrowLeft'||event.key==='ArrowRight'){
        event.preventDefault();
        this.move(this.ply+(event.key==='ArrowRight'?1:-1));
      }
    });
    this.copyButton=this.controls.querySelector('.games-copy');
    this.copyStatus=this.controls.querySelector('.games-copy-status');
    this.copyButton.onclick=()=>this.copySGF();
    for(const button of this.controls.querySelectorAll('button[data-step]'))button.onclick=()=>{
      this.move(this.ply+Number(button.dataset.step));
    };
  }
  query(extra={}) {
    const query=new URLSearchParams({lineage:this.lineage,family:this.iterationFamily||this.family,...extra});
    if(this.iterationRun)query.set('run',this.iterationRun);
    return query;
  }
  async request(extra={},signal) {
    const response=await fetch('/api/training-games?'+this.query(extra),{cache:'no-store',signal});
    const result=await response.json();if(!response.ok)throw new Error(result.error||`HTTP ${response.status}`);return result;
  }
  async iterationList(signal) {
    if(!this.acrossFamilies)return (await this.request({},signal)).iterations.sort((a,b)=>b.iteration-a.iteration);
    const {families,ranks,recent}=this.acrossFamilies;
    const groups=await Promise.all(families.map(async family=>{
      const {iterations}=await this.request({family},signal);
      return iterations.map(row=>({...row,family}));
    }));
    const rank=row=>ranks.get(gameIterationKey(row));
    const order=row=>row.in_progress?Infinity:rank(row)??Infinity;
    return groups.flat().filter(row=>!recent||row.in_progress||row.unlisted||rank(row)!=null)
      .sort((a,b)=>order(b)-order(a)||b.run.localeCompare(a.run,undefined,{numeric:true})||b.iteration-a.iteration);
  }
  button(label,action,disabled=false,current=false) {
    const button=document.createElement('button');button.textContent=label;button.disabled=disabled;
    if(current)button.setAttribute('aria-current','true');button.onclick=action;this.list.append(button);return button;
  }
  updateURL() {
    const url=new URL(location.href);
    for(const [key,value] of [['iteration',this.iteration],['game',this.game?.split('/')[1]],
      ['game-family',!this.family&&this.iterationFamily],['run',this.iterationRun]]){
      if(value)url.searchParams.set(key,value);else url.searchParams.delete(key);
    }
    history.replaceState(null,'',url.pathname+url.search+url.hash);
  }
  clearIteration() {
    this.serial++;this.viewer?.destroy();this.viewer=null;this.iteration=null;this.game=null;
    this.iterationFamily=null;this.iterationRun=null;this.sgf=null;
    this.panel.classList.remove('viewing-game');
    this.controls.hidden=true;this.panel.querySelector('.games-info').hidden=true;this.message.textContent='Choose an iteration.';
  }
  async refresh(lineage,family,acrossFamilies=null,signal) {
    let restoreGame=null;
    if(this.lineage!==lineage||this.family!==family||this.acrossFamilies?.recent!==acrossFamilies?.recent){
      this.clearIteration();
      const params=new URLSearchParams(location.search);
      const positive=name=>/^[1-9]\d*$/.test(params.get(name)||'')&&Number.isSafeInteger(Number(params.get(name)))?Number(params.get(name)):null;
      const sourceFamily=family||params.get('game-family');
      if(sourceFamily&&(this.iteration=positive('iteration'))!=null){
        this.iterationFamily=sourceFamily;this.iterationRun=params.get('run');restoreGame=positive('game');
      }
    }
    this.lineage=lineage;this.family=family;this.acrossFamilies=acrossFamilies;
    const pending=this.showList(signal), serial=this.serial;
    await pending;
    if(restoreGame!=null&&serial===this.serial&&!signal?.aborted)await this.selectGame(restoreGame,null,signal);
  }
  async showList(signal) {
    if(!this.game)this.panel.classList.remove('viewing-game');
    const serial=++this.serial;
    try {
      const rows=this.iteration==null?await this.iterationList(signal):(await this.request({iteration:this.iteration},signal)).games;
      if(serial!==this.serial)return;
      this.list.replaceChildren();
      if(this.iteration==null){
        for(const row of rows){
          const button=this.button('',()=>{
            this.iteration=row.iteration;this.iterationFamily=row.family||this.family;this.iterationRun=row.run;
            this.updateURL();this.showList();
          });
          button.classList.add('games-iteration-row');
          button.title=row.in_progress?`${row.run} · In progress`:row.run;
          const iteration=document.createElement('span');iteration.className='games-iteration-label';
          const round=`r${String(row.iteration).padStart(4,' ')}`;
          if(this.acrossFamilies)button.classList.add('games-cross-family');
          iteration.textContent=this.acrossFamilies?`${row.family} ${round}`:round;
          const sizes=document.createElement('span');sizes.className='games-sizes';
          for(const size of row.board_sizes){
            const board=document.createElement('span');
            board.textContent=`${String(size).padStart(2,' ')}x${String(size).padEnd(2,' ')}`;
            sizes.append(board);
          }
          const count=document.createElement('span');count.className='games-total';count.textContent=row.games;
          const label=document.createElement('span');label.textContent='games';
          const games=document.createElement('span');games.className='games-total-group';games.append(count,label);
          button.append(iteration,sizes,games);
        }
        if(!rows.length)this.list.textContent='No recorded self-play games available.';
      } else {
        const back=this.button('..',()=>{this.clearIteration();this.updateURL();this.showList();});
        back.setAttribute('aria-label','Back to iterations');
        const moveCounts=rows.map(row=>row.moves).filter(Number.isFinite);
        const minMoves=Math.min(...moveCounts),maxMoves=Math.max(...moveCounts);
        const maxMargin=Math.max(0,...rows.map(row=>{
          const match=/^[BW]\+(\d+(?:\.\d+)?)$/.exec(row.result||'');
          return match?Number(match[1]):0;
        }));
        for(const row of rows){
          let button;
          if(row.available){
            button=document.createElement('a');button.className='choice';
            const source='/api/training-games?'+this.query({iteration:this.iteration,game:row.game,format:'sgf'});
            button.href='/?sgf='+encodeURIComponent(source)+'#move=0';
            button.target='_blank';button.rel='noopener';
            button.onclick=event=>{
              if(event.ctrlKey||event.metaKey||event.shiftKey||event.altKey)return;
              event.preventDefault();this.selectGame(row.game);
            };
            if(this.game===`${this.iteration}/${row.game}`)button.setAttribute('aria-current','true');
            this.list.append(button);
          }else button=this.button('',()=>{},true);
          button.classList.add('games-row');button.dataset.game=row.game;
          if(Number.isFinite(row.moves)){
            const contrast=maxMoves===minMoves?1:(row.moves-minMoves)/(maxMoves-minMoves);
            button.style.setProperty('--move-contrast',`${contrast*100}%`);
          }
          for(const [name,text] of [['word','Game'],['number',row.game],['count',row.moves],['moves','moves'],['result',(row.result||'—').replace(/^([BW]\+)(\d+(?:\.\d+)?)$/,(_,winner,margin)=>winner+Number(margin).toFixed(0))]]){
            const span=document.createElement('span');span.className=`games-${name}`;span.textContent=text;
            if(name==='result'){
              const winner=/^([BW])(\+.+)$/.exec(text);
              if(winner){
                const letter=document.createElement('span');
                letter.className=`games-winner-${winner[1].toLowerCase()}`;letter.textContent=winner[1]+'+';
                const margin=document.createElement('span');margin.className='games-margin';margin.textContent=winner[2].slice(1);
                const numeric=/^[BW]\+(\d+(?:\.\d+)?)$/.exec(row.result||'');
                const contrast=numeric&&maxMargin>0?Number(numeric[1])/maxMargin:0;
                margin.style.setProperty('--result-contrast',`${contrast*100}%`);
                span.replaceChildren(letter,margin);
              }
            }
            button.append(span);
          }
          if(!row.available)button.title='SGF unavailable';
        }
      }
    } catch(error){if(serial===this.serial)this.message.textContent=error.message;}
  }
  async selectGame(index,artifact=null,signal) {
    const iteration=this.iteration,serial=++this.serial;
    this.message.textContent=artifact?'Loading game…':`Loading r${iteration}, game ${index}…`;
    try {
      let result;
      if(artifact){
        const response=await fetch('/api/rated-game?'+new URLSearchParams({path:artifact.path}),{cache:'no-store'});
        result=await response.json();
        if(!response.ok)throw new Error(result.error||`HTTP ${response.status}`);
      }else result=await this.request({iteration,game:index},signal);
      if(serial!==this.serial)return;
      if(!window.ContinugoViewer){
        TrainingGames.bundle??=new Promise((resolve,reject)=>{
          const script=document.createElement('script');script.src='/training-viewer.js';
          script.onload=resolve;script.onerror=()=>{TrainingGames.bundle=null;reject(new Error('Viewer bundle missing. Build ../continugo/frontend/viewer/dist/continugo-viewer.js first.'));};document.head.append(script);
        });
        await TrainingGames.bundle;
      }
      if(serial!==this.serial)return;
      if(this.viewer)this.viewer.update({sgf:result.sgf,move:0});
      else this.viewer=ContinugoViewer.mount(this.board,{sgf:result.sgf,move:0,showPolicy:true});
      this.panel.classList.add('viewing-game');
      this.sgf=result.sgf;this.copyStatus.textContent='';
      this.evaluations=result.evaluations||[];
      this.panel.querySelector('.games-info').hidden=false;
      this.panel.querySelector('.games-komi').textContent=`komi ${result.komi??'—'}`;
      this.moves=result.moves;this.ply=0;this.slider.max=this.moves;this.controls.hidden=false;
      if(!artifact){this.game=`${iteration}/${index}`;this.updateURL();}
      this.message.textContent=(artifact?`${artifact.black} vs ${artifact.white} · ${artifact.result||'unfinished'}`:`${this.acrossFamilies?this.iterationFamily+' ':''}r${iteration}g${index}`)+` · ${result.board_size}×${result.board_size}`;
      this.move(0);
      if(artifact)this.panel.focus({preventScroll:true});
      for(const button of this.list.querySelectorAll('button,a'))button.removeAttribute('aria-current');
      this.list.querySelector(`[data-game="${index}"]`)?.setAttribute('aria-current','true');
    } catch(error){if(serial===this.serial)this.message.textContent=error.message;}
  }
  async copySGF() {
    if(!this.sgf)return;
    const sgf=this.sgf;
    try {
      let copied=false;
      if(navigator.clipboard?.writeText){
        try {await navigator.clipboard.writeText(sgf);copied=true;} catch {}
      }
      // The public dashboard uses HTTP, where the modern Clipboard API is absent.
      if(!copied){
        const field=document.createElement('textarea');field.value=sgf;
        field.style.cssText='position:fixed;left:0;top:0;opacity:0';
        const focus=document.activeElement;
        document.body.append(field);
        try {field.select();if(!document.execCommand('copy'))throw new Error('Clipboard unavailable');}
        finally {field.remove();focus?.focus({preventScroll:true});}
      }
      if(this.sgf===sgf)this.copyStatus.textContent='SGF copied';
    } catch {this.copyStatus.textContent='Could not copy SGF. Check clipboard permissions.';}
  }
  move(ply) {
    if(!this.viewer)return;
    this.ply=Math.max(0,Math.min(this.moves,ply));this.slider.value=this.ply;
    this.controls.querySelector('.games-move').textContent=`${this.ply} / ${this.moves}`;
    this.viewer.update({move:this.ply});
    const policy=this.evaluations?.[this.ply+1];
    const visits=policy?.pass_visits,total=policy?.policy_visits;
    this.panel.querySelector('.games-pass').textContent=Number.isFinite(visits)&&Number.isFinite(total)
      ?`pass: ${visits} / ${total}`:'pass: —';
    const estimate=this.evaluations?.[this.ply];
    for(const kind of ['win','score']){
      const gauge=this.panel.querySelector(`[data-estimate="${kind}"]`),track=gauge.querySelector('.games-track');
      const value=estimate?.[kind==='win'?'win_pct':'score'],valid=Number.isFinite(value);
      const bounded=valid?Math.max(kind==='win'?0:-100,Math.min(100,value)):0;
      const output=gauge.querySelector('output');
      const prefix=kind==='score'&&valid&&value!==0?(value>0?'B+':'W+'):'';
      const label=!valid?'—':kind==='win'?`${value.toFixed(0)}%`:Math.abs(value).toFixed(0);
      if(kind==='score'){
        const scoreLabel=output.querySelector('.games-score-value');
        scoreLabel.textContent=label;scoreLabel.dataset.prefix=prefix;
      }else output.textContent=label;
      track.classList.toggle('unknown',!valid);
      const blackShare=!valid?50:kind==='win'?bounded:(bounded+100)/2;
      track.style.setProperty('--black-share',`${blackShare}%`);
      gauge.classList.toggle('white-leading',blackShare<50);
      const sigma=estimate?.score_stddev,hasSigma=kind==='score'&&valid&&Number.isFinite(sigma)&&sigma>=0;
      const stripe=hasSigma&&sigma>0?scoreStripe(value,sigma):null;
      track.classList.toggle('score-uncertainty',!!stripe);
      track.style.setProperty('--score-stops',stripe?.stops??'');
      gauge.style.setProperty('--estimate-color',stripe?.textColor??(blackShare>=50?'#fff':'#171717'));
      const spreadLabel=hasSigma?sigma.toFixed(0):'';
      if(kind==='win')output.dataset.leading=valid?`${Math.max(value,100-value).toFixed(0)}%`:label;
      else {
        const spread=output.querySelector('.games-score-stddev');
        spread.hidden=!hasSigma;
        spread.textContent=hasSigma?`±${spreadLabel}`:'';
      }
      const scoreText=hasSigma?`Black score margin: ${value.toFixed(1)} ± ${spreadLabel} points (1σ)`:`${prefix}${label}`;
      if(hasSigma)gauge.setAttribute('title',scoreText);else gauge.removeAttribute('title');
      if(valid)track.setAttribute('aria-valuenow',bounded);else track.removeAttribute('aria-valuenow');
      track.setAttribute('aria-valuetext',valid?(kind==='win'?`${value.toFixed(1)}% Black win probability`:scoreText):'No recorded estimate');
    }
  }
}
