'use strict';
// Recorded SGFs only: browsing never starts an inference worker.
class TrainingGames {
  constructor(panel) {
    this.panel=panel;this.iteration=null;this.game=null;this.viewer=null;this.serial=0;
    panel.innerHTML='<aside class="games-list" aria-label="Iterations and games"></aside><section class="games-replay"><p class="games-message">Choose an iteration.</p><div class="games-board"></div><div class="games-controls" hidden><button data-step="start" aria-label="First move">|◀</button><button data-step="-1" aria-label="Previous move">◀</button><input type="range" min="0" value="0" aria-label="Move"><button data-step="1" aria-label="Next move">▶</button><button data-step="end" aria-label="Last move">▶|</button><span class="games-move"></span><button class="games-copy">Copy SGF</button><span class="games-copy-status" role="status"></span></div></section>';
    this.list=panel.querySelector('.games-list');this.message=panel.querySelector('.games-message');
    this.board=panel.querySelector('.games-board');this.controls=panel.querySelector('.games-controls');
    this.slider=this.controls.querySelector('input');
    this.slider.oninput=()=>this.move(Number(this.slider.value));
    this.copyButton=this.controls.querySelector('.games-copy');
    this.copyStatus=this.controls.querySelector('.games-copy-status');
    this.copyButton.onclick=()=>this.copySGF();
    for(const button of this.controls.querySelectorAll('button[data-step]'))button.onclick=()=>{
      const step=button.dataset.step;this.move(step==='start'?0:step==='end'?this.moves:this.ply+Number(step));
    };
  }
  async request(extra={}) {
    const response=await fetch('/api/training-games?'+new URLSearchParams({lineage:this.lineage,family:this.family,...extra}),{cache:'no-store'});
    const result=await response.json();if(!response.ok)throw new Error(result.error||`HTTP ${response.status}`);return result;
  }
  button(label,action,disabled=false,current=false) {
    const button=document.createElement('button');button.textContent=label;button.disabled=disabled;
    if(current)button.setAttribute('aria-current','true');button.onclick=action;this.list.append(button);
  }
  async refresh(lineage,family) {
    if(this.lineage!==lineage||this.family!==family){
      this.serial++;this.viewer?.destroy();this.viewer=null;this.iteration=null;this.game=null;
      this.sgf=null;this.controls.hidden=true;this.message.textContent='Choose an iteration.';
    }
    this.lineage=lineage;this.family=family;
    await this.showList();
  }
  async showList() {
    const serial=++this.serial;
    try {
      const result=await this.request(this.iteration==null?{}:{iteration:this.iteration});
      if(serial!==this.serial)return;
      this.list.replaceChildren();
      if(this.iteration==null){
        for(const row of result.iterations)this.button(`r${row.iteration} · ${row.board_sizes.map(s=>`${s}×${s}`).join(', ')} · ${row.games} games`,()=>{
          this.iteration=row.iteration;this.showList();
        });
        if(!result.iterations.length)this.list.textContent='No recorded self-play games available.';
      } else {
        this.button('..',()=>{this.iteration=null;this.showList();});
        for(const row of result.games)this.button(`Game ${row.game} · ${row.board_size}×${row.board_size} · ${row.moves} moves${row.available?'':' · unavailable'}`,
          ()=>this.selectGame(row.game),!row.available,this.game===`${this.iteration}/${row.game}`);
      }
    } catch(error){if(serial===this.serial)this.message.textContent=error.message;}
  }
  async selectGame(index) {
    const iteration=this.iteration,serial=++this.serial;
    this.message.textContent=`Loading r${iteration}, game ${index}…`;
    try {
      const result=await this.request({iteration,game:index});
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
      this.sgf=result.sgf;this.copyStatus.textContent='';
      this.moves=result.moves;this.ply=0;this.slider.max=this.moves;this.controls.hidden=false;
      this.game=`${iteration}/${index}`;this.message.textContent=`r${iteration} · Game ${index} · ${result.board_size}×${result.board_size}`;
      this.move(0);
      for(const button of this.list.querySelectorAll('button'))button.removeAttribute('aria-current');
      this.list.children[index]?.setAttribute('aria-current','true');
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
  }
}
