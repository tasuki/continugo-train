"""Exercise the page's actual selection, navigation and chart setup in Node."""

import json
import shutil
import subprocess
import unittest
from pathlib import Path


@unittest.skipUnless(shutil.which("node"), "Node.js is needed for the page tests")
class TrainingPageTests(unittest.TestCase):
    def setUp(self):
        self.page = (
            Path(__file__).resolve().parents[1] / "python/continugo_train/training.html"
        ).read_text()

    def functions(self, *names):
        return "\n".join(
            "function "
            + name
            + "("
            + self.page.split("function " + name + "(", 1)[1].split("\nfunction ", 1)[0]
            for name in names
        )

    def run_js(self, script):
        result = subprocess.run(
            [shutil.which("node"), "--input-type=module", "-e", script],
            check=False,
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_in_page_navigation_fetches_only_the_active_view(self):
        script = "import assert from 'node:assert/strict';\n" + """
const origin='http://localhost';
const metrics='/training?lineage=A&scope=recent&tab=metrics';
const policies='/training?lineage=A&tab=policies';
let location=new URL(policies,origin), poll, pushed=0;
const history={pushState(_state,_title,href){pushed++;location=new URL(href,origin);},
 replaceState(_state,_title,href){location=new URL(href,origin);}};
const nodes=new Map(), listeners={};
function node(){return {hidden:false,append(){},replaceChildren(){},setAttribute(){}};}
const document={hidden:false,getElementById(id){if(!nodes.has(id))nodes.set(id,node());return nodes.get(id);},
 querySelectorAll:()=>[],createElement:node,head:{append(){throw Error('Unexpected script load');}},
 addEventListener(type,handler){listeners[type]=handler;}};
const window={addEventListener(type,handler){listeners[type]=handler;},scrollTo(){}};
function setInterval(handler){poll=handler;}
function click(href,extra={}){
 const anchor={href,target:'',hasAttribute:()=>false};let prevented=false;
 listeners.click({button:0,target:{closest:()=>anchor},preventDefault(){prevented=true;},...extra});
 return prevented;
}
const calls=[];let releasePolicy;
async function fetch(path,{signal}){
 calls.push({path,signal});
 if(path==='/api/empty-board?lineage=A&scope=recent')await new Promise(resolve=>{releasePolicy=resolve;});
 const value=path==='/api/training'?{files:[],lineages:[{id:'A',files:['metrics.csv','timing.csv','volume.csv'],families:['cg1']}]}:
  path.startsWith('/api/training-recent')?[{family:'cg1',run:'run1',iteration:2,global_iteration:2}]:{lineages:{}};
 return {ok:true,json:async()=>value,text:async()=> 'family,global_iteration\\n'};
}
const settle=()=>new Promise(resolve=>setImmediate(resolve));
const requested=()=>calls.splice(0).map(call=>call.path);
"""
        script += self.page.split("<script>\n", 1)[1].split("</script>", 1)[0]
        script += """
await settle();
assert.deepEqual(requested(),['/api/training','/api/empty-board?lineage=A']);
assert.equal($('policies-panel').hidden,false);
assert.equal(click(metrics,{ctrlKey:true}),false);
assert.equal(click('/?sgf=example'),false);
assert.equal(pushed,0);
assert.equal(click(metrics),true);
await settle();
assert.equal(pushed,1);
assert.deepEqual(requested(),['/artifacts/A/metrics.csv','/api/training-recent?lineage=A']);
assert.equal($('metrics-panel').hidden,false);
assert.equal($('policies-panel').hidden,true);
assert.match($('status').textContent,/1 recent lineage iterations/);
click('/training?lineage=A&scope=recent&tab=policies');
await settle();
const slow=calls.pop();assert.equal(slow.path,'/api/empty-board?lineage=A&scope=recent');
// Back while a request is in flight: ignore old results and reuse completed CSVs.
location=new URL(metrics,origin);listeners.popstate();releasePolicy();
await settle();
assert.ok(slow.signal.aborted);
assert.equal(location.href,origin+metrics);
assert.equal($('policies-panel').hidden,true);
assert.deepEqual(requested(),[]);
assert.equal(pushed,2);
poll();await settle();
assert.deepEqual(requested(),['/api/training','/artifacts/A/metrics.csv','/api/training-recent?lineage=A']);
document.hidden=true;poll();await settle();assert.deepEqual(requested(),[]);
"""
        self.run_js(script)

    def test_replay_arrow_keys_move_once(self):
        replay = (
            Path(__file__).resolve().parents[1] / "python/continugo_train/training-games.js"
        ).read_text()
        panel_handler = replay.split("panel.addEventListener('keydown',", 1)[1].split("\n    });", 1)[0]
        window_handler = self.page.split("window.addEventListener('keydown',", 1)[1].split("\n});", 1)[0]
        self.run_js("import assert from 'node:assert/strict';\n" + """
const tab='games';
const gamesBrowser={viewer:{},ply:5,move(ply){this.ply=ply;}};
const panelHandler=(function(){return """ + panel_handler + """};}).call(gamesBrowser);
const windowHandler=""" + window_handler + """};
function key(key, target='board'){
  return {key,defaultPrevented:false,
    target:{matches(){return target==='input';}},
    preventDefault(){this.defaultPrevented=true;}};
}
for(const [arrow,delta] of [['ArrowRight',1],['ArrowLeft',-1]]){
  gamesBrowser.ply=5;
  const event=key(arrow);
  panelHandler(event);windowHandler(event);
  assert.equal(gamesBrowser.ply,5+delta,'focused replay moves once');
  gamesBrowser.ply=5;
  windowHandler(key(arrow));
  assert.equal(gamesBrowser.ply,5+delta,'page shortcut still works');
  const inputEvent=key(arrow,'input');
  panelHandler(inputEvent);windowHandler(inputEvent);
  assert.equal(gamesBrowser.ply,5+delta,'inputs keep native navigation');
}
""")

    def test_training_game_rows_are_viewer_links(self):
        script = "import assert from 'node:assert/strict';\n"
        script += (Path(__file__).resolve().parents[1] / "python/continugo_train/training-games.js").read_text()
        script += """
const document={createElement(tag){return {tag,children:[],dataset:{},style:{setProperty(){}},
 classList:{add(){}},setAttribute(){},append(...nodes){this.children.push(...nodes);}};}};
const browser=Object.create(TrainingGames.prototype);
browser.panel={classList:{remove(){}}};browser.message={};browser.serial=0;
browser.list={children:[],replaceChildren(){this.children=[];},append(node){this.children.push(node);}};
browser.lineage='A';browser.family='cg1';browser.iteration=2;
browser.request=async()=>({games:[{game:3,available:true,moves:5},{game:4,available:false,moves:8}]});
let selected=null;browser.selectGame=index=>{selected=index;};
await browser.showList();
const link=browser.list.children[1];assert.equal(link.tag,'a');assert.equal(link.target,'_blank');
const viewerUrl=new URL(link.href,'http://localhost');
assert.equal(viewerUrl.pathname,'/');assert.equal(viewerUrl.hash,'#move=0');
const url=new URL(viewerUrl.searchParams.get('sgf'),'http://localhost');
assert.equal(url.searchParams.get('format'),'sgf');assert.equal(url.searchParams.get('game'),'3');
assert.equal(url.searchParams.get('iteration'),'2');assert.equal(url.searchParams.get('lineage'),'A');
assert.equal(url.searchParams.get('family'),'cg1');
for(const key of ['ctrlKey','metaKey','shiftKey','altKey']){
 link.onclick({[key]:true,preventDefault(){assert.fail('native link navigation must work');}});
 assert.equal(selected,null);
}
let prevented=false;link.onclick({preventDefault(){prevented=true;}});
assert.equal(prevented,true);assert.equal(selected,3);
assert.equal(browser.list.children[2].tag,'button');assert.equal(browser.list.children[2].disabled,true);
"""
        self.run_js(script)

    def test_existing_score_stripe_renders_recorded_spread_and_clips_overflow(self):
        script = "import assert from 'node:assert/strict';\n"
        script += (Path(__file__).resolve().parents[1] / "python/continugo_train/training-games.js").read_text()
        script += """
assert.equal(scoreStripe(0,20).stops,'rgb(0,0,0) 0%, rgb(0,0,0) 40%, rgb(255,255,255) 60%, rgb(255,255,255) 100%');
assert.equal(scoreStripe(100,20).stops,'rgb(0,0,0) 0%, rgb(0,0,0) 90%, rgb(128,128,128) 100%');
assert.equal(scoreStripe(150,20).stops,'rgb(0,0,0) 0%, rgb(0,0,0) 100%');
assert.equal(scoreStripe(-150,20).stops,'rgb(255,255,255) 0%, rgb(255,255,255) 100%');
assert.equal(scoreStripe(0,200).stops,'rgb(64,64,64) 0%, rgb(191,191,191) 100%');
assert.doesNotMatch(scoreStripe(Number.MAX_VALUE,Number.MAX_VALUE).stops,/NaN|Infinity/);
const node=()=>({dataset:{},attrs:new Map(),style:{setProperty(key,value){this[key]=value;}},
 classList:new Set(),setAttribute(key,value){this.attrs.set(key,value);},removeAttribute(key){this.attrs.delete(key);}});
function gauge(){
 const g=node(),track=node(),output=node(),value=node(),spread=node();
 for(const el of [g,track])el.classList.toggle=(k,on)=>on?el.classList.add(k):el.classList.delete(k);
 g.querySelector=s=>s==='output'?output:track;
 output.querySelector=s=>s==='.games-score-value'?value:spread;
 return {g,track,output,value,spread};
}
const score=gauge(),win=gauge(),pass=node();
const browser=Object.create(TrainingGames.prototype);
browser.panel={querySelector:s=>s.includes('score')?score.g:s.includes('win')?win.g:pass};
browser.controls={querySelector:node};browser.viewer={update(){}};browser.slider={};browser.moves=4;
browser.evaluations=[null,{score:125,score_stddev:40.7,win_pct:70},{score:-42,win_pct:30},
 {score:4,score_stddev:0},{score:null,score_stddev:10}];
browser.move(1);
assert.ok(score.track.classList.has('score-uncertainty'));
assert.equal(score.value.dataset.prefix,'B+');assert.equal(score.value.textContent,'125');
assert.equal(score.spread.textContent,'±41');assert.equal(score.spread.hidden,false);
assert.equal(score.track.attrs.get('aria-valuenow'),100);
assert.equal(score.track.attrs.get('aria-valuetext'),'Black score margin: 125.0 ± 41 points (1σ)');
assert.equal(score.g.attrs.get('title'),score.track.attrs.get('aria-valuetext'));
assert.equal(win.output.textContent,'70%');assert.ok(!win.track.classList.has('score-uncertainty'));
assert.ok(!score.g.classList.has('white-leading') && !win.g.classList.has('white-leading'));
browser.move(2);
assert.ok(score.g.classList.has('white-leading') && win.g.classList.has('white-leading'));
assert.equal(win.output.dataset.leading,'70%');
assert.equal(win.track.attrs.get('aria-valuenow'),30);
assert.ok(!score.track.classList.has('score-uncertainty'));
assert.equal(score.track.style['--score-stops'],'');
assert.equal(score.track.style['--black-share'],'29%');
assert.equal(score.value.dataset.prefix,'W+');assert.equal(score.value.textContent,'42');
assert.equal(score.track.attrs.get('aria-valuetext'),'W+42');assert.ok(!score.g.attrs.has('title'));
assert.equal(score.spread.hidden,true);assert.equal(score.spread.textContent,'');
browser.move(3);
assert.ok(!score.track.classList.has('score-uncertainty'));
assert.match(score.g.attrs.get('title'),/± 0 points/);
assert.equal(score.spread.textContent,'±0');assert.equal(score.spread.hidden,false);
browser.move(4);
assert.equal(score.value.textContent,'—');assert.ok(!score.g.attrs.has('title'));
assert.equal(score.spread.hidden,true);
"""
        self.run_js(script)

    def test_game_deep_links(self):
        script = "import assert from 'node:assert/strict';\n"
        script += self.functions("trainingURL").split("\nfunction breadcrumbItems", 1)[0]
        script += self.functions("setURL").split("\nasync function render", 1)[0] + "\n"
        script += (Path(__file__).resolve().parents[1] / "python/continugo_train/training-games.js").read_text()
        script += """
let selected='20261122',family='cg15',tab='games';
let location=new URL('http://localhost/training?lineage=20261122&family=cg15&tab=games&iteration=2&game=17');
const history={replaceState(_a,_b,url){location=new URL(url,location);}};
setURL();assert.equal(location.searchParams.get('game'),'17');
const browser=Object.create(TrainingGames.prototype);browser.serial=0;
browser.panel={classList:{remove(){}},querySelector(){return {};}};browser.controls={};browser.message={};
browser.showList=async()=>{};
browser.selectGame=async index=>{browser.game=`${browser.iteration}/${index}`;};
await browser.refresh(selected,family);
assert.equal(browser.iteration,2);assert.equal(browser.game,'2/17');
browser.game='2/18';browser.updateURL();
assert.equal(location.searchParams.get('game'),'18');
browser.iteration=null;browser.game=null;browser.updateURL();
assert.equal(location.searchParams.has('iteration'),false);
assert.equal(location.searchParams.has('game'),false);
location.searchParams.set('iteration','2');location.searchParams.set('game','18');
family='cg14';setURL();
assert.equal(location.searchParams.has('game'),false);
await browser.refresh(selected,family);assert.equal(browser.iteration,null);
location.searchParams.set('iteration','-1');location.searchParams.set('game','NaN');
browser.family=null;await browser.refresh(selected,family);
assert.equal(browser.iteration,null);
family='';location=new URL('http://localhost/training?lineage=20261122&scope=recent&tab=games&game-family=cg16&run=run16&iteration=2&game=17');
setURL(true);
const acrossFamilies={recent:true,families:['cg15','cg16'],ranks:new Map()};
await browser.refresh(selected,family,acrossFamilies);
assert.equal(browser.iteration,2);assert.equal(browser.game,'2/17');
assert.deepEqual(Object.fromEntries(browser.query({iteration:2,game:17})),
  {lineage:'20261122',family:'cg16',run:'run16',iteration:'2',game:'17'});
assert.equal(location.searchParams.get('family'),null);
assert.equal(location.searchParams.get('game-family'),'cg16');
browser.clearIteration();browser.updateURL();
for(const key of ['game-family','run','iteration','game'])assert.equal(location.searchParams.has(key),false);
assert.equal(location.searchParams.get('scope'),'recent');
"""
        self.run_js(script)

    def test_breadcrumbs_and_direct_tab_links(self):
        self.assertNotIn("<select", self.page.split('<section id="policy-value-panel"', 1)[0])
        self.assertNotIn('id="boards"', self.page)
        self.assertNotIn('id="stats"', self.page)
        header = self.page.split("<header>", 1)[1].split("</header>", 1)[0]
        for obsolete in (
            ">Play<",
            ">Artifacts<",
            ">Python & reports<",
            "Observatory",
            'id="heading"',
        ):
            self.assertNotIn(obsolete, header)
        self.assertIn('<h1 id="breadcrumbs">', header)
        self.assertIn('<span class="control-label">Iterations</span>', self.page)
        script = "import assert from 'node:assert/strict';\n"
        script += "const trainingTabs = " + self.page.split("const trainingTabs = ", 1)[1].split(";\n", 1)[0] + ";\n"
        script += self.functions("trainingURL", "breadcrumbItems", "updateNavigation")
        script += """
assert.equal(trainingURL('','','ratings'),'/training');
assert.deepEqual(breadcrumbItems('','','ratings'),[{label:'Training overview',href:null}]);
assert.deepEqual(breadcrumbItems('20261122','','ratings'),[
  {label:'Training overview',href:'/training'},
  {label:'Lineage 20261122',href:null}
]);
assert.deepEqual(breadcrumbItems('20261122','cg14','iterations'),[
  {label:'Training overview',href:'/training?tab=iterations'},
  {label:'Lineage 20261122',href:'/training?lineage=20261122&tab=iterations'},
  {label:'cg14',href:null}
]);
const choices={};
function choiceLinks(id,items,current){choices[id]={items,current};}
let selected='20261122',family='cg14',tab='metrics';
updateNavigation({lineages:[{id:'20261111'},{id:'20261122'}]},['cg11','cg14']);
assert.equal(choices.lineages.current,'20261122');
assert.deepEqual(choices.lineages.items.map(c=>c.href),[
  '/training?tab=metrics',
  '/training?lineage=20261111&tab=metrics',
  '/training?lineage=20261122&tab=metrics'
]);
assert.equal(choices.families.current,'cg14');
assert.deepEqual(choices.families.items.map(c=>c.label),['All','Recent 100','cg11','cg14']);
assert.deepEqual(choices.families.items.map(c=>c.href),[
  '/training?lineage=20261122&tab=metrics',
  '/training?lineage=20261122&scope=recent&tab=metrics',
  '/training?lineage=20261122&family=cg11&tab=metrics',
  '/training?lineage=20261122&family=cg14&tab=metrics'
]);
assert.equal(choices.tabs.current,'metrics');
assert.deepEqual(choices.tabs.items.map(c=>c.label),['Ratings','Iterations','Metrics','Games','Empty-board policies','Policy & value']);
assert.deepEqual(choices.tabs.items.map(c=>c.href),[
  '/training?lineage=20261122&family=cg14',
  '/training?lineage=20261122&family=cg14&tab=iterations',
  '/training?lineage=20261122&family=cg14&tab=metrics',
  '/training?lineage=20261122&family=cg14&tab=games',
  '/training?lineage=20261122&family=cg14&tab=policies',
  '/training?lineage=20261122&family=cg14&tab=policy-value'
]);
family='';
updateNavigation({lineages:[{id:selected}]},['cg11','cg14'],true);
assert.equal(choices.families.items.find(c=>c.value===choices.families.current).label,'Recent 100');
assert.deepEqual(choices.tabs.items.map(c=>c.href),[
  '/training?lineage=20261122&scope=recent',
  '/training?lineage=20261122&scope=recent&tab=iterations',
  '/training?lineage=20261122&scope=recent&tab=metrics',
  '/training?lineage=20261122&scope=recent&tab=games',
  '/training?lineage=20261122&scope=recent&tab=policies',
  '/training?lineage=20261122&scope=recent&tab=policy-value'
]);
assert.deepEqual(breadcrumbItems(selected,'','metrics',true).slice(1),[
  {label:'Lineage 20261122',href:'/training?lineage=20261122&tab=metrics'},
  {label:'Recent 100',href:null}
]);
tab='games';updateNavigation({lineages:[{id:selected}]},['cg11','cg14']);
assert.equal(choices.tabs.items.find(c=>c.value==='games').href,'/training?lineage=20261122&tab=games');
assert.equal(choices.families.items[1].href,'/training?lineage=20261122&scope=recent&tab=games');
trainingTabs.push(['future','Future']);
tab='future';updateNavigation({lineages:[{id:selected}]},['cg11','cg14'],true);
assert.equal(choices.tabs.items.at(-1).href,'/training?lineage=20261122&scope=recent&tab=future');
assert.equal(choices.families.items[1].href,choices.tabs.items.at(-1).href);
assert.ok(choices.tabs.items.every(c=>new URL(c.href,'http://localhost').searchParams.get('scope')==='recent'));
"""
        self.run_js(script)

    def test_recent_window_uses_distinct_lineage_iterations_across_families(self):
        script = "import assert from 'node:assert/strict';\n"
        script += self.functions("networkFilter", "recentIterations")
        script += """
const row=i=>({global_iteration:String(i),family:i<=80?'cg1':'cg2',iteration:String(i<=80?i:i-80)});
const volume=Array.from({length:110},(_,i)=>row(110-i));
const metrics=[row(109),row(109),row(30)];
const timing=[row(111),row(112)];
const scope=recentIterations(volume,metrics,timing);
assert.equal(scope.count,100);
assert.equal(volume.filter(scope.includes).length,98);
assert.deepEqual([row(12),row(13),row(79),row(81),row(112)].map(scope.includes),[false,true,true,true,true]);
assert.deepEqual(['random','cg1-r0012','cg1-r0013','cg2-r0001','cg2-r0032'].map(scope.includesNetwork),[false,false,true,true,true]);
assert.equal(recentIterations(rowsUntil(3),[row(3)]).count,3);
assert.equal(recentIterations([]).count,0);
function rowsUntil(n){return Array.from({length:n},(_,i)=>row(i+1));}
"""
        self.run_js(script)

    def test_lineage_game_list_filters_and_sorts_by_run_and_iteration(self):
        script = "import assert from 'node:assert/strict';\n"
        script += (Path(__file__).resolve().parents[1] / "python/continugo_train/training-games.js").read_text()
        script += """
const browser=Object.create(TrainingGames.prototype);
const data={cg1:[{run:'run1',iteration:1},{run:'run1',iteration:8},{run:'run2',iteration:8}],
  cg16:[{run:'run3',iteration:11}],cg17:[{run:'run4',iteration:1,in_progress:true}]};
browser.request=async({family})=>({iterations:data[family].map(row=>({...row,board_sizes:[9],games:10}))});
browser.acrossFamilies={recent:true,families:['cg1','cg16','cg17'],ranks:new Map([
  ['cg1/run2/8',16],['cg16/run3/11',17],['cg16/run3/12',18]
])};
const rows=await browser.iterationList();
assert.deepEqual(rows.map(gameIterationKey),['cg17/run4/1','cg16/run3/11','cg1/run2/8']);
const labels=[];
const document={createElement:()=>({append(){}})};
browser.panel={classList:{remove(){}}};browser.serial=0;
browser.list={replaceChildren(){}};
browser.button=()=>({classList:{add(){}},append(label){labels.push(label.textContent);}});
await browser.showList();
assert.deepEqual(labels,['cg17 r   1','cg16 r  11','cg1 r   8']);
browser.acrossFamilies.recent=false;
assert.equal((await browser.iterationList()).length,5);
"""
        self.run_js(script)

    def test_champion_wins_selection(self):
        script = "import assert from 'node:assert/strict';\n"
        script += r"const net = name => /^(.*)-r(\d+)$/.exec(name);" + "\n"
        script += self.functions("championWinIndices", "championMatchup")
        script += """
const data={names:['random','cg1-r0001','cg10-r0001','cg2-r0001'],wins:[
 ['','0','',''],['0','','2',''],['','3','',''],['','','','']
],games:{}};
const catalog={lineages:[{id:'A',history:['random','cg1-r0001','cg10-r0001']},{id:'B',history:['random','cg2-r0001']}]};
const names=(lineage,family)=>championWinIndices(data,catalog,lineage,family).map(r=>r.name);
assert.deepEqual(names('A','cg1'),['random','cg1-r0001']); // Draw-only matchup counts.
assert.deepEqual(names('A','cg10'),['cg10-r0001']);
assert.deepEqual(names('B',''),['cg2-r0001']);
assert.deepEqual(names('',''),data.names);
assert.deepEqual(names('A','cg2'),['cg2-r0001']); // Family-mode data is scoped by the API, not promotion history.
assert.equal(championMatchup(data,1,2).fraction,0.4);
assert.equal(championMatchup(data,0,1).fraction,null);
assert.equal(championMatchup(data,0,2).fraction,null);
data.wins[0][1]='';data.wins[1][0]='';
assert.deepEqual(names('A','cg1'),['cg1-r0001']);
data.games['0:1']=[{name:'unfinished'}];
assert.deepEqual(names('A','cg1'),['random','cg1-r0001']);
"""
        self.run_js(script)

    def test_native_champion_wins_game_links(self):
        script = "import assert from 'node:assert/strict';\n"
        script += r"const net = name => /^(.*)-r(\d+)$/.exec(name);" + "\n"
        script += self.functions("championWinIndices", "championMatchup", "championWinColor", "matchupGameList", "matchupGameLink", "renderChampionWinTable")
        script += """
const nodes=[];
function element(tag,text,parent){
 const classes=new Set();
 const node={tag,textContent:text,children:[],style:{},classList:{add(...items){items.forEach(x=>classes.add(x));},remove(...items){items.forEach(x=>classes.delete(x));},contains(x){return classes.has(x);}},
  append(...items){this.children.push(...items);},replaceChildren(...items){this.children=items;},
  setAttribute(){},querySelectorAll(){return [];},focus(){},scrollIntoView(){}};
 nodes.push(node);if(parent)parent.append(node);return node;
}
function link(text,href,parent){const node=element('a',text,parent);node.href=href;return node;}
const panel=element('section'),$=()=>panel,tab='ratings',selected='A',family='cg1';
const catalog={lineages:[{id:'A',history:['cg1-r0001']}]};
const data={size:13,names:['random','cg1-r0001'],wins:[['','1'],['2','']],
 games:{'0:1':[{sgf:'A/sgfs/game.sgf',nn:'A/sgfs/game.nn.html',name:'game.sgf',black:'cg12-r0060',white:'cg14-r0035',result:'W+3',moves:123,date:'2026-11-22',path:'artifacts/A/sgfs/game.sgf'}]}
};
renderChampionWinTable(data,catalog,panel);
assert.ok(nodes.some(n=>n.textContent==='13×13 · Network head-to-head wins'));
assert.equal(nodes.some(n=>n.tag==='iframe'),false);
const cell=nodes.find(n=>n.tag==='td'&&n.onclick);assert.ok(cell);
cell.onpointerenter();
assert.ok(cell.classList.contains('selected'));
assert.equal(nodes.filter(n=>n.classList.contains('mirror')).length,1);
assert.equal(nodes.filter(n=>n.classList.contains('axis')).length,2);
const reverse=nodes.find(n=>n.classList.contains('mirror'));reverse.onfocus();
assert.ok(reverse.classList.contains('selected'));
assert.ok(cell.classList.contains('mirror'));
cell.onclick();
assert.ok(cell.classList.contains('chosen'));
assert.deepEqual(nodes.filter(n=>n.tag==='a').map(n=>n.href),['/?sgf=%2Fartifacts%2FA%2Fsgfs%2Fgame.sgf','/artifacts/A/sgfs/game.nn.html']);
assert.ok(nodes.some(n=>n.textContent==='random vs cg1-r0001'));
assert.equal(nodes.find(n=>n.tag==='a').target,'_blank');
assert.ok(nodes.some(n=>n.textContent==='cg12-r0060'&&n.className==='matchup-player-black'));
assert.ok(nodes.some(n=>n.textContent==='cg14-r0035'&&n.className==='matchup-player-white'));
assert.ok(nodes.some(n=>n.className==='matchup-result'&&n.textContent==='W+3'));
const metadata=nodes.find(n=>n.className==='matchup-game-meta');
assert.equal(metadata.textContent,'123 moves · 2026-11-22');
const gameRow=nodes.find(n=>n.tag==='li'&&n.children.includes(metadata));
assert.ok(gameRow.children.includes(nodes.find(n=>n.className==='matchup-game-link')));
assert.ok(gameRow.children.some(n=>n.textContent==='nn.html'));
let opened=null;
class TrainingGames {
 constructor(panel){this.list={};assert.equal(panel.className,'mutual-games-replay');}
 selectGame(index,game){opened=game;}
}
let prevented=false;
nodes.find(n=>n.tag==='a').onclick({preventDefault(){prevented=true;}});
assert.ok(prevented);assert.equal(opened.result,'W+3');
"""
        self.run_js(script)

    def test_rated_replay_survives_panel_rebuild_and_row_clicks(self):
        script = "import assert from 'node:assert/strict';\n"
        script += self.functions("matchupGameList", "matchupGameLink")
        script += """
function element(tag,textContent,parent){
 const node={tag,textContent,children:[],hidden:false,
  append(child){child.remove();this.children.push(child);child.parent=this;},
  remove(){if(this.parent)this.parent.children=this.parent.children.filter(c=>c!==this);this.parent=null;},
  replaceChildren(...children){for(const c of [...this.children])c.remove();for(const c of children)this.append(c);},
  setAttribute(){},removeAttribute(){},querySelectorAll(){return [];},scrollIntoView(){}};
 if(parent)parent.append(node);return node;
}
function link(text,href,parent){return element('a',text,parent);}
const host=element('section'),$=id=>{assert.equal(id,'rated-replay-panel');return host;};
let loads=0,destroyed=0;
class TrainingGames {
 constructor(){this.list={};this.serial=0;this.ply=0;this.viewer={destroy(){destroyed++;}};}
 selectGame(){loads++;this.ply=0;}
}
const panel=element('section'),list=matchupGameList(panel);
const item=element('li',null,list),game={sgf:'game.sgf',path:'game.sgf',name:'game'};
const anchor=matchupGameLink(game,item,list);
const rowEvent={target:{closest(){return null;}},preventDefault(){}};
item.onclick(rowEvent);
assert.equal(loads,1);assert.equal(host.hidden,false);assert.equal(host.children[0],list.split);
const replay=list.replay;replay.ply=37;
// The periodic render rebuilds the source panel, not the promoted replay.
panel.replaceChildren();matchupGameList(panel);
assert.equal(host.activeList.replay,replay);assert.equal(replay.ply,37);assert.equal(loads,1);
// Report text and the already-handled SGF anchor must not trigger a row load.
item.onclick({target:{closest(){return {};}}});
item.onclick({target:{closest(){return anchor;}}});
assert.equal(loads,1);
// Closing hides both list and viewer, cancels pending loads and destroys the viewer.
list.children[0].children[0].onclick();
assert.equal(host.hidden,true);assert.equal(host.children.length,0);
assert.equal(destroyed,1);assert.equal(replay.serial,1);
"""
        self.run_js(script)

    def test_matchup_games_loaded_on_demand(self):
        script = "import assert from 'node:assert/strict';\nasync "
        script += self.functions("matchupGames")
        script += """
const selected='A';let calls=0;
async function fetch(url){
 calls++;const query=new URL(url,'http://localhost').searchParams;
 assert.equal(query.get('network'),'a');assert.equal(query.get('opponent'),'b');
 assert.equal(query.get('games'),'1');assert.equal(query.get('size'),'15');
 return {ok:true,json:async()=>({boards:[{size:15,names:['b','a'],games:{'0:1':[{name:'game'}]}}]})};
}
const data={size:15,names:['random','a','b'],games:{},game_counts:{'1:2':1}};
assert.equal(calls,0);
assert.deepEqual(await matchupGames(data,1,2),[{name:'game'}]);
assert.deepEqual(await matchupGames(data,2,1),[{name:'game'}]);
assert.equal(calls,1);
"""
        self.run_js(script)

    def test_rating_selection_url(self):
        script = "import assert from 'node:assert/strict';\n"
        script += self.functions("ratingSelection", "saveRatingSelection").split("\nasync function renderNetworkOpponents", 1)[0]
        script += self.functions("setURL").split("\nasync function render", 1)[0]
        script += """
let location=new URL('http://localhost/training?lineage=A&family=cg1');
const history={replaceState(_a,_b,url){location=new URL(url,location);}};
let selected='A',family='cg1',tab='ratings';
const selection={networks:[{network:'cg1-r0002',lineage:'A'}],opponent:'random',board:'15'};
saveRatingSelection(selection);
assert.equal(location.searchParams.get('network'),'cg1-r0002');
assert.equal(location.searchParams.get('opponent'),'random');
setURL(); // Automatic refresh keeps selection.
let restored=ratingSelection();
assert.deepEqual(restored.networks,selection.networks);
assert.equal(restored.opponent,'random');assert.equal(restored.board,'15');
assert.deepEqual(ratingSelection(new URL(location.href)),restored); // Reload/deep link.
saveRatingSelection({...selection,opponent:'',board:''});
assert.equal(location.searchParams.has('opponent'),false);
saveRatingSelection(selection);family='cg2';setURL();
assert.equal(ratingSelection(),null); // A different family clears it.
saveRatingSelection(selection);saveRatingSelection(null);
assert.equal(ratingSelection(),null);
family='';setURL(true);saveRatingSelection(selection);setURL(true);
assert.equal(location.searchParams.get('scope'),'recent');
assert.deepEqual(ratingSelection().networks,selection.networks);
setURL();assert.equal(ratingSelection(),null); // Leaving Recent 100 clears the selection.
"""
        self.run_js(self.functions("trainingURL").split("\nfunction breadcrumbItems", 1)[0] + "\n" + script)

    def test_network_opponent_table(self):
        script = "import assert from 'node:assert/strict';\n"
        script += self.functions("ratingSelection", "saveRatingSelection").split("\nasync function renderNetworkOpponents", 1)[0]
        script += self.functions("championMatchup", "championWinColor", "matchupGameList", "matchupGameLink", "renderNetworkOpponentTable")
        script += """
const nodes=[];
function element(tag,textContent,parent){
 const node={tag,textContent,style:{},children:[],append(...items){this.children.push(...items);},
 replaceChildren(){this.children=[];},setAttribute(){},focus(){},scrollIntoView(){}};
 nodes.push(node);if(parent)parent.append(node);return node;
}
function link(text,href,parent){const node=element('a',text,parent);node.href=href;return node;}
const panel=element('section');
renderNetworkOpponentTable({size:9,names:['a','b','random'],
 wins:[['','3','0'],['1','',''],['0','','']],games:{
 '0:1':[{name:'game',sgf:'A/game.sgf',nn:null,path:'artifacts/A/game.sgf'}],
 '0:2':[{name:'draw',sgf:'draw.sgf',path:'draw.sgf'}]
}},'a',panel);
assert.deepEqual(nodes.filter(n=>n.tag==='th').map(n=>n.textContent),['Opponent','Win rate']);
assert.ok(nodes.some(n=>n.textContent==='75.0% (3 wins / 1 losses)'));
assert.ok(nodes.some(n=>n.tag==='td'&&n.style.background===championWinColor(0.75).background));
assert.ok(nodes.some(n=>n.textContent==='— (0 wins / 0 losses)'));
assert.equal(nodes.some(n=>n.tag==='button'),false);
const rate=nodes.find(n=>n.tag==='td'&&n.textContent.startsWith('75.0%'));
assert.equal(rate.tabIndex,0);
rate.onclick();
assert.equal(nodes.find(n=>n.tag==='a').href,'/?sgf=%2Fartifacts%2FA%2Fgame.sgf');
assert.ok(nodes.some(n=>n.textContent==='a vs b'));
let prevented=false;
rate.onkeydown({key:'Enter',preventDefault(){prevented=true;}});
assert.ok(prevented);
const before=nodes.length;
renderNetworkOpponentTable({size:15,names:['a','b'],wins:[['','1'],['0','']],
 games:{'0:1':[{name:'restored-game',sgf:'restored.sgf',path:'restored.sgf'}]}},
 'a',panel,{opponent:'b',board:'15'},true);
assert.ok(nodes.slice(before).some(n=>n.tag==='a'&&n.href==='/?sgf=%2Fartifacts%2Frestored.sgf'));
"""
        self.run_js(script)

    def test_policy_value_loads_only_the_selected_checkpoint(self):
        self.assertNotIn("<iframe", self.page)
        script = "import assert from 'node:assert/strict';\nconst policyValueRoute="
        script += self.page.split("const policyValueRoute=", 1)[1].split("function emptyBoardURL", 1)[0]
        script += """
function element(tag,text,parent){
 const node={tag,textContent:text,style:{},children:[],replaceChildren(...children){this.children=children;},
  decode(){return this.src.startsWith(models[2].id)?decodeThird:Promise.resolve();}};
 parent?.children.push(node);return node;
}
const nodes=new Map(), $=id=>{if(!nodes.has(id))nodes.set(id,element('div'));return nodes.get(id);};
const fmt=String;
const models=[{id:'cg1-r0005',sizes:[9],sha256:'A'}, {id:'cg1-r0010',sizes:[]},
 {id:'B/cg1-r0015',sizes:[13],sha256:'B'}];
const data={models,render_version:3,scales:{policy:'p-scale',value:'v-scale',score:'s-scale',policy_max:.15,score_max:20}};
const requested=[];let finishSlow, finishDecode, blockThirdResponse=true;
const decodeThird=new Promise(resolve=>{finishDecode=resolve;});
const panels=model=>({[model.sizes[0]]:{resolution:2,sha256:model.sha256,checkpoint:model.id,
 policy_image:model.id+'-p',value_image:model.id+'-v',score_image:model.id+'-s',policy_pass:.1,root_black_value:.2}});
async function readTraining(path,signal){
 const id=new URL(path,'http://localhost').searchParams.get('model');requested.push({id,signal});
 if(id===models[2].id&&blockThirdResponse)await new Promise(resolve=>{finishSlow=resolve;});
 return {panels:panels(models.find(model=>model.id===id))};
}
const images=node=>node.children.flatMap(n=>n.tag==='img'?[n.src]:images(n));
await renderPolicyValue(data);
assert.equal($('pv-network').children.length,3);
assert.equal($('pv-position').textContent,'1 of 3');
assert.deepEqual(requested.map(r=>r.id),['cg1-r0005']);
assert.deepEqual(images($('pv-boards')),['cg1-r0005-p','cg1-r0005-v','cg1-r0005-s']);
assert.equal($('pv-boards').children.length,6);
assert.deepEqual(images($('pv-legends')),['p-scale','v-scale','s-scale']);
await renderPolicyValue(data);
assert.equal(requested.length,1); // Refresh with no new boards leaves the maps in place.
await selectPolicyValue(models[1].id);
assert.equal($('pv-position').textContent,'2 of 3');
assert.equal(requested.length,1); // A pending checkpoint has no images to fetch.
assert.match($('pv-status').textContent,/0 of 6/);
const previousGrid=$('pv-boards').children;
const slow=selectPolicyValue(models[2].id);
assert.equal($('pv-boards').children,previousGrid); // Keep the laid-out grid while fetching.
assert.equal($('pv-position').textContent,'2 of 3');
await selectPolicyValue(models[0].id);finishSlow();await slow;
assert.deepEqual(requested.map(r=>r.id),['cg1-r0005','B/cg1-r0015','cg1-r0005']);
assert.ok(requested[1].signal.aborted);
assert.equal($('pv-network').value,models[0].id);
assert.deepEqual(images($('pv-boards')),['cg1-r0005-p','cg1-r0005-v','cg1-r0005-s']);
blockThirdResponse=false;
const currentGrid=$('pv-boards').children;
const decoding=selectPolicyValue(models[2].id);
await new Promise(resolve=>setImmediate(resolve));
assert.equal($('pv-boards').children,currentGrid); // Also keep it while images decode.
assert.equal($('pv-position').textContent,'1 of 3');
finishDecode();await decoding;
assert.equal($('pv-position').textContent,'3 of 3');
assert.deepEqual(images($('pv-boards')),['B/cg1-r0015-p','B/cg1-r0015-v','B/cg1-r0015-s']);
await renderPolicyValue({...data,models:models.slice(0,2)});
assert.equal($('pv-position').textContent,'1 of 2');
await renderPolicyValue({...data,models:[]});
assert.equal($('pv-network').disabled,true);
assert.equal($('pv-position').textContent,'');
assert.equal($('pv-boards').children.length,0);
"""
        self.run_js(script)

    def test_policy_legend_colors(self):
        script = "import assert from 'node:assert/strict';\n"
        script += self.functions("policyLegendColors")
        script += """
const colors=policyLegendColors(512);
assert.equal(colors.length,512);
assert.deepEqual(colors[0],[30,25,55,255]);
assert.deepEqual(colors[511],[250,205,95,255]);
const scaled=Math.log1p(256/511*1000)/Math.log(1001);
assert.deepEqual(colors[256],[Math.floor(30+220*scaled),Math.floor(25+180*scaled),Math.floor(55+40*scaled),255]);
"""
        self.run_js(script)

    def test_policy_filtering(self):
        script = "import assert from 'node:assert/strict';\n"
        script += r"const net = name => /^(.*)-r(\d+)$/.exec(name);" + "\n"
        script += self.functions("networkFilter", "emptyBoardURL", "policyRows")
        script += """
assert.equal(emptyBoardURL('','',false),'/api/empty-board');
assert.equal(emptyBoardURL('A','',false),'/api/empty-board?lineage=A');
assert.equal(emptyBoardURL('A','cg2',false),'/api/empty-board?lineage=A&family=cg2');
assert.equal(emptyBoardURL('A','',true),'/api/empty-board?lineage=A&scope=recent');
const data={lineages:{A:[{id:'cg1-r0001'},{id:'cg2-r0001'},{id:'cg2-r0005'},{id:'cg2-r0005'}],B:[{id:'cg2-r0005'}]}};
assert.equal(policyRows(data,'','').length,2);
assert.equal(policyRows(data,'A','cg2')[0][1].length,3);
assert.deepEqual(policyRows(data,'A','cg3'),[]);
assert.deepEqual(policyRows({},'',''),[]);
assert.deepEqual(policyRows(data,'A','',networkFilter(['cg2-r5'])),[['A',[{id:'cg2-r0005'},{id:'cg2-r0005'}]]]);
assert.deepEqual(policyRows(data,'A','',networkFilter([])),[]);
"""
        self.run_js(script)

    def test_global_champion_history_and_all_local_checkpoints(self):
        network_parser = self.page.split("const net = ", 1)[1].split(";\n", 1)[0]
        script = "import assert from 'node:assert/strict';\n"
        script += f"const net = {network_parser};\n" + self.functions("ratingRows")
        script += """
const catalog={lineages:[
  {id:'A',champion:'cg1-r0003',history:['random','cg1-r0001','cg1-r0003']},
  {id:'B',champion:'cg2-r0001',history:['random','cg2-r0001']}
]};
const rootRatings=[
  {lineage:'',network:'random'},
  {lineage:'A',network:'cg1-r0001'},
  {lineage:'A',network:'cg1-r0002'},
  {lineage:'A',network:'cg1-r0003'},
  {lineage:'A',network:'cg3-r0001'},
  {lineage:'B',network:'cg2-r0001'},
  {lineage:'B',network:'cg2-r0002'},
  {lineage:'B',network:'cg1-r0003'} // Not a champion of B despite the name.
];
const select=(selected,rows,family='')=>ratingRows(rows,catalog,selected,family).map(r=>r.network);
assert.deepEqual(select('',rootRatings),['cg1-r0001','cg1-r0003','cg2-r0001']);
const local=rootRatings.filter(r=>r.lineage==='A').map(({network})=>({network}));
assert.deepEqual(select('A',local),['cg1-r0001','cg1-r0002','cg1-r0003','cg3-r0001']);
assert.deepEqual(select('A',local,'cg1'),['cg1-r0001','cg1-r0002','cg1-r0003']);
assert.deepEqual(select('',[{lineage:'A',network:'random'}]),[]);
"""
        self.run_js(script)

    def test_board_discovery_and_charts_have_no_zoom_controls(self):
        script = "import assert from 'node:assert/strict';\n"
        script += self.functions("ratingBoards", "chart", "renderLegend", "element")
        script += """
assert.deepEqual(ratingBoards(['metrics.csv','networks19.csv','networks.csv',
  'networks09.csv','networks13.csv','networks11.csv','networks25.csv']),['09','11','13','19','25']);
assert.deepEqual(ratingBoards([]),[]);
function node(tag){return {tag,children:[],style:{},dataset:{},attributes:{},classList:{remove(){},add(){}},append(child){this.children.push(child);},replaceChildren(){this.children=[];},setAttribute(k,v){this.attributes[k]=v;}};}
const nodes=new Map(),captions=[],$=id=>{if(!nodes.has(id)){const dom=node('div'),caption=node('span');caption.textContent=id;dom.parentElement={querySelector:()=>caption,classList:{toggle(){}}};nodes.set(id,dom);captions.push(caption);}return nodes.get(id);};
const document={createElement:node,querySelectorAll:()=>captions};
const charts=[],seriesColors=new Map(),palette=['red'],star='star';let options;
const echarts={init(dom){return {getDom:()=>dom,setOption(value){options=value;}};}};
chart('test',[{name:'curve',type:'line',data:[[1,2]]},{name:'curve',type:'line',data:[[2,3]]}]);
chart('another',[{name:'other',type:'line',data:[[2,3]]}]);
assert.equal(options.dataZoom,undefined);
assert.equal(options.grid.bottom,52);
assert.equal(options.grid.top,20);
assert.deepEqual(options.legend,{show:false,selectedMode:false});
assert.deepEqual(options.tooltip,{show:false});
assert.deepEqual(options.xAxis.axisPointer,{show:false});
assert.deepEqual(options.xAxis.splitLine,{show:true,lineStyle:{color:'#a2b1c6',opacity:0.12,width:1}});
chart('category',[{name:'curve',type:'line',data:[[1,2]]}],{xAxis:{type:'category',splitLine:{show:false}}});
assert.equal(options.xAxis.type,'category');
assert.equal(options.xAxis.splitLine.show,false);
assert.deepEqual(charts.map(c=>[...c.trainingLegend.keys()]),[['curve'],['other'],['curve']]);
for(let repeat=0;repeat<2;repeat++){
 renderLegend();
 assert.ok(captions.every(c=>c.children.length===2)); // Title, then this chart's deduplicated legend.
 assert.deepEqual(captions.map(c=>c.children[0].textContent),['test','another','category']);
 assert.deepEqual(captions.map(c=>c.children[1].children[1].textContent),['curve','other','curve']);
 assert.equal(captions[2].children[1].children[0].style.color,options.series[0].itemStyle.color);
 assert.ok(captions.every(c=>c.children[1].tag==='span'&&c.children[1].children.every(child=>child.tag==='span')));
 assert.ok(captions.every(c=>!c.children[1].onclick&&!c.children[1].attributes.tabindex));
}
charts.length=0;renderLegend();
assert.ok(captions.every(c=>c.children.length===1)); // Empty selections cannot retain an old legend.
"""
        self.run_js(script)
        self.assertNotIn("dataZoom", self.page)
        self.run_js(
            self.page.split("<script>", 1)[1]
            .split("</script>", 1)[0]
            .replace("'use strict';", "if(false){", 1)
            + "\n}"
        )  # Syntax-check the complete page script.

    def test_ratings_share_one_axis_label_and_compact_board_labels(self):
        script = "import assert from 'node:assert/strict';\n"
        script += self.functions(
            "ratingRows", "ratingMaximum", "fittedRange", "ratingRange", "renderRatings", "renderRatingGames"
        )
        script += """
const net=name=>/^(.*)-r(\\d+)$/.exec(name),natural=(a,b)=>a.localeCompare(b),fmt=v=>String(v);
const palette=['red','blue'],star='star';
let selected='A',family='';
const progress={
 'cg1-r0001':{family:'cg1',data_positions:1200000,generated_games:1000,training_window_games:800},
 'cg1-r0002':{family:'cg1',data_positions:2600000,generated_games:2300,training_window_games:700},
 'cg2-r0001':{family:'cg2',data_positions:4100000,generated_games:3600}
};
const current={id:'A',history:['cg1-r0001'],progress},catalog={lineages:[current]};
const rows=Object.keys(progress).map(network=>({lineage:'A',network,rating:500,deviation:20,games:10}));
const random={lineage:'',network:'random',rating:100,deviation:0,games:10};
const tables=[['09',[random,...rows]],['13',[random,...rows]],['19',[random,...rows]]];
assert.equal(ratingMaximum(tables,catalog,'',''),1500000); // Champions only globally.
assert.equal(ratingMaximum(tables,catalog,'A',''),4500000);
assert.equal(ratingMaximum(tables,catalog,'A','cg1'),3000000);
const parent={children:[]},$=()=>parent;
function element(tag,text,parent){const n={tag,textContent:text,children:[]};parent.children.push(n);return n;}
const line=(name,data,extra={})=>({name,data,type:'line',...extra});
const captures=[];
function chart(id,series,options){captures.push({id,series,options});}
for(const [i,[size,rows]] of tables.entries())renderRatings(size,rows,catalog,current,['cg1','cg2'],4500000,i===2);
assert.deepEqual(parent.children.map(card=>card.children.find(c=>c.className==='rating-board').textContent),['9×9','13×13','19×19']);
assert.ok(parent.children.every(card=>card.children.every(c=>c.tag!=='h2')));
assert.deepEqual(captures.map(c=>c.options.xAxis.name),['','','d · Cumulative generated positions']);
assert.deepEqual(captures.map(c=>c.options.xAxis.axisLabel.show),[false,false,true]);
assert.ok(captures.every(c=>c.options.xAxis.max===4500000));
assert.deepEqual(captures.map(c=>c.options.grid.bottom),[8,8,46]);
assert.ok(captures[0].options.yAxis.min<100);
assert.ok(captures.slice(1).every(c=>c.options.yAxis.min<460));
assert.ok(captures.every(c=>c.series.every(s=>!s.markLine)));
const randomChampion=captures[0].series.find(s=>s.name==='Random');
assert.deepEqual(randomChampion.data[0].slice(0,2),[0,100]);
assert.ok(randomChampion.data[0][2].includes('Random'));
assert.ok(randomChampion.data[0][2].includes('0 training games'));
assert.equal(randomChampion.clip,false);
assert.ok(captures.slice(1).every(c=>!c.series.some(s=>s.name==='Random')));
assert.ok(parent.children[0].className.includes('rating-size-9'));
assert.ok(!parent.children[0].className.includes('rating-last'));
assert.ok(parent.children[2].className.includes('rating-last'));
assert.ok(captures.every(c=>c.series.some(s=>s.legendName==='Champion'&&s.type==='scatter')));
assert.ok(captures.every(c=>c.series.some(s=>s.legendName==='Rating ±2σ'&&s.type==='custom')));
const interval=captures[0].series.find(s=>s.type==='custom');
const bar=interval.renderItem({dataIndex:0},{coord:p=>p});
assert.equal(bar.shape.y1,460);
assert.equal(bar.shape.y2,540);
assert.ok(captures[0].series[0].data[0][2].includes('500 ± 40 (2σ)'));
assert.equal(rows[0].deviation,20);
renderRatingGames(tables,catalog,current,['cg1','cg2'],{min:0,max:4500000});
const games=captures.pop();
assert.equal(games.id,'rating-games');
assert.equal(games.options.xAxis.max,4500000);
assert.equal(games.options.xAxis.min,0);
assert.equal(games.series.length,3);
assert.deepEqual(games.series[0].data.map(p=>p.slice(0,2)),[[1200000,1000],[2600000,2300]]);
assert.deepEqual(games.series.map(s=>s.name),['cg1','cg2','Training window']);
assert.deepEqual(games.series[2].data.map(p=>p.slice(0,2)),[[1200000,800],[2600000,700],[4100000,null]]);
assert.equal(games.series[2].showSymbol,true);
assert.equal(games.series[2].lineStyle.type,'solid');
assert.equal(games.series[2].lineStyle.color,'#a2b1c6');
assert.equal(games.options.grid.top,6);
assert.ok(parent.children.at(-1).className.includes('training-games-card'));
family='cg1';
const range=ratingRange(tables,catalog,'A',family);
assert.ok(range.min>0 && range.min<1200000);
assert.ok(range.max>2600000 && range.max<3000000);
renderRatings('09',tables[0][1],catalog,current,['cg1','cg2'],range.max,true,range.min);
const focused=captures.at(-1);
assert.equal(focused.options.xAxis.min,range.min);
assert.equal(focused.options.xAxis.max,range.max);
assert.ok(focused.options.yAxis.min>0 && focused.options.yAxis.min<=480);
assert.ok(focused.options.yAxis.max>=520 && focused.options.yAxis.max<600);
assert.ok(!focused.series.some(s=>s.name==='Random'));
assert.ok(focused.series.every(s=>s.name==='cg1'));
assert.ok(fittedRange([1200000],true).min<1200000);
assert.ok(fittedRange([1200000],true).max>1200000);
"""
        self.run_js(script)

    def test_family_boundaries_replace_grid_only_for_multi_family_views(self):
        script = "import assert from 'node:assert/strict';\n"
        script += self.functions("boundary", "familyBoundaryGrid")
        script += """
const rows=[{family:'cg11',iteration:'0',global_iteration:'0'},{family:'cg11',iteration:'60',global_iteration:'60'},
 {family:'cg12',iteration:'1',global_iteration:'61'},{family:'cg12',iteration:'60',global_iteration:'120'}];
for(const last of [false,true]){
 const options={xAxis:{axisLabel:{show:last},axisTick:{show:last}}},series=[{data:[]},{data:[]}];
 familyBoundaryGrid(options,series,rows,last,true);
 assert.equal(options.xAxis.splitLine.show,false);
 assert.equal(options.xAxis.axisLabel.show,false);
 const bottom=series[0].markLine.data.filter(d=>d.label.position==='start');
 const top=series[0].markLine.data.filter(d=>d.label.position==='end');
 assert.deepEqual(bottom.map(d=>d.xAxis),[0,60]);
 assert.deepEqual(bottom.map(d=>d.label.formatter),['0','60']);
 assert.ok(bottom.every(d=>d.label.show===last));
 assert.deepEqual(top.map(d=>d.label.formatter),['cg11 0','cg11 60']);
 assert.ok(top.every(d=>d.label.show));
 assert.ok([...top,...bottom].every(d=>d.label.rotate===0 && d.label.opacity===1));
}
const options={xAxis:{axisLabel:{show:true}}},series=[{data:[]}];
familyBoundaryGrid(options,series,rows.slice(0,2),true);
assert.equal(options.xAxis.axisLabel.show,true);
assert.equal(options.xAxis.splitLine,undefined);
assert.equal(series[0].markLine,undefined);
const clipped={xAxis:{min:20,axisLabel:{show:true}}};
familyBoundaryGrid(clipped,series,rows.slice(1),true,true);
assert.equal(clipped.xAxis.axisLabel.show,true);
assert.equal(series[0].markLine.data.find(d=>d.xAxis===60&&d.label.position==='end').label.formatter,'cg11 60');
"""
        self.run_js(script)

    def test_metrics_use_iterations_and_final_epochs_with_family_axis(self):
        script = "import assert from 'node:assert/strict';\n"
        script += self.functions(
            "iterationRange", "iterationOptions", "familyIterationAxis", "familyBoundaryGrid", "fittedRange", "boundary", "renderMetrics"
        )
        script += """
const fmt=v=>String(v),tooltip=()=>'',number=v=>v==null||v===''?null:Number(v);
const parent={children:[]},$=()=>parent;
function element(tag,text,parent){const n={tag,textContent:text,children:[]};parent.children.push(n);return n;}
const line=(name,data,extra={})=>({name,data,type:'line',...extra}),captures=[];
function chart(id,series,options){captures.push({id,series,options});}
const row={family:'cg1',iteration:'0',global_iteration:'0',epoch:'1',global_epoch:'10',loss:3,policy_ce:2,value_mse:0.01,score_mse:0.001,ownership_mse:0.000001};
renderMetrics([{...row,phase:'train'},{...row,phase:'validation',loss:4},
 {...row,global_epoch:'12',epoch:'3',phase:'train',loss:2},
 {...row,global_epoch:'12',epoch:'3',phase:'validation',loss:3},
 {...row,iteration:'2',global_iteration:'2',global_epoch:'14',phase:'train',loss:4}]);
assert.equal(captures.length,5);
assert.ok(parent.children.every(c=>c.className.includes('wide') && c.className.includes('metric-card')));
assert.ok(parent.children[0].className.includes('metric-total'));
assert.ok(parent.children[4].className.includes('metric-last'));
assert.deepEqual(parent.children.map(c=>c.children.find(n=>n.className==='metric-label').textContent),['Total loss','Policy CE','Value MSE','Score MSE','Ownership MSE']);
assert.ok(parent.children.every(c=>c.children.every(n=>n.tag!=='h2')));
assert.deepEqual(captures.map(c=>(Array.isArray(c.options.xAxis)?c.options.xAxis[0]:c.options.xAxis).name),['','','','','Lineage iteration']);
assert.equal(captures[0].options.xAxis[1].axisLabel.formatter(0),'0');
assert.equal(captures[0].options.xAxis[1].axisLabel.formatter(2),'2');
assert.equal(captures[0].series[0].data[0][1],2); // Final bootstrap epoch.
assert.equal(captures[0].series[0].data[1][1],null); // Missing iteration gap.
assert.ok(captures[0].options.yAxis.min<=2 && captures[0].options.yAxis.max>=4);
assert.notEqual(captures[4].options.yAxis.axisLabel.formatter(0.000001),'0');
renderMetrics([]);
assert.equal(captures.length,5);
assert.ok(parent.children.at(-1).textContent.includes('No saved training metrics'));
captures.length=0;
renderMetrics([
 {...row,phase:'train',score_nll:'-1.6',score_one_sigma_coverage:'0.75'},
 {...row,phase:'validation',score_nll:'-1.5',score_one_sigma_coverage:''},
 {...row,family:'cg2',global_iteration:'2',phase:'train',score_nll:'',score_one_sigma_coverage:'0'},
]);
assert.equal(captures.length,7);
const nll=captures.find(c=>c.id==='loss-score_nll');
assert.ok(nll.options.yAxis.min<=-1.6 && nll.options.yAxis.max>=-1.5);
assert.deepEqual(nll.series[0].data.map(d=>d[1]),[-1.6,null,null]);
const coverage=captures.find(c=>c.id==='loss-score_one_sigma_coverage');
assert.deepEqual(coverage.series[0].data.map(d=>d[1]),[75,null,0]);
assert.equal(coverage.series[1].data[0][1],null);
assert.equal(coverage.options.yAxis.min,0);
assert.equal(coverage.options.yAxis.max,100);
assert.equal(coverage.series[0].markLine.data.at(-1).yAxis,68);
assert.ok(coverage.series[0].markLine.data.some(point=>point.xAxis===2));
"""
        self.run_js(script)

    def test_label_coverage_uses_geometry_and_preserves_missing_data_gaps(self):
        script = "import assert from 'node:assert/strict';\n"
        script += self.functions("segmentLabelOverlap", "chartLabelCoverage")
        script += """
const rect={x:10,y:10,width:20,height:20};
assert.equal(segmentLabelOverlap([0,20],[100,20],rect),20);
assert.equal(segmentLabelOverlap([20,0],[20,100],rect),20);
assert.equal(segmentLabelOverlap([0,0],[100,0],rect),0);
assert.equal(segmentLabelOverlap([0,0],[0,0],rect),0);
const series=(values,type='line',settings={},graphics=[])=>({subType:type,seriesIndex:0,get:key=>settings[key],getData:()=>({count:()=>Math.max(values.length,graphics.length),mapDimension:key=>key==='x'?0:1,get:(dim,i)=>values[i][dim],getItemGraphicEl:i=>graphics[i]})});
const instance=series=>({getModel:()=>({getComponent:()=>({coordinateSystem:{getRect:()=>({x:0,y:0,width:200,height:200})}}),eachSeries:fn=>series.forEach(fn)}),convertToPixel:(_,point)=>point});
const sparse=chartLabelCoverage(instance([series([[0,20],[100,20]])]),rect);
const dense=chartLabelCoverage(instance([series(Array.from({length:101},(_,x)=>[x,20]))]),rect);
assert.ok(Math.abs(sparse-40)<1e-9);
assert.ok(Math.abs(dense-sparse)<1e-9); // Point density must not bias the choice.
assert.equal(chartLabelCoverage(instance([series([[0,20],[NaN,NaN],[100,20]])]),rect),0);
assert.equal(chartLabelCoverage(instance([series([[0,20],[NaN,NaN],[100,20]],'line',{'connectNulls':true})]),rect),sparse);
const graphic={getBoundingRect:()=>({clone:()=>({x:12,y:12,width:4,height:4})}),getComputedTransform:()=>null,style:{opacity:0.5}};
for(const type of ['bar','scatter','custom'])assert.equal(chartLabelCoverage(instance([series([],type,{},[graphic])]),rect),8);
assert.equal(chartLabelCoverage(instance([series([],'bar',{},[{...graphic,ignore:true}])]),rect),0);
"""
        self.run_js(script)

    def test_labels_only_move_when_the_upper_corner_is_less_covered(self):
        script = "import assert from 'node:assert/strict';\n"
        script += self.functions("placeChartLabel")
        script += """
let top=false,lower=0,upper=0;
const label={classList:{remove:()=>{top=false;},add:()=>{top=true;},toggle:(_,value)=>{top=value;}},getBoundingClientRect:()=>({left:10,top:top?16:80,width:40,height:20})};
const instance={getDom:()=>({parentElement:{querySelector:()=>label},getBoundingClientRect:()=>({left:0,top:0})})};
function chartLabelCoverage(_,rect){return rect.y===16?upper:lower;}
for(const [bottomScore,topScore,expected] of [[0,0,false],[100,0,true],[100,50,true],[100,100,false],[100,150,false],[0,100,false]]){
 lower=bottomScore;upper=topScore;placeChartLabel(instance);assert.equal(top,expected);
}
label.children=[10,60].map(left=>({getBoundingClientRect:()=>({left,top:top?16:80,width:40,height:20})}));
let legendUpper=200;
chartLabelCoverage=(_,rect)=>rect.x===10?(rect.y===16?0:100):(rect.y===16?legendUpper:0);
placeChartLabel(instance);assert.equal(top,false); // Clearer title alone is insufficient if the legend is worse.
legendUpper=20;placeChartLabel(instance);assert.equal(top,true);
"""
        self.run_js(script)

    def test_behavior_panels_keep_partial_and_unknown_rates_as_gaps(self):
        script = "import assert from 'node:assert/strict';\n"
        script += self.functions(
            "boundary",
            "groupLines",
            "iterationRange",
            "iterationOptions",
            "familyIterationAxis",
            "familyBoundaryGrid",
            "frontierPoints",
            "timingPhases",
            "timingSeries",
            "renderIterations",
        )
        script += """
const fmt=v=>String(v),tooltip=()=>'',natural=(a,b)=>a.localeCompare(b),number=v=>v==null||v===''?null:Number(v);
const palette=['red','blue'],star='star',nodes=new Map();
const $=id=>{if(!nodes.has(id))nodes.set(id,{parentElement:{hidden:false,classList:{toggle(){}}}});return nodes.get(id);};
const line=(name,data,extra={})=>({name,data,type:'line',...extra}),captures=[];
function chart(id,series,options){captures.push({id,series,options});}
const row={family:'cg13',iteration:'1',global_iteration:'1',coverage_complete:'1',losing_eye_rate:'0.1',winning_eye_rate:'0.02',mean_moves:'60',median_moves:'55'};
renderIterations([],[],[],[],['cg13'],[row,
 {...row,global_iteration:'2',iteration:'2',coverage_complete:'0',losing_eye_rate:'0.5'},
 {...row,global_iteration:'3',iteration:'3',losing_eye_rate:'',winning_eye_rate:'',mean_moves:'80'}]);
assert.deepEqual(captures.map(c=>c.id),['lengths','eyes']);
assert.deepEqual(captures[1].series[0].data.map(d=>d[1]),[10,null,null]);
assert.deepEqual(captures[1].series[1].data.map(d=>d[1]),[2,null,null]);
assert.deepEqual(captures[0].series[0].data.map(d=>d[1]),[60,null,80]);
assert.equal(captures[0].options.xAxis[0].name,'');
assert.equal(captures[1].options.xAxis.name,'Lineage iteration');
assert.equal(captures[0].options.xAxis[0].max,captures[1].options.xAxis.max);
"""
        self.run_js(script)

    def test_iteration_axes_frontiers_and_real_timing_stacks(self):
        script = "import assert from 'node:assert/strict';\n"
        script += self.functions(
            "iterationRange", "iterationOptions", "frontierPoints", "timingPhases", "timingSeries",
        )
        script += """
const fmt=v=>String(v),tooltip=()=>'';
const range=iterationRange([[{global_iteration:'1'},{global_iteration:'240'}],[{global_iteration:'241'}],[]]);
assert.deepEqual(range,{min:0,max:250,interval:50});
assert.deepEqual(iterationRange([]),{min:0,max:1,interval:1});
const options=Array.from({length:5},(_,i)=>iterationOptions(range,i===4));
assert.ok(options.every(o=>o.xAxis.min===0 && o.xAxis.max===250 && o.xAxis.interval===50));
assert.deepEqual(options.map(o=>o.xAxis.name),['','','','','Lineage iteration']);
assert.deepEqual(options.map(o=>o.xAxis.axisLabel.show),[false,false,false,false,true]);
const volume=[{global_iteration:'2',iteration:'2',family:'cg1',games:'20'}];
const frontier={global_iteration:'2',target_family:'cg2',target_iteration:'5'};
const points=frontierPoints(volume,[{...frontier,board_size:'13'},{...frontier,board_size:'9'},{...frontier,global_iteration:'99',board_size:'19'}],'games');
assert.equal(points.length,1);
assert.deepEqual(points[0].slice(0,2),[2,20]);
assert.ok(points[0][2].includes('SZ 9, 13'));
const empty=Object.fromEntries(['selfplay','window','training','arena','reporting','export','saving','other'].map(p=>[p,0]));
const rows=[
 {...empty,global_iteration:'181',selfplay:600,window:60,training:120,complete:'1',estimated:'0'},
 {...empty,global_iteration:'183',selfplay:300,window:60,training:180,complete:'0',estimated:'1'}
];
const series=timingSeries(rows);
assert.equal(series.length,8);
assert.deepEqual(series[0].data[0].value,[10,181]);
assert.equal(series[0].data[1].itemStyle.opacity,0.4);
assert.ok(series[0].data[1].itemStyle.decal);
"""
        vendor = (
            Path(__file__).resolve().parents[1]
            / "python/continugo_train/vendor/echarts-5.6.0.min.js"
        )
        script += "import {createRequire} from 'node:module';\n"
        script += f"const echarts=createRequire(import.meta.url)({json.dumps(str(vendor))});\n"
        script += """
const chart=echarts.init(null,null,{renderer:'svg',ssr:true,width:1000,height:500});
chart.setOption({xAxis:{type:'value',min:180,max:184},yAxis:{type:'value'},series});
const total=chart.getModel().getSeriesByIndex(7).getData(),dimension=total.getCalculationInfo('stackResultDimension');
assert.equal(total.get(dimension,0),13);
assert.equal(total.get(dimension,1),9);
const first=chart.getModel().getSeriesByIndex(0).getData();
const bar=first.getItemLayout(0),x=chart.convertToPixel({xAxisIndex:0},181);
assert.ok(Math.abs(bar.x+bar.width/2-x)<0.001);
assert.ok(bar.width<=16);
chart.dispose();
"""
        self.run_js(script)


if __name__ == "__main__":
    unittest.main()
