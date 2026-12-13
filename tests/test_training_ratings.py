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

    def test_breadcrumbs_and_direct_tab_links(self):
        self.assertNotIn("<select", self.page)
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
        script = "import assert from 'node:assert/strict';\n"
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
assert.deepEqual(choices.families.items.map(c=>c.href),[
  '/training?lineage=20261122&tab=metrics',
  '/training?lineage=20261122&family=cg11&tab=metrics',
  '/training?lineage=20261122&family=cg14&tab=metrics'
]);
assert.equal(choices.tabs.current,'metrics');
assert.deepEqual(choices.tabs.items.map(c=>c.label),['Ratings','Iterations','Metrics']);
assert.deepEqual(choices.tabs.items.map(c=>c.href),[
  '/training?lineage=20261122&family=cg14',
  '/training?lineage=20261122&family=cg14&tab=iterations',
  '/training?lineage=20261122&family=cg14&tab=metrics'
]);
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
function node(tag){return {tag,children:[],style:{},attributes:{},classList:{remove(){}},append(child){this.children.push(child);},replaceChildren(){this.children=[];},setAttribute(k,v){this.attributes[k]=v;}};}
const dom=node('div'),legend=node('div'),$=id=>id==='legend'?legend:dom;
const document={createElement:node};
const charts=[],legendItems=new Map(),seriesColors=new Map(),palette=['red'],star='star';let options;
const echarts={init(){return {setOption(value){options=value;}};}};
chart('test',[{name:'curve',type:'line',data:[[1,2]]}]);
chart('another',[{name:'curve',type:'line',data:[[2,3]]}]);
assert.equal(options.dataZoom,undefined);
assert.equal(options.grid.bottom,52);
assert.equal(options.grid.top,20);
assert.deepEqual(options.legend,{show:false,selectedMode:false});
assert.deepEqual(options.tooltip,{show:false});
assert.deepEqual(options.xAxis.axisPointer,{show:false});
assert.deepEqual(options.xAxis.splitLine,{show:true,lineStyle:{color:'#a2b1c6',opacity:0.12,width:1}});
chart('category',[{name:'curve',type:'line',data:[[1,2]]}],{xAxis:{type:'category',splitLine:{show:false}}});
assert.equal(options.xAxis.type,'category');
assert.equal(options.xAxis.splitLine.show,true);
assert.equal(legendItems.size,1);
renderLegend();
assert.equal(legend.children.length,1);
assert.equal(legend.children[0].children[1].textContent,'curve');
assert.equal(legend.children[0].children[0].style.color,options.series[0].itemStyle.color);
assert.ok(legend.children.every(entry=>entry.tag==='span'&&entry.children.every(child=>child.tag==='span')));
assert.ok(legend.children.every(entry=>!entry.onclick&&!entry.attributes.tabindex));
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
            "ratingRows", "ratingMaximum", "fittedRange", "ratingRange", "renderRatings"
        )
        script += """
const net=name=>/^(.*)-r(\\d+)$/.exec(name),natural=(a,b)=>a.localeCompare(b),fmt=v=>String(v);
const palette=['red','blue'],star='star',legendItems=new Map();
let selected='A',family='';
const progress={
 'cg1-r0001':{family:'cg1',data_positions:1200000},
 'cg1-r0002':{family:'cg1',data_positions:2600000},
 'cg2-r0001':{family:'cg2',data_positions:4100000}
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
assert.deepEqual(captures.map(c=>c.options.yAxis.min),[0,1600,1600]);
assert.ok(captures.every(c=>c.series.every(s=>!s.markLine)));
const randomChampion=captures[0].series.find(s=>s.name==='Champion');
assert.deepEqual(randomChampion.data[0].slice(0,2),[0,100]);
assert.ok(randomChampion.data[0][2].includes('Random'));
assert.ok(randomChampion.data[0][2].includes('0 training games'));
assert.equal(randomChampion.clip,false);
assert.ok(captures.slice(1).every(c=>!c.series.some(s=>s.name==='Champion')));
assert.ok(parent.children[0].className.includes('rating-size-9'));
assert.ok(!parent.children[0].className.includes('rating-last'));
assert.ok(parent.children[2].className.includes('rating-last'));
assert.deepEqual([...legendItems.keys()],['Champion','Rating deviation']);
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
assert.ok(!focused.series.some(s=>s.name==='Champion'));
assert.ok(focused.series.every(s=>s.name==='cg1'));
assert.ok(fittedRange([1200000],true).min<1200000);
assert.ok(fittedRange([1200000],true).max>1200000);
"""
        self.run_js(script)

    def test_metrics_use_wide_compact_panels_and_a_single_epoch_axis(self):
        script = "import assert from 'node:assert/strict';\n"
        script += self.functions(
            "iterationRange", "iterationOptions", "fittedRange", "boundary", "renderMetrics"
        )
        script += """
const fmt=v=>String(v),tooltip=()=>'';
const parent={children:[]},$=()=>parent;
function element(tag,text,parent){const n={tag,textContent:text,children:[]};parent.children.push(n);return n;}
const line=(name,data,extra={})=>({name,data,type:'line',...extra}),captures=[];
function chart(id,series,options){captures.push({id,series,options});}
const row={family:'cg1',iteration:'1',epoch:'1',global_epoch:'10',loss:3,policy_ce:2,value_mse:0.01,score_mse:0.001,ownership_mse:0.000001};
renderMetrics([{...row,phase:'train'},{...row,phase:'validation',loss:4},
 {...row,global_epoch:'12',epoch:'3',phase:'train',loss:2},
 {...row,global_epoch:'12',epoch:'3',phase:'validation',loss:3}]);
assert.equal(captures.length,5);
assert.ok(parent.children.every(c=>c.className.includes('wide') && c.className.includes('metric-card')));
assert.ok(parent.children[0].className.includes('metric-total'));
assert.ok(parent.children[4].className.includes('metric-last'));
assert.deepEqual(parent.children.map(c=>c.children.find(n=>n.className==='metric-label').textContent),['Total loss','Policy CE','Value MSE','Score MSE','Ownership MSE']);
assert.ok(parent.children.every(c=>c.children.every(n=>n.tag!=='h2')));
assert.deepEqual(captures.map(c=>c.options.xAxis.name),['','','','','Lineage training epoch']);
assert.ok(captures.every(c=>c.options.xAxis.min===9 && c.options.xAxis.max===13));
assert.ok(captures.every(c=>c.series.every(s=>s.data[1][1]===null))); // Keep missing-epoch gaps.
assert.ok(captures[0].options.yAxis.min<=2 && captures[0].options.yAxis.max>=4);
assert.notEqual(captures[4].options.yAxis.axisLabel.formatter(0.000001),'0');
renderMetrics([]);
assert.equal(captures.length,5);
assert.ok(parent.children.at(-1).textContent.includes('No saved training metrics'));
"""
        self.run_js(script)

    def test_iteration_axes_frontiers_and_real_timing_stacks(self):
        script = "import assert from 'node:assert/strict';\n"
        script += self.functions(
            "iterationRange", "iterationOptions", "frontierPoints", "timingSeries"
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
