"""Shared hover columns use exact checkpoint/iteration/epoch identities."""

import shutil
import subprocess
import unittest
from pathlib import Path


@unittest.skipUnless(shutil.which("node"), "Node.js is needed for the page tests")
class TrainingHoverTests(unittest.TestCase):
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

    def test_ratings_combine_exact_positions_across_boards_without_interpolation(self):
        script = "import assert from 'node:assert/strict';\n"
        script += self.functions("hoverNumber", "ratingRows", "ratingColumns")
        script += r"""
const net=name=>/^(.*)-r(\d+)$/.exec(name);
const catalog={lineages:[
 {id:'A',history:['random','cg1-r0001','cg1-r0099'],progress:{'cg1-r0001':{data_positions:100},'cg1-r0002':{data_positions:200}}},
 {id:'B',history:['random','cg2-r0001'],progress:{'cg2-r0001':{data_positions:150}}}
]};
const row=(network,rating,lineage='A')=>({network,lineage,rating,deviation:30,games:10,wins:6,losses:3,draws:1,truncated:0});
const random=row('random',100,''),a=row('cg1-r0001',1000),b=row('cg1-r0002',1100);
const local=[['09',[random,a,b,row('cg1-r0099',1200)]],['13',[random,row('cg1-r0001',1600)]],['19',[random,row('cg1-r0001',1700)]]];
let columns=ratingColumns(local,catalog,'A','');
assert.deepEqual(columns.map(c=>c.x),[0,100,200]);
assert.equal(columns[0].sections.length,1);
assert.ok(columns[0].sections[0].title.startsWith('9×9'));
assert.ok(columns[0].title.includes('0 training games'));
assert.deepEqual(columns[1].sections.map(s=>s.title.split(' · ')[0]),['9×9','13×13','19×19']);
assert.equal(columns[2].sections.length,1); // No fabricated 13/19 rating at d=200.
assert.equal(columns[1].sections[0].rows[0][1],`${hoverNumber(1000)} ± ${hoverNumber(30)}`);
assert.deepEqual(columns[1].sections[0].rows.map(r=>r[0]),['Rating ± deviation','Rated games','Wins / losses / draws','Truncated']);
assert.deepEqual(ratingColumns(local,catalog,'A','cg1').map(c=>c.x),[100,200]);
const global=local.map(([size,rows])=>[size,[...rows,row('cg2-r0001',2000,'B')]]);
columns=ratingColumns(global,catalog,'','');
assert.deepEqual(columns.map(c=>c.x),[0,100,150]); // Champion history only globally.
assert.ok(columns.find(c=>c.x===100).sections.every(s=>s.title.endsWith(' · A')));
assert.ok(columns.find(c=>c.x===150).sections.every(s=>s.title.endsWith(' · B')));
assert.equal(hoverNumber(''),'—');
assert.notEqual(hoverNumber(0.000000001),'0');
"""
        self.run_js(script)

    def test_iteration_tooltip_covers_volume_timing_outcomes_and_partial_evidence(self):
        script = "import assert from 'node:assert/strict';\n"
        script += self.functions("hoverNumber", "iterationColumns")
        script += """
const identity={family:'cg1',run:'run-cg1',iteration:'1',global_iteration:'1'};
const empty=Object.fromEntries(['selfplay','window','training','arena','reporting','export','saving','other'].map(p=>[p,0]));
const volume=[{...identity,games:10,eligible_games:8,positions:100,eligible_positions:80}];
const timing=[{...identity,...empty,selfplay:30,training:20,moves:100,games:10,moves_per_second:100/30,estimated:'0',complete:'1'},
 {...identity,...empty,iteration:'2',global_iteration:'2',selfplay:5,moves:'',games:'',moves_per_second:'',estimated:'0',complete:'0'}];
const draws=[{...identity,games:10,draws:1,truncated:2}];
const frontiers=[{global_iteration:'1',board_size:'9',target_family:'cg2',target_iteration:'5'}];
const columns=iterationColumns(volume,timing,draws,frontiers);
assert.deepEqual(columns.map(c=>c.x),[1,2]);
assert.equal(columns[0].title,'cg1 r1');
assert.ok(columns[0].subtitle.includes('run-cg1'));
assert.deepEqual(columns[0].sections.map(s=>s.title),['Self-play volume','Timing · measured','Outcomes','Oldest retained training source']);
assert.ok(columns[0].sections[0].rows[0][1].includes('eligible'));
assert.equal(columns[0].sections[1].rows.find(r=>r[0]==='Total recorded')[1],`${hoverNumber(50/60)} min`);
assert.equal(columns[0].sections[2].rows.find(r=>r[0]==='Decisive games')[1],`${hoverNumber(7)} / ${hoverNumber(10)} (${hoverNumber(70)}%)`);
assert.equal(columns[0].sections[3].rows[0][1],'window cg2 r5');
assert.equal(columns[1].sections.length,1);
assert.ok(columns[1].sections[0].title.includes('partial'));
assert.equal(columns[1].sections[0].rows.find(r=>r[0]==='Moves / second')[1],'—');
"""
        self.run_js(script)

    def test_eye_audit_tooltip_exposes_sizes_coverage_and_real_denominators(self):
        script = "import assert from 'node:assert/strict';\n"
        script += self.functions("hoverNumber", "iterationColumns")
        script += """
const row={family:'cg13',run:'run-cg13',iteration:'1',global_iteration:'121',board_sizes:'9,13',expected_games:'10',recorded_games:'10',available_games:'10',audited_games:'10',coverage_complete:'1',annotated_moves:'90',all_moves:'100',all_eye_fills:'10',all_passes:'20',losing_moves:'30',losing_eye_fills:'3',winning_moves:'0',winning_eye_fills:'0',mean_moves:'10',median_moves:'9'};
const columns=iterationColumns([],[],[],[],[row,{...row,global_iteration:'122',coverage_complete:'0',audited_games:'2'}]);
assert.deepEqual(columns.map(c=>c.x),[121,122]);
assert.equal(columns[0].title,'cg13 r1');
const section=columns[0].sections[0];
assert.ok(section.title.includes('geometric proxy'));
assert.equal(section.rows.find(r=>r[0]==='Board sizes')[1],'9×9, 13×13');
assert.ok(section.rows.find(r=>r[0]==='Audit coverage')[1].includes('10 / 10 games'));
assert.ok(section.rows.find(r=>r[0]==='≤5% recorded estimate')[1].includes('3 / 30 (10%)'));
assert.ok(section.rows.find(r=>r[0]==='≥95% recorded estimate')[1].startsWith('—'));
assert.equal(section.rows.find(r=>r[0]==='Mean / median moves')[1],'10 / 9');
assert.ok(columns[1].sections[0].title.includes('partial audit'));
"""
        self.run_js(script)

    def test_benson_chart_order_coverage_and_finished_game_denominator(self):
        self.assertLess(self.page.index('id="eyes"'), self.page.index('id="benson"'))
        self.assertLess(self.page.index('id="benson"'), self.page.index('id="draws"'))
        script = "import assert from 'node:assert/strict';\n"
        script += self.functions("hoverNumber", "iterationColumns", "renderIterations")
        script += """
const row={family:'cg15',run:'run-cg15',iteration:'15',global_iteration:'255',board_sizes:'13',coverage_complete:'1',audited_games:'104',expected_games:'104',recorded_games:'104',available_games:'104',benson_games:'104',benson_stones:'63',mean_benson_stones:String(63/104)};
const section=iterationColumns([],[],[],[],[row])[0].sections.find(s=>s.title==='Opposing stones in Benson-alive');
assert.equal(section.rows.find(r=>r[0]==='Naturally finished games')[1],'104');
assert.equal(section.rows.find(r=>r[0]==='Total stones (Black + White)')[1],'63');
assert.equal(section.rows.find(r=>r[0]==='Mean stones / finished game')[1],hoverNumber(63/104));
const iterationRange=()=>({}),groupLines=()=>[],star='',frontierPoints=()=>[],timingSeries=()=>[];
const number=x=>x==null||x===''?null:Number(x);
const line=(name,data,extra={})=>({name,data,...extra});
const cards=new Map(), rendered=new Map();
const $=id=>{if(!cards.has(id))cards.set(id,{parentElement:{classList:{toggle(){}}}});return cards.get(id);};
const iterationOptions=()=>({}),familyBoundaryGrid=()=>{},familyIterationAxis=x=>x,chart=(id,series)=>rendered.set(id,series);
renderIterations([],[],[],[],[],[row,{...row,global_iteration:'256',coverage_complete:'0'},{...row,global_iteration:'257',benson_games:'0',mean_benson_stones:''}]);
assert.deepEqual(rendered.get('benson')[0].data.map(d=>d[1]),[63/104,null,null]);
"""
        self.run_js(script)

    def test_metrics_combine_train_and_validation_at_one_saved_epoch(self):
        script = "import assert from 'node:assert/strict';\n"
        script += self.functions("hoverNumber", "metricColumns")
        script += """
const row={family:'cg14',run:'run-cg14',iteration:'3',epoch:'2',global_iteration:'39',global_epoch:'42',loss:'1.2',policy_ce:'1',value_mse:'0.01',score_mse:'0.001',ownership_mse:'0.000000001'};
const columns=metricColumns([{...row,epoch:'1',phase:'train'},{...row,phase:'train'},{...row,phase:'validation'}]);
assert.equal(columns.length,1);
assert.equal(columns[0].x,39);
assert.equal(columns[0].title,'cg14 r3 · epoch 2');
assert.deepEqual(columns[0].sections.map(s=>s.title),['Train','Validation']);
assert.ok(columns[0].sections.every(s=>s.rows.length===5));
assert.notEqual(columns[0].sections[0].rows.at(-1)[1],'0');
"""
        self.run_js(script)

    def test_snap_and_band_geometry_are_clipped_to_each_plot(self):
        script = "import assert from 'node:assert/strict';\n"
        script += self.functions("nearestColumn", "columnBand")
        script += """
const columns=[{x:0},{x:100},{x:200}];
assert.equal(nearestColumn(columns,50),0);
assert.equal(nearestColumn(columns,51),1);
assert.equal(nearestColumn(columns,-100),0);
assert.equal(nearestColumn(columns,1000),2);
assert.equal(nearestColumn([],1),-1);
assert.equal(nearestColumn(columns,NaN),-1);
const grid={x:0,width:100};
assert.deepEqual(columnBand(50,40,60,grid),{left:45,width:10,line:5});
assert.deepEqual(columnBand(0,NaN,20,grid),{left:0,width:10,line:0});
assert.deepEqual(columnBand(100,80,NaN,grid),{left:90,width:10,line:10});
assert.deepEqual(columnBand(50,NaN,NaN,grid),{left:40,width:20,line:10});
"""
        self.run_js(script)


if __name__ == "__main__":
    unittest.main()
