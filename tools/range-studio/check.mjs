import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { spawnSync } from 'node:child_process';
import vm from 'node:vm';

// Exercise the same functions as the offline UI without installing a browser.
const html = readFileSync(new URL('./Range-Studio.html', import.meta.url), 'utf8');
const inline = html.match(/<script>([\s\S]*?)<\/script>/)?.[1];
assert.ok(inline);
const context = vm.createContext({
  document: { getElementById: () => ({ append() {} }), createElement: () => ({}), querySelectorAll: () => [] },
});
const evaluate = expr => vm.runInContext(expr, context);
evaluate(inline.replace(/initGen\(\);initDef\(\);initTrim\(\);render\(\);\s*$/, ''));

assert.ok(evaluate(`(()=>{
  const pairs=riverCombos(map(()=>1));
  const counts=pairs.reduce((n,[a,b])=>{n[a[0]===b[0]?0:a[1]===b[1]?1:2]++;return n},[0,0,0]);
  return new Set(pairs.map(([a,b])=>a+b)).size===1326 && counts.join() === '78,312,936'
    && riverCombos(map(()=>1),solverBoard('Qh,8c,3d,6s,2c')).length===1081;
})()`));
assert.throws(() => evaluate("solverBoard('Ah,Ah,2s,3s,4s')"), /5 张不同/);
assert.throws(() => evaluate("riverFrame(solverDraft)"), /先为 IP 和 OOP/);
assert.ok(evaluate(`(()=>{
  const z={format:PRESET_FORMAT,anchors:{linear:anchors('linear'),polar:anchors('polar')}};
  const source=JSON.stringify(z), r=readPresets(source);
  return JSON.stringify(r)===JSON.stringify(z.anchors);
})()`));
assert.throws(() => evaluate(`(()=>{
  const a={linear:anchors('linear'),polar:anchors('polar')};
  a.polar[0].v.A5s=1.01;
  readPresets(JSON.stringify({format:PRESET_FORMAT,anchors:a}));
})()`), /169 个合法/);
assert.throws(() => evaluate(`(()=>{
  const a={linear:anchors('linear'),polar:anchors('polar')};
  a.polar[1].c=0;
  readPresets(JSON.stringify({format:PRESET_FORMAT,anchors:a}));
})()`), /严格递增/);
assert.throws(() => evaluate(`riverFrame({
  ...solverDraft,board:'Ac,Ad,Ah,As,2c',seat:[{weights:polar(0)},{weights:polar(1)}]
})`), /范围为空/);
const frame=evaluate(`(()=>{
  const x={...solverDraft,board:'Qh,8c,3d,6s,Ah',seat:[{weights:polar(1)},{weights:polar(1)}]};
  const result=riverFrame(x);
  if(result.rr[0].length!==12 || result.rr[0].some(([a,b])=>a==='Ah'||b==='Ah'))throw Error('board collision');
  return result.frame;
})()`);
assert.match(frame, /5cAc:0.25/);
assert.match(frame, /KcKd:0.9/);
assert.ok(frame.endsWith('\n') && !frame.includes('\r'));

if (process.argv[2]) {
  const cp=spawnSync(process.argv[2],['--memory-limit','134217728','river-wide-review-stdin'],{
    input:frame,encoding:'utf8',timeout:15000,
  });
  assert.ifError(cp.error);
  assert.equal(cp.status,0,cp.stderr);
  assert.match(cp.stdout,/^river-policy\t2\t/);
  assert.match(cp.stdout,/\t5cAc\t0\.25\n/);
  assert.match(cp.stdout,/\tKcKd\t0\.9\n/);
  console.log(cp.stdout.split('\n')[0]);
}
console.log('Range Studio checks passed');
