// LLM Sizer engine tests — run with:  node tests/engine.test.js
// Extracts the first <script> block of index.html (the DOM-free calculation module) and checks
// that every model / GPU produces sane numbers. The weekly update task must keep this green.
const fs = require("fs");
const path = require("path");
const html = fs.readFileSync(path.join(__dirname, "..", "index.html"), "utf8");
const a = html.indexOf("<script>") + "<script>".length;
const b = html.indexOf("</script>", a);
const engine = html.slice(a, b);

const api = new Function(engine + `
  return { SIZER_META, MODELS, GPUS, RUNTIMES, WEIGHT_QUANTS, KV_QUANTS, CMP_PLATFORMS,
           computeInference, computeMultiModel, computeFinetune, comparePlatforms, runtimeOf, kvBytesPerStream };`)();
const { SIZER_META, MODELS, GPUS, computeInference, computeMultiModel, computeFinetune, comparePlatforms, runtimeOf, kvBytesPerStream } = api;

let failed = 0, checks = 0;
function ok(cond, msg){ checks++; if (!cond){ failed++; console.error("FAIL:", msg); } }
const finite = x => typeof x === "number" && isFinite(x);
const vllm = runtimeOf("vllm");
const base = (model, gpu, extra = {}) => ({ model, gpu, wq:"fp8", kvq:"fp8", seq:8192, outTokens:1024, batch:1, users:1,
  ic: GPUS.find(g=>g.key===gpu).ics[0], internode:"ib-ndr", rt:vllm, topo:{ nodes:1, perNode:8, tp:8, pp:1 }, ...extra });

// ---- metadata
ok(/^\d+\.\d+/.test(SIZER_META.version), "SIZER_META.version");
ok(/^\d{4}-\d{2}-\d{2}$/.test(SIZER_META.updated), "SIZER_META.updated is a date");
ok(!!SIZER_META.apxml.version, "SIZER_META.apxml.version");

// ---- model table integrity
const keys = new Set(), repos = new Set();
for (const m of MODELS){
  ok(!keys.has(m.key), "duplicate model key " + m.key); keys.add(m.key);
  for (const r of [m.repo, ...(m.also || [])]){
    ok(!repos.has(r.toLowerCase()), "duplicate repo " + r); repos.add(r.toLowerCase());
  }
  for (const f of ["family","name","repo","date","params","layers","hidden","heads","kv","hd","vocab","attn","ctx","modality","license","feature"])
    ok(m[f] != null, `${m.key}: missing ${f}`);
  ok(["gqa","mla","swa","linear","mamba","csa"].includes(m.attn), `${m.key}: unknown attn ${m.attn}`);
  ok(m.active == null || m.active <= m.params, `${m.key}: active > params`);
  ok(/^\d{4}-\d{2}$/.test(m.date), `${m.key}: date format`);
  const kv = kvBytesPerStream(m, 32768, 1);
  ok(finite(kv) && kv > 0, `${m.key}: KV bytes`);
  // KV must grow monotonically with context
  ok(kvBytesPerStream(m, 65536, 1) >= kv, `${m.key}: KV monotonic`);
}
ok(MODELS[0].family === "Qwen", "Qwen listed first");
ok(MODELS.find(m=>m.family!=="Qwen").family === "DeepSeek", "DeepSeek listed second");

// ---- every model on B300 x8 gives finite numbers (or a clean 'does not fit')
for (const m of MODELS){
  const r = computeInference(base(m.key, "b300"));
  ok(finite(r.totalGB) && finite(r.capGB), `${m.key}: memory finite`);
  if (r.fits){
    ok(finite(r.tps) && r.tps > 0, `${m.key}: tps`);
    ok(finite(r.ttft) && r.ttft > 0, `${m.key}: ttft`);
    ok(finite(r.e2e) && r.e2e > r.ttft, `${m.key}: e2e > ttft`);
    ok(Math.abs(r.e2e - (r.ttft + r.outTokens / r.tpsPerStream)) < 1e-6, `${m.key}: e2e = ttft + out/tps`);
  } else {
    ok(r.tps === null && r.e2e === null, `${m.key}: no speed when it does not fit`);
  }
}

// ---- every GPU: single card and its default count
for (const g of GPUS){
  for (const n of [1, g.defaultN]){
    if (!g.perNodeOpts.includes(n) && n !== 1) continue;
    const r = computeInference(base("qwen3.8-27b", g.key, { topo:{ nodes:1, perNode:n, tp:n, pp:1 } }));
    ok(finite(r.totalGB) && finite(r.pct), `${g.key} x${n}: memory finite`);
    if (r.fits) ok(finite(r.e2e) && r.e2e > 0, `${g.key} x${n}: e2e`);
  }
}

// ---- E2E semantics
{
  const noOut = computeInference(base("qwen3.8-27b", "b300", { outTokens:0 }));
  ok(noOut.e2e === null && noOut.seq === 8192, "no output tokens -> no E2E, context = input");
  const r = computeInference(base("qwen3.8-27b", "b300", { seq:50000, outTokens:30000 }));
  ok(r.seq === 80000 && r.seqIn === 50000 && r.outTokens === 30000, "context = input + output");
  const over = computeInference(base("qwen3.8-27b", "b300", { seq:250000, outTokens:30000 }));
  ok(over.ctxOver && over.seq === 262144 && over.outTokens === 12144, "output truncated at the model limit");
  // more output tokens -> longer E2E, same TTFT
  const r2 = computeInference(base("qwen3.8-27b", "b300", { seq:50000, outTokens:60000 }));
  ok(r2.e2e > r.e2e && Math.abs(r2.ttft - r.ttft) < 1e-9, "E2E grows with output, TTFT does not");
}

// ---- pipeline parallel: a single stream must not get slower (or faster) than ~one stage's bandwidth allows
{
  const one = computeInference(base("qwen3.8-27b", "b300", { topo:{ nodes:1, perNode:1, tp:1, pp:1 } }));
  const pp8 = computeInference(base("qwen3.8-27b", "b300", { topo:{ nodes:1, perNode:8, tp:1, pp:8 } }));
  const ratio = pp8.tpsPerStream / one.tpsPerStream;
  ok(ratio > 0.9 && ratio <= 1.0, `PP8 single stream ≈ single GPU (ratio ${ratio.toFixed(3)})`);
  ok(pp8.ttft >= one.ttft * 0.999, "PP does not shorten single-request TTFT");
  const pp8many = computeInference(base("qwen3.8-27b", "b300", { users:16, topo:{ nodes:1, perNode:8, tp:1, pp:8 } }));
  ok(pp8many.tps > pp8.tps * 4, "PP throughput scales with concurrent streams");
}

// ---- asymmetric prefill (DeepSeek V4.1): TTFT uses activePrefill
{
  const m = MODELS.find(x=>x.key==="ds-v4.1-flash");
  ok(m && m.activePrefill === 8 && m.active === 16, "ds-v4.1-flash active params");
  const r = computeInference(base("ds-v4.1-flash", "b300", { seq:50000, outTokens:30000 }));
  ok(r.fits, "DeepSeek-V4.1-Flash fits on B300 x8 at FP8");
  const h20 = computeInference(base("ds-v4.1-flash", "h20", { topo:{ nodes:1, perNode:4, tp:4, pp:1 } }));
  ok(!h20.fits, "DeepSeek-V4.1-Flash does not fit on H20 x4 at FP8");
}

// ---- platform comparison: B300 x8 must beat H200 x8 on E2E for a long-output request
{
  const rows = comparePlatforms(base("qwen3.8-27b", "h200-sxm", { seq:50000, outTokens:30000 }));
  const h200 = rows.find(x=>x.key==="h200-sxm").r, b300 = rows.find(x=>x.key==="b300").r;
  ok(h200.fits && b300.fits, "both platforms fit Qwen3.8-27B");
  ok(b300.e2e < h200.e2e, "B300 x8 E2E < H200 x8 E2E");
  ok(h200.e2e / b300.e2e < 4, "speed-up stays in a plausible range (<4x)");
}

// ---- multi-model and fine-tune still work
{
  const mm = computeMultiModel({ gpu:"b300", topo:{ nodes:1, perNode:8 }, ic:"nvlink", internode:"ib-ndr", rt:vllm,
    workloads:[{ model:"qwen3.8-27b", wq:"fp8", kvq:"fp8", seq:32768, batch:1, users:8 },
               { model:"ds-v4.1-flash", wq:"fp8", kvq:"fp8", seq:65536, batch:1, users:4 }] });
  ok(finite(mm.totalGB) && mm.items.length === 2, "multi-model");
  const ft = computeFinetune({ model:"qwen3.8-27b", gpu:"b300", nGpu:8, method:"lora", rank:16, opt:"adamw", ckpt:true, batch:1, seq:4096, samples:10000, epochs:3 });
  ok(finite(ft.totalGB) && finite(ft.hours) && ft.hours > 0, "fine-tune");
}

console.log(`${checks - failed}/${checks} checks passed · ${MODELS.length} models · ${GPUS.length} GPUs · v${SIZER_META.version}`);
process.exit(failed ? 1 : 0);
