import test from 'node:test';
import assert from 'node:assert/strict';
import {readFile,access} from 'node:fs/promises';
import {runInNewContext} from 'node:vm';
import {coreLabs} from '../js/labs-core.js';
import {policyLabs} from '../js/labs-policy.js';
const content=JSON.parse(await readFile(new URL('../data/content.json',import.meta.url),'utf8'));
test('learning modules, section anchors, source references and quizzes resolve',()=>{
  const modules=new Set(content.modules.map(m=>m.id)),sources=new Set(content.sources.map(s=>s.id));
  assert.equal(modules.size,content.modules.length);
  const sections=new Set();
  for(const m of content.modules){assert.ok(m.sections.length>0);for(const s of m.sections){assert.ok(!sections.has(s.id));sections.add(s.id);for(const id of s.sourceIds)assert.ok(sources.has(id),`Unknown source ${id}`)}}
  for(const q of content.quizzes){assert.ok(modules.has(q.moduleId));assert.ok(Number.isInteger(q.answer)&&q.answer>=0&&q.answer<q.options.length)}
  for(const l of [...coreLabs,...policyLabs])assert.ok(modules.has(l.moduleId),`Unknown lab module ${l.moduleId}`);
  for(const s of content.sources)assert.ok(['https:','http:'].includes(new URL(s.url).protocol));
});
test('both original note files and vendored rendering dependencies are available',async()=>{
  for(const file of ['notes/course-notes.md','notes/topic-notes.md','assets/vendor/marked.esm.js','assets/vendor/katex/katex.min.js','assets/vendor/katex/katex.min.css'])await access(new URL('../'+file,import.meta.url));
});
test('display equations and inline teaching formulas parse with the bundled KaTeX',async()=>{
  const context={};
  runInNewContext(await readFile(new URL('../assets/vendor/katex/katex.min.js',import.meta.url),'utf8'),context);
  const render=tex=>context.katex.renderToString(tex,{throwOnError:true,strict:'ignore'});
  for(const module of content.modules)for(const section of module.sections)if(section.formula)render(section.formula);
  function walk(value){
    if(typeof value==='string')for(const match of value.matchAll(/\$([^$\n]+)\$/g))render(match[1]);
    else if(Array.isArray(value))value.forEach(walk);
    else if(value&&typeof value==='object')Object.values(value).forEach(walk);
  }
  walk(content);
});
