import {focusVoice,vocalEntrance} from './focus.js'
import {boundedWindows,wordGrid,phraseWindows,shiftGrid} from './word-grid.js'
import {env,pipeline} from './transformers.min.js';
env.allowLocalModels=true;
env.allowRemoteModels=false;
env.useBrowserCache=false;
env.localModelPath=new URL('./',self.location.href).href;
const sizes={"decoder_model_merged_quantized.onnx": [12000000, 12000000, 12000000, 12000000, 5707539], "encoder_model_quantized.onnx": [12000000, 11200850]};
const get=self.fetch.bind(self);
const total=Object.values(sizes).flat().reduce((a,b)=>a+b,0);
let loaded=0;
self.fetch=async (input,opts)=>{
 const url=new URL(typeof input==='string'?input:input.url||input.href,self.location.href);
 const name=url.pathname.split('/').pop();if(url.pathname.includes('/whisper-base/')){url.href=new URL(name,self.location.href).href;input=url.href;}
 if(!Object.hasOwn(sizes,name))return get(input,opts);
 const chunks=[];
 for(const [i,length] of sizes[name].entries()){
  const address=url.href+i+'.bin';
  let bytes;
  for(let attempt=0;attempt<2;attempt++){
   try{
    const r=await get(address,{signal:AbortSignal.timeout(90000),cache:attempt?'reload':'force-cache'});
    if(!r.ok)throw Error('HTTP '+r.status);
    bytes=await r.arrayBuffer();
    if(bytes.byteLength!==length)throw Error('файл модели загружен не полностью');
    break;
   }catch(e){if(attempt)throw Error(name+' · '+e.message)}
  }
  chunks.push(bytes);loaded+=length;
  postMessage({stage:'Загрузка модели вокала · '+Math.round(loaded/total*100)+'%',progress:.35+.23*loaded/total});
 }
 return new Response(new Blob(chunks),{headers:{'Content-Type':'application/octet-stream','Content-Length':String(sizes[name].reduce((a,b)=>a+b,0))}});
};
env.backends.onnx.wasm.numThreads=1;
env.backends.onnx.wasm.wasmPaths=new URL('./',self.location.href).href;
const stamp=t=>new Date(Math.round(t*1000)).toISOString().slice(11,23).replace('.',',');
// Keep a short recording intact. For longer vocals use overlapping windows.
function prepare(pcm){
 let peak=0,power=0
 for(let i=0;i<pcm.length;i++){peak=Math.max(peak,Math.abs(pcm[i]));power+=pcm[i]*pcm[i]}
 if(!pcm.length||peak<1e-5||power/pcm.length<1e-11)return false
 if(peak<.5){
  const gain=Math.min(32,.82/peak)
  for(let i=0;i<pcm.length;i++)pcm[i]*=gain
 }
 return true
}
self.onmessage=async({data:{pcm,lang,alternate=false,precision=true,focus=true,windows=null}})=>{
 try{
  let entrance=null
  if(focus){
   const filtered=focusVoice(pcm,v=>postMessage({stage:'Ослабляем сопровождение · '+Math.floor(100*v)+'%',progress:.32+.03*v}))
   if(filtered!==pcm){
    // Use the same signed 16-bit scale as the WAV path and bound inverse-FFT peaks.
    for(let i=0;i<filtered.length;i++)filtered[i]=Math.round(32767*Math.max(-1,Math.min(1,filtered[i])))/32768
    pcm=filtered
    entrance=vocalEntrance(pcm)
   }
  }
  if(!prepare(pcm)){postMessage({text:''});return}
  const model=await pipeline('automatic-speech-recognition','whisper-base',{quantized:true})
  const windowSize=alternate?16:lang==='ru'?28:18,stride=alternate||lang!=='ru'?3:4
  const initial=windows?.length?windows.flatMap(([l,r])=>{
   const begin=Math.max(0,l),end=Math.min(pcm.length,r)
   if(end-begin<3200)return []
   return phraseWindows(pcm.subarray(begin,end)).map(([a,b])=>[a+begin,b+begin])
  }):!alternate?phraseWindows(pcm):[[0,pcm.length]]
  const spans=boundedWindows(pcm,initial)
  let indexNow=0
  const report=()=>postMessage({stage:'Вокал · фрагмент '+(indexNow+1)+' из '+spans.length,progress:.59+.39*indexNow/spans.length})
  const options={chunk_callback:report,chunk_length_s:windowSize,stride_length_s:stride,task:'transcribe',...(lang==='auto'?{}:{language:lang})}
  const format=rows=>rows.map(({start,end,text},i)=>(i+1)+'\n'+stamp(start)+' --> '+stamp(end)+'\n'+text).join('\n\n')
  const rows=[]
  let missed=0
  for(const [index,[a,b]] of spans.entries()){
   indexNow=index;report()
   const before=rows.length
   try{
    const clip=pcm.subarray(a,b)
    if(!clip.some(v=>Math.abs(v)>.0001))continue
    if(precision){
     try{
      const out=await model(clip,{...options,return_timestamps:'word'})
      const intro=a===0?entrance:focus?vocalEntrance(clip):null
      const marked=wordGrid(out.chunks,clip,intro)
      if(marked.length){
       rows.push(...shiftGrid(marked,a))
       continue
      }
     }catch{
      postMessage({stage:'Метки слов недоступны · проверяем строки',progress:.59+.39*index/spans.length})
     }
    }
    // Retry only this interval. A failed window cannot discard earlier word times.
    const out=await model(clip,{...options,return_timestamps:true})
    const limit=clip.length/16000
    for(const [i,row] of out.chunks.entries()){
     const [start,finish]=row.timestamp
     const l=Math.max(0,start??0),r=Math.min(limit,finish??out.chunks[i+1]?.timestamp[0]??limit)
     const text=row.text.trim().replace(/\s+/gu,' ')
     if(start==null||!Number.isFinite(l+r)||l>=r||!text||!/[\p{L}\p{N}]/u.test(text))continue
     if(!clip.subarray(Math.floor(l*16000),Math.ceil(r*16000)).some(v=>Math.abs(v)>.0001))continue
     const t=l+a/16000,end=r+a/16000,prev=rows.at(-1)
     if(prev&&prev.text.toLowerCase()===text.toLowerCase()&&t<prev.end-.12){prev.end=Math.max(end,prev.end);continue}
     rows.push({start:t,end,text})
    }
   }catch(error){
    if(spans.length===1)throw error
    missed++
   }finally{
    if(spans.length>1){
     const added=rows.slice(before)
     postMessage({stage:'Проверено фрагментов · '+(index+1)+' из '+spans.length,progress:.59+.39*(index+1)/spans.length,partial:added.length?format(rows):undefined,marks:added.filter(r=>r.words?.length)})
    }
   }
  }
  if(missed&&!rows.length)throw Error('Не удалось обработать фрагменты записи.')
  postMessage({text:format(rows),missed,marks:precision?rows.filter(r=>r.words?.length):undefined})
 }catch(e){postMessage({error:String(e.message||e).slice(0,170)})}
}
