import {focusVoice,vocalEntrance} from './focus.js'
import {wordGrid} from './word-grid.js'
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
self.onmessage=async({data:{pcm,lang,alternate=false,precision=true,focus=true}})=>{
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
  let part=0
  const model=await pipeline('automatic-speech-recognition','whisper-base',{quantized:true})
  const duration=pcm.length/16000
  const windowSize=alternate?16:lang==='ru'?28:18,stride=alternate||lang!=='ru'?3:4
  const count=Math.max(1,Math.ceil((duration-2*stride)/(windowSize-2*stride)))
  const report=()=>postMessage({stage:'Вокал · фрагмент '+Math.min(part+1,count)+' из '+count,progress:.59+.39*Math.min(part/count,1)})
  report()
  const options={chunk_callback:()=>{part++;report()},chunk_length_s:windowSize,stride_length_s:stride,task:'transcribe',...(lang==='auto'?{}:{language:lang})}
  const format=rows=>rows.map(({start,end,text},i)=>(i+1)+'\n'+stamp(start)+' --> '+stamp(end)+'\n'+text).join('\n\n')
  if(precision){
   try{
    const out=await model(pcm,{...options,return_timestamps:'word'})
    const rows=wordGrid(out.chunks,pcm,entrance)
    if(rows.length){
     postMessage({text:format(rows),marks:rows})
     return
    }
   }catch{
    part=0;postMessage({stage:'Метки слов недоступны · проверяем строки',progress:.6})
   }
  }
  const out=await model(pcm,{...options,return_timestamps:true})
  const lines=[]
  for(const [i,row] of out.chunks.entries()){
   const [start,finish]=row.timestamp
   const a=Math.max(0,start??0),b=Math.min(duration,finish??out.chunks[i+1]?.timestamp[0]??duration)
   const text=row.text.trim().replace(/\s+/gu,' ')
   if(start==null||a>=b||!text||!/[\p{L}\p{N}]/u.test(text))continue
   let audible=false
   for(let j=Math.floor(a*16000);j<b*16000;j++)if(Math.abs(pcm[j])>.0001){audible=true;break}
   if(!audible)continue
   const prev=lines.at(-1)
   if(prev&&prev.text.toLowerCase()===text.toLowerCase()&&a<prev.end-.12){prev.end=Math.max(b,prev.end);continue}
   lines.push({start:a,end:b,text})
  }
  postMessage({text:lines.map(({start,end,text},i)=>(i+1)+'\n'+stamp(start)+' --> '+stamp(end)+'\n'+text).join('\n\n')})
 }catch(e){postMessage({error:String(e.message||e).slice(0,170)})}
}
