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
self.onmessage=async({data:{pcm,lang}})=>{
 try{
  let part=0;
  const model=await pipeline('automatic-speech-recognition','whisper-base',{quantized:true});
  const duration=pcm.length/16000;
  const count=Math.max(1,Math.ceil((duration-6)/12));
  const report=()=>postMessage({stage:'Вокал · фрагмент '+Math.min(part+1,count)+' из '+count,progress:.59+.39*Math.min(part/count,1)});
  report();
  const out=await model(pcm,{chunk_callback:()=>{part++;report()},chunk_length_s:18,stride_length_s:3,return_timestamps:true,task:'transcribe',...(lang==='auto'?{}:{language:lang})});
  const text=out.chunks.map(({timestamp:[a,b],text},i,arr)=>{
   const end=b??arr[i+1]?.timestamp[0]??pcm.length/16000;
   if(a==null||end<=a||!text.trim())return '';
   return (i+1)+'\n'+stamp(a)+' --> '+stamp(end)+'\n'+text.trim();
  }).filter(Boolean).join('\n\n');
  postMessage({text});
 }catch(e){postMessage({error:String(e.message||e).slice(0,170)})}
};
