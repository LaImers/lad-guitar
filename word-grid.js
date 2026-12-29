// Word boundaries returned by Whisper can overlap or run backwards at window seams.
// Repair only the conflicting run by least-squares monotone regression.
export function orderedStarts(values,limit){
 const groups=[],gap=Math.min(.035,limit/(values.length*2))
 for(let i=0;i<values.length;i++){
  const t=values[i]
  groups.push({v:Math.max(0,Math.min(limit-values.length*gap,t-i*gap)),n:1})
  while(groups.length>1&&groups.at(-2).v>groups.at(-1).v){
   const b=groups.pop(),a=groups.pop()
   groups.push({v:(a.v*a.n+b.v*b.n)/(a.n+b.n),n:a.n+b.n})
  }
 }
 return groups.flatMap(({v,n})=>Array(n).fill(v)).map((v,i)=>v+i*gap)
}
export function activity(pcm,sr=16000){
 const hop=Math.round(sr*.01),rms=new Float32Array(Math.ceil(pcm.length/hop))
 let peak=0
 for(let i=0;i<rms.length;i++){
  let sum=0
  for(let j=i*hop;j<Math.min(pcm.length,(i+1)*hop);j++)sum+=pcm[j]*pcm[j]
  rms[i]=Math.sqrt(sum/hop)
  peak=Math.max(peak,rms[i])
 }
 const threshold=Math.max(1e-5,peak*.013)
 return {rms,threshold}
}
const ms=x=>Math.round(x*1000)/1000
export function wordGrid(chunks,pcm,entrance=null){
 const duration=pcm.length/16000
 const {rms,threshold}=activity(pcm)
 const words=chunks.filter(c=>c.text?.trim()&&Number.isFinite(c.timestamp?.[0])&&c.timestamp[0]<duration+.2)
 if(!words.length)return []
 const starts=orderedStarts(words.map(w=>w.timestamp[0]),duration)
 const items=[]
 for(let i=0;i<words.length;i++){
  const raw=words[i],text=raw.text.trim().replace(/\s+/gu,' ')
  const next=starts[i+1]??duration
  let start=starts[i],end=raw.timestamp[1]
  if(!Number.isFinite(end)||end<=start+.025)end=next
  end=Math.min(end,next)
  // The model often assigns the first token to zero, including the intro.
  // Never move it across the following token or trim normal short words.
  if(i===0&&Number.isFinite(entrance)&&entrance>start+.12&&entrance<=end+.18&&end-start>.28){
   start=Math.min(entrance,end-.115)
  }
  // Remove leading and trailing silence only when there is audible support.
  let a=Math.floor(start*100),b=Math.min(rms.length,Math.ceil(end*100))-1
  while(a<=b&&rms[a]<threshold)a++
  while(b>=a&&rms[b]<threshold)b--
  if(a>b)continue
  if(a/100-start>.1)start=Math.max(start,a/100-.045)
  if(end-(b+1)/100>.15)end=Math.min(end,(b+1)/100+.06)
  if(ms(end)<=ms(start))continue
  if(!/[\p{L}\p{N}]/u.test(text)){
   if(items.length&&/^[.,?!:;…]+$/u.test(text))items.at(-1).text+=text
   continue
  }
  items.push({text,start:ms(start),end:ms(end),space:/^\s/u.test(raw.text)})
 }
 const lines=[]
 let current
 for(const word of items){
  const prev=current?.words.at(-1)
  if(!current||word.start-prev.end>.55||word.end-current.start>7.5||current.text.length+word.text.length>68||
    /[.?!…。！？][»”"]?$/u.test(prev.text)&&current.words.length>=2||
    current.words.length>=6&&(/[,;:]$/u.test(prev.text)||word.start-prev.end>.22)){
   current={text:'',start:word.start,end:word.end,words:[]};lines.push(current)
  }
  const join=current.text&&(word.space||!/[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}]/u.test(word.text))?' ':''
  current.text+=join
  current.words.push({text:word.text,char:current.text.length,start:word.start,end:word.end})
  current.text+=word.text;current.end=word.end
 }
 return lines
}

// Split only across sustained valleys. Offsets are source samples, so rounding
// errors cannot accumulate between windows. Dense passages retain overlap.
export function phraseWindows(pcm){
 const rate=16000,hop=320
 if(pcm.length<=18*rate)return [[0,pcm.length]]
 const levels=[]
 for(let a=0;a<pcm.length;a+=hop){
  let sum=0
  for(let i=a;i<a+hop&&i<pcm.length;i++){
   const band=pcm[i]-(pcm[i-5]||0)
   sum+=band*band+.008*pcm[i]*pcm[i]
  }
  levels.push(Math.sqrt(sum/hop))
 }
 // Prefer near-silence over scored valleys, keeping at least four seconds
 // per call. Split the intervening audio by the same pause rule below.
 const cuts=[0]
 for(let i=0;i<levels.length;i++){
  if(levels[i]>.00002)continue
  const start=i
  while(i<levels.length&&levels[i]<=.00002)i++
  const at=Math.floor((i+start)*.5)*hop
  if(i-start>=19&&at-cuts.at(-1)>=4*rate&&pcm.length-at>=4*rate)cuts.push(at)
 }
 if(cuts.length>1){
  cuts.push(pcm.length)
  return cuts.slice(1).flatMap((b,i)=>{
   const a=cuts[i]
   let head=a,tail=b
   while(tail-head>rate&&levels[Math.floor(head/hop)]<=.00002)head+=hop
   while(tail-head>rate&&levels[Math.floor((tail-1)/hop)]<=.00002)tail-=hop
   return phraseWindows(pcm.subarray(head,tail)).map(([x,y])=>[head+x,head+y])
  })
 }
 const ranges=[]
 let begin=0,probe=0
 while(levels.length-probe>900){
  const limit=Math.min(probe+732,levels.length-310)
  const sorted=levels.slice(probe,limit+100).sort((a,b)=>a-b)
  const ref=sorted[Math.floor(sorted.length*.88)]
  let best=Infinity,cut=0
  for(let i=probe+370;i<=limit;i++){
   let wide=0,near=0
   for(let j=-13;j<=13;j++){
    const v=levels[i+j]
    wide+=v
    if(Math.abs(j)<=4)near+=v
   }
   if(near/9>ref*.14||wide/27>ref*.26)continue
   const score=wide/27+near/9+levels.slice(i-16,i+17).reduce((a,b)=>a+b)/66+ref*.09*Math.abs(i-probe-535)/250
   if(score<best){best=score;cut=i}
  }
  if(!cut){probe+=330;continue}
  ranges.push([begin,cut*hop])
  probe=cut;begin=cut*hop
 }
 ranges.push([begin,pcm.length])
 return ranges
}

export function shiftGrid(lines,samples){
 const offset=samples/16000
 const move=x=>({...x,start:ms(x.start+offset),end:ms(x.end+offset)})
 return lines.map(line=>({...move(line),words:line.words.map(move)}))
}

// In dense mixes a sustained valley may never occur. Bound the work sent to
// a single decoder call. Choose the quietest 100 ms near the target boundary.
export function boundedWindows(pcm,ranges){
 const rate=16000,hop=320
 const result=[]
 for(const [a,b] of ranges){
  if(b-a<=45*rate){result.push([a,b]);continue}
  let from=a
  while(b-from>27*rate){
   const target=Math.min(b-8*rate,from+22*rate)
   let cut=target,best=Infinity
   for(let i=target-3*rate;i<=Math.min(target+3*rate,b-7*rate);i+=hop){
    let energy=0
    for(let j=i-800;j<i+800;j+=4){
     const delta=pcm[j]-pcm[j-5]
     energy+=delta*delta+.008*pcm[j]*pcm[j]
    }
    const score=energy*(1+.12*Math.abs(i-target)/rate)
    if(score<best){best=score;cut=i}
   }
   result.push([from,cut]);from=cut
  }
  result.push([from,b])
 }
 return result
}
