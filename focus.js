export function fft(re,im){
 const n=re.length;for(let i=1,j=0;i<n;i++){let b=n>>1;for(;j&b;b>>=1)j^=b;j^=b;if(i<j){[re[i],re[j]]=[re[j],re[i]];[im[i],im[j]]=[im[j],im[i]];}}
 for(let len=2;len<=n;len<<=1){const a=-2*Math.PI/len,wr=Math.cos(a),wi=Math.sin(a);for(let i=0;i<n;i+=len){let ur=1,ui=0;for(let j=0;j<len/2;j++){const p=i+j,q=p+len/2,vr=re[q]*ur-im[q]*ui,vi=re[q]*ui+im[q]*ur;re[q]=re[p]-vr;im[q]=im[p]-vi;re[p]+=vr;im[p]+=vi;const x=ur*wr-ui*wi;ui=ur*wi+ui*wr;ur=x;}}}
}
// Frequency-selective suppression of locally persistent accompaniment.
// Estimate the background from the quiet half of overlapping analysis frames.
// Preserve phase, exact duration and fast transients. Avoid gating speech-only input.
export function focusVoice(pcm,report){
 const n=1024,hop=256,half=n/2,block=192,frames=Math.ceil((pcm.length+half)/hop)
 const win=Float64Array.from({length:n},(_,i)=>.5-.5*Math.cos(2*Math.PI*i/n))
 const re=new Float64Array(n),im=new Float64Array(n),out=new Float32Array(pcm.length)
 let processed=0,prev=null
 function load(t){
  const at=t*hop-half
  for(let j=0;j<n;j++)re[j]=(pcm[at+j]||0)*win[j]
  im.fill(0);fft(re,im)
 }
 for(let start=0;start<frames;start+=block){
  if(report&&start%(block*8)===0)report(start/frames)
  const profile=new Float64Array(half)
  const from=Math.max(0,start-48),to=Math.min(frames,start+block+48)
  const count=Math.ceil((to-from)/4)
  const columns=Array.from({length:half},()=>new Float32Array(count))
  for(let t=from;t<to;t+=4){
   load(t)
   for(let k=1;k<half;k++)columns[k][(t-from)/4]=Math.hypot(re[k],im[k])
  }
  let peak=0
  for(let k=1;k<half;k++){
   const a=columns[k].sort(),q=a[Math.floor(.55*count)]
   profile[k]=q
   peak=Math.max(peak,q)
  }
  let active=0
  const floor=new Float64Array(half)
  for(let k=4;k<half-2;k++){
   const a=columns[k]
   if(profile[k]<peak*.008||a[Math.floor(.26*count)]<.15*profile[k]||a[Math.floor(.84*count)]>profile[k]*5)continue
   if(profile[k]>peak*.22&&profile[k]>profile[k-1]&&profile[k]>=profile[k+1])active++
   floor[k]=profile[k]
  }
  if(active<2||peak<.0001)floor.fill(0)
  else processed++
  for(let t=start;t<Math.min(start+block,frames);t++){
   load(t)
   const mix=prev?Math.min(1,(t-start)/28):1
   for(let k=1;k<half;k++){
    const noise=(1-mix)*(prev?.[k]||0)+mix*floor[k]
    if(!noise)continue
    const ratio=noise*2.7/(Math.hypot(re[k],im[k])+1e-10)
    const gain=.065+.935/(1+ratio**4)
    re[k]*=gain;im[k]*=gain;re[n-k]*=gain;im[n-k]*=gain
   }
   for(let k=0;k<n;k++)im[k]=-im[k]
   fft(re,im)
   const at=t*hop-half
   for(let k=Math.max(0,-at);k<n&&at+k<out.length;k++)out[at+k]+=re[k]*win[k]/(n*1.5)
  }
  prev=floor
 }
 return processed?out:pcm
}
// For a word that spans an instrumental opening, look for a sustained
// increase above the accompaniment. A single pick attack is insufficient.
export function vocalEntrance(pcm){
 const energy=[]
 const limit=Math.min(pcm.length,16000*12)
 for(let a=0;a<limit;a+=160){
  let high=0,mid=0
  for(let i=a;i<a+160&&i<limit;i++){
   high+=(pcm[i]-2*(pcm[i-1]||0)+(pcm[i-2]||0))**2
   mid+=(pcm[i]-(pcm[i-6]||0))**2
  }
  energy.push(Math.sqrt(mid*.075+high))
 }
 const scale=energy.slice().sort((x,y)=>x-y)[Math.floor(.96*energy.length)]
 if(!(scale>.0001))return null
 const threshold=scale*.11
 const first=energy.findIndex((v,i)=>v>threshold&&energy.slice(i,i+12).filter(j=>j>threshold).length>=8)
 if(first<15)return null
 return Math.max(0,first*.01-.035)
}
