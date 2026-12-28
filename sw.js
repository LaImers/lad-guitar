const scope = self.registration.scope
const prefix = 'lad-shell-' + new URL(scope).pathname + '-'
const version = prefix + 'index-B6MPtkDS.css-index-DsBypnqi.js'
const manifest = new URL('offline-assets.json',scope).href
self.addEventListener('install',event=>event.waitUntil((async()=>{
 const r=await fetch(manifest,{cache:'no-store'})
 if(!r.ok)throw Error('Offline manifest unavailable')
 const list=await r.json()
 const cache=await caches.open(version)
 await cache.addAll(list.map(name=>new Request(new URL(name,scope),{cache:'reload'})))
 await self.skipWaiting()
})()))
self.addEventListener('activate',event=>event.waitUntil((async()=>{
 for(const key of await caches.keys())if(key!==version&&(key.startsWith(prefix)||key==='lad-shell-v34'&&new URL(scope).pathname==='/'))await caches.delete(key)
 await self.clients.claim()
})()))
self.addEventListener('fetch',event=>{
 const req=event.request
 if(req.method!=='GET'||!req.url.startsWith(scope))return
 const rel=req.url.slice(scope.length)
 if(/^(api|lad|local-asr|models)\//.test(rel))return
 event.respondWith((async()=>{
  const shell=await caches.open(version)
  const hit=await shell.match(req,{ignoreSearch:true})
  if(hit)return hit
  if(req.mode==='navigate')return (await shell.match(scope))||fetch(req)
  return fetch(req)
 })())
})
