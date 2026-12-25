// 사진 글자 인식 (브라우저 안에서만 실행). PaddleOCR PP-OCRv5 모델 + ONNX Runtime Web
// 글자 위치 찾기(det) → 줄마다 잘라 읽기(rec) → 줄 순서대로 정리
'use strict';
let ort,det,rec,dict;

async function load(base,onProg){
  if(rec)return;
  const get=async(f,from,size)=>{const r=await fetch(base+f);if(!r.ok)throw new Error('download '+f);
    if(!r.body||!r.body.getReader)return new Uint8Array(await r.arrayBuffer());
    const rd=r.body.getReader(),ch=[];let n=0;for(;;){const {done,value}=await rd.read();if(done)break;ch.push(value);n+=value.length;onProg(from+n/SIZE)}
    const o=new Uint8Array(n);let p=0;for(const c of ch){o.set(c,p);p+=c.length}return o};
  const S=[4896928,13488748,11210254],SIZE=S[0]+S[1]+S[2];
  const d=await get('det.bin',0),r=await get('rec.bin',S[0]/SIZE),w=await get('ort.wasm',(S[0]+S[1])/SIZE);
  dict=['',...(await (await fetch(base+'dict.txt')).text()).split('\n').slice(0,11945),' '];
  ort=await import('./ort.js');ort.env.wasm.wasmPaths={mjs:base+'ort-glue.js'};ort.env.wasm.numThreads=1;ort.env.wasm.wasmBinary=w.buffer;
  det=await ort.InferenceSession.create(d);rec=await ort.InferenceSession.create(r);
}

// 원본에서 (cx,cy) 중심, 각도 (ux,uy), 크기 w×h 영역을 W×H로 잘라 모델 입력으로 바꿈 (BGR, 채널별 평균·표준편차)
function sample(im,x0,y0,ax,ay,bx,by,W,H,mean,std){
  const o=new Float32Array(3*W*H),{width:iw,height:ih,data:D}=im,N=W*H;
  // 줄여서 볼 때 계단이 생기지 않게 여러 점을 평균
  const n=Math.max(1,Math.min(4,Math.round(Math.max(Math.hypot(ax,ay)/W,Math.hypot(bx,by)/H))));
  for(let y=0;y<H;y++)for(let x=0;x<W;x++){let r=0,g=0,b=0;
    for(let j=0;j<n;j++)for(let i=0;i<n;i++){const u=(x+(i+.5)/n)/W,v=(y+(j+.5)/n)/H;
      const px=Math.max(0,Math.min(iw-1.001,x0+ax*u+bx*v-.5)),py=Math.max(0,Math.min(ih-1.001,y0+ay*u+by*v-.5));
      const X=px|0,Y=py|0,fx=px-X,fy=py-Y,k=(Y*iw+X)*4,k2=Y+1<ih?k+iw*4:k,q=X+1<iw?4:0;
      const a=(1-fx)*(1-fy),c=fx*(1-fy),d=(1-fx)*fy,e=fx*fy;
      r+=D[k]*a+D[k+q]*c+D[k2]*d+D[k2+q]*e;g+=D[k+1]*a+D[k+q+1]*c+D[k2+1]*d+D[k2+q+1]*e;b+=D[k+2]*a+D[k+q+2]*c+D[k2+2]*d+D[k2+q+2]*e}
    const m=255*n*n,p=y*W+x;o[p]=(b/m-mean[0])/std[0];o[p+N]=(g/m-mean[1])/std[1];o[p+2*N]=(r/m-mean[2])/std[2]}
  return o}

// 글자가 있는 덩어리마다 기울어진 네모를 구함
async function detect(im){
  const {width:w,height:h}=im,s=Math.min(1,1280/Math.max(w,h));
  const W=Math.max(32,Math.round(w*s/32)*32),H=Math.max(32,Math.round(h*s/32)*32);
  const x=new ort.Tensor('float32',sample(im,0,0,w,0,0,h,W,H,[.485,.456,.406],[.229,.224,.225]),[1,3,H,W]);
  const P=Object.values(await det.run({[det.inputNames[0]]:x}))[0].data;
  const seen=new Uint8Array(W*H),st=[],out=[];
  for(let i=0;i<W*H;i++){if(seen[i]||P[i]<.3)continue;seen[i]=1;st.push(i);const pts=[];let sum=0;
    while(st.length){const c=st.pop(),cx=c%W,cy=c/W|0;pts.push(c);sum+=P[c];
      for(let dy=-1;dy<=1;dy++)for(let dx=-1;dx<=1;dx++){const X=cx+dx,Y=cy+dy;if(X<0||Y<0||X>=W||Y>=H)continue;const n=Y*W+X;if(!seen[n]&&P[n]>=.3){seen[n]=1;st.push(n)}}}
    if(pts.length<12||sum/pts.length<.5)continue;
    // 가장 작은 네모가 되는 각도를 -45~45도에서 찾음
    let best=null;const edge=pts.filter(c=>{const a=c%W;return a===0||a===W-1||P[c-1]<.3||P[c+1]<.3});
    const tryA=t=>{const cs=Math.cos(t),sn=Math.sin(t);let a=1e9,b=-1e9,c=1e9,d=-1e9;
      for(const q of edge){const X=q%W+.5,Y=(q/W|0)+.5,u=X*cs+Y*sn,v=-X*sn+Y*cs;if(u<a)a=u;if(u>b)b=u;if(v<c)c=v;if(v>d)d=v}
      const A=(b-a+1)*(d-c+1);if(!best||A<best.A)best={A,t,a:a-.5,b:b+.5,c:c-.5,d:d+.5}};
    for(let k=-15;k<=15;k++)tryA(k*Math.PI/60);const t0=best.t;for(let k=-5;k<=5;k++)tryA(t0+k*Math.PI/360);
    const bw=best.b-best.a,bh=best.d-best.c,pad=bw*bh*1.6/(2*(bw+bh));
    if(Math.min(bw,bh)<3)continue;
    const cs=Math.cos(best.t),sn=Math.sin(best.t),a=best.a-pad,b=best.b+pad,c=best.c-pad,d=best.d+pad,fx=w/W,fy=h/H;
    const pt=(u,v)=>[(u*cs-v*sn)*fx,(u*sn+v*cs)*fy],p0=pt(a,c),p1=pt(b,c),p3=pt(a,d),p2=pt(b,d);
    out.push({p0,p1,p3,cx:(p0[0]+p2[0])/2,cy:(p0[1]+p2[1])/2,w:Math.hypot(p1[0]-p0[0],p1[1]-p0[1]),h:Math.hypot(p3[0]-p0[0],p3[1]-p0[1]),t:Math.atan2(p1[1]-p0[1],p1[0]-p0[0])})}
  return out}

async function read(im,q){
  if(q.h>q.w*1.8)return null;
  const W=Math.max(48,Math.min(2400,Math.round(48*q.w/q.h/8)*8));
  const x=new ort.Tensor('float32',sample(im,q.p0[0],q.p0[1],q.p1[0]-q.p0[0],q.p1[1]-q.p0[1],q.p3[0]-q.p0[0],q.p3[1]-q.p0[1],W,48,[.5,.5,.5],[.5,.5,.5]),[1,3,48,W]);
  const r=Object.values(await rec.run({[rec.inputNames[0]]:x}))[0],T=r.dims[1],C=r.dims[2],D=r.data;let s='',last=0,sc=0,n=0;
  for(let t=0;t<T;t++){let m=0,v=-1;for(let c=0,o=t*C;c<C;c++)if(D[o+c]>v){v=D[o+c];m=c}
    if(m&&m!==last){s+=dict[m];sc+=v;n++}last=m}
  s=s.normalize('NFC').trim();return s&&sc/n>.55?{...q,s}:null}

// 좌우로 나란한 글(레시피 두 개, 재료와 만드는 법)은 섞이지 않게 왼쪽부터 따로 읽음
const C_HEAD=/(^|\n)[^가-힣\n]*[가-힣 ]{0,14}재료/,C_STEP=/(^|\n)\W*(만드는|만들기|조리|요리\s*(순서|방법)|순서)/,C_ITEM=/[가-힣]{1,}[^\n\d]{0,6}\d[\d./ ]*\s*(g|ml|kg|개|큰술|작은술|스푼|컵|T|t|대|쪽|모|장|줌|알|봉|팩|캔|공기|마리|톨|단|통)/;
function columns(L){
  if(L.length<6)return null;
  const x0=Math.min(...L.map(q=>q.X-q.w/2)),x1=Math.max(...L.map(q=>q.X+q.w/2)),S=[...L].sort((a,b)=>a.Y-b.Y);let best=null;
  for(let i=12;i<=48;i++){const x=x0+(x1-x0)*i/60;let run=[];const runs=[run];
    for(const q of S){if(q.X-q.w/2+q.h*.3<x&&q.X+q.w/2-q.h*.3>x)runs.push(run=[]);else run.push(q)}
    for(const r of runs){const l=r.filter(q=>q.X<x),R=r.filter(q=>q.X>x),n=Math.min(l.length,R.length);if(n<3)continue;
      const gap=Math.min(...R.map(q=>q.X-q.w/2))-Math.max(...l.map(q=>q.X+q.w/2));const c=best?n-best.n||r.length-best.len||gap-best.gap:1;if(c>0)best={n,gap,len:r.length,l,r:R}}}
  if(!best)return null;
  const a=rowsText(best.l),b=rowsText(best.r),cnt=t=>t.split('\n').filter(s=>C_ITEM.test(s)).length;
  if(!(C_HEAD.test(a)&&(C_HEAD.test(b)||C_STEP.test(b))||cnt(a)>2&&cnt(b)>2))return null;
  const top=Math.min(...best.l.concat(best.r).map(q=>q.Y)),used=new Set(best.l.concat(best.r)),rest=L.filter(q=>!used.has(q));
  return [rest.filter(q=>q.Y<top),best.l,best.r,rest.filter(q=>q.Y>=top)]}

// 같은 높이에 있는 조각을 한 줄로 묶음. 칸이 나뉜 표는 탭으로 구분
function layout(L){
  if(!L.length)return '';
  const wide=L.filter(q=>q.w>q.h*2),ts=(wide.length?wide:L).map(q=>q.t).sort((a,b)=>a-b),t=ts[ts.length>>1],cs=Math.cos(t),sn=Math.sin(t);
  for(const q of L){q.X=q.cx*cs+q.cy*sn;q.Y=-q.cx*sn+q.cy*cs}
  return flow(L)}
function flow(L){if(!L.length)return '';const c=columns(L);return c?c.map(flow).filter(Boolean).join('\n'):rowsText(L)}
function rowsText(L){
  L.sort((a,b)=>a.Y-b.Y);const rows=[];
  for(const q of L){const r=rows[rows.length-1];if(r&&Math.abs(q.Y-r.Y)<.45*Math.min(q.h,r.h)){r.q.push(q);r.Y=r.q.reduce((a,b)=>a+b.Y,0)/r.q.length}else rows.push({Y:q.Y,h:q.h,q:[q]})}
  return rows.map(r=>{r.q.sort((a,b)=>a.X-b.X);return r.q.map((q,i)=>{if(!i)return q.s;const p=r.q[i-1],gap=(q.X-q.w/2)-(p.X+p.w/2);return (gap>q.h*.8?'\t':' ')+q.s}).join('')}).join('\n')}

// 스크롤 캡처처럼 아주 긴 이미지는 글자가 없는 줄에서 나눠 읽음
function split(im){
  const {width:w,height:h,data:D}=im,lim=Math.round(w*2.2);if(h<=lim*1.2)return [im];
  const out=[];let y=0;
  while(y<h){let e=h;if(h-y>lim*1.2){let bv=1e18;for(let c=y+lim;c>y+lim*.75;c--){let v=0;for(let x=4;x<w;x+=3){const k=(c*w+x)*4;v+=Math.abs(D[k]-D[k-12])+Math.abs(D[k+1]-D[k-11])}if(v<bv){bv=v;e=c}}}
    out.push({width:w,height:e-y,data:D.subarray(y*w*4,e*w*4)});y=e}
  return out}

async function recognize(im,onProg){
  const parts=split(im),txt=[];
  for(let i=0;i<parts.length;i++){const b=await detect(parts[i]),L=[];
    for(let j=0;j<b.length;j++){const r=await read(parts[i],b[j]);if(r)L.push(r);onProg((i+(j+1)/b.length)/parts.length)}
    txt.push(layout(L))}
  return txt.filter(Boolean).join('\n')}

if(typeof module==='undefined'){
  self.onmessage=async e=>{const {id,im}=e.data,base=new URL('.',self.location.href).href;const send=(k,p)=>self.postMessage({id,k,p});
    try{await load(base,p=>send('load',p));send('read',0);const text=await recognize(im,p=>send('read',p));self.postMessage({id,k:'done',text})}
    catch(x){self.postMessage({id,k:'error',msg:String(x&&x.message||x)})}};
}else module.exports={recognize,layout,init:async(o,d,r,t)=>{ort=o;det=await o.InferenceSession.create(d);rec=await o.InferenceSession.create(r);dict=['',...t.split('\n').slice(0,11945),' ']}};
