"use strict";

// The camera looks down slightly so that the equator has a visible front edge.
const rad = Math.PI / 180;
const pitch = 13 * rad;
const radius = 183;
const center = [282, 220];

function onShell(degrees, longitude) {
  const theta = degrees * rad;
  const phi = longitude * rad;
  const ring = radius * Math.sin(theta);
  return [
    center[0] + ring * Math.sin(phi),
    center[1] - radius * Math.cos(theta) * Math.cos(pitch) + ring * Math.cos(phi) * Math.sin(pitch)
  ];
}

// A task has its own goal axis. Longitude is a time coordinate, so the map
// preserves angles to that goal, without suggesting a common learned 3D basis.
function projectTrace(trace) {
  return trace.degrees.map((theta, step) =>
    onShell(theta, -60 + 116 * step / (trace.degrees.length - 1)));
}

function mountShell(svg, trace, example) {
  const ns = "http://www.w3.org/2000/svg";
  const id = svg.parentElement.id;
  const mini = id === "case-shell";
  function tag(name, attrs = {}, parent = svg) {
    const el = document.createElementNS(ns, name);
    for (const [k,v] of Object.entries(attrs)) el.setAttribute(k, v);
    parent.appendChild(el);
    return el;
  }
  function path(d, stroke, width, other = {}) {
    return tag("path", { d, stroke, "stroke-width": width, ...other });
  }
  function dot([cx,cy], r, fill, stroke="none", width=0) {
    return tag("circle", {cx, cy, r, fill, stroke, "stroke-width":width});
  }
  function label(word,x,y,anchor="start") {
    tag("text",{x,y, "text-anchor":anchor, class:"shell-label"}).textContent=word;
  }
  svg.replaceChildren();
  const goal=onShell(0,0);
  const points=trace ? projectTrace(trace) : null;
  const start=trace ? points[0] : onShell(90,-60);
  const grad = tag("linearGradient", { id:id+"-path", x1:"5%", y1:"91%", x2:"90%", y2:"4%" }, tag("defs"));
  for(const [offset, color] of [[0,"#0a3db9"],[.51,"#165bf0"],[.8,"#0089ad"],[1,"#008875"]]) {
    tag("stop", {offset,"stop-color":color},grad);
  }
  const ink = "url(#"+id+"-path)";
  const [cx,cy] = center;
  // Longitudes and latitudes on the reference sphere, with the rear half dashed.
  for (const phi of [-55, 0, 55]) {
    const arc = Array.from({length:91}, (_,i) => onShell(i*2, phi));
    path("M"+arc.join("L"), "#396fcd42", .9, {"stroke-dasharray":"3 5"});
  }
  for (const [theta,color] of [[120,"#6b92ce4a"],[90,"#467bed"],[60,"#16a498"]]) {
    const x = radius * Math.sin(theta * rad), y = x * Math.sin(pitch);
    const yc = cy - radius * Math.cos(theta*rad)*Math.cos(pitch);
    const origin = "M"+(cx-x)+" "+yc+"A"+x+" "+y+" 0 0 ";
    path(origin+"1 "+(cx+x)+" "+yc, color, 1.25, {opacity:.47,"stroke-dasharray":"4 5"});
    path(origin+"0 "+(cx+x)+" "+yc, color, theta===90?1.9:1.35,{opacity:.78});
  }

  let line;
  let marks;
  if (trace) {
    line = "M" + points.map(pair=>pair.join(",")).join("L");
    marks = example.paperFrames.slice(1).map(t => points[t]);
    svg.setAttribute("aria-label", example.title+" validation observations and recorded trajectory. The angle to the goal changes from "+
      trace.degrees[0].toFixed(1)+" to "+trace.degrees.at(-1).toFixed(1)+" degrees.");
  } else {
    // Schematic of one five-depth search. Dashed lines are illustrative
    // alternatives and never appear on a recorded trajectory.
    const branches = [
      [start,"Q143 194 179 184 Q198 174 215 141",[[179,184],[215,141]]],
      [start,"Q156 290 197 302 Q233 320 277 299",[[197,302],[277,299]]],
      [start,"Q167 216 196 221",[[196,221]]],
      [[197,255],"Q249 277 304 255 Q360 233 386 214",[[304,255],[386,214]]],
      [[260,234],"Q238 187 257 166 Q271 142 256 112",[[257,166],[256,112]]],
      [[319,183],"Q360 181 387 150 Q405 129 389 104",[[387,150],[389,104]]],
      [[320,110],"Q335 93 340 75",[[340,75]]]
    ];
    for (const [i,[p,commands,nodes]] of branches.entries()) {
      const color = i < 5 ? "#5382df" : "#159b90";
      const d = "M"+p+" "+commands;
      path(d,"#ffffffb8",4.5);
      path(d,color,1.85,{"stroke-dasharray":"4 5",opacity:.93});
      for(const q of nodes) dot(q,4.25,"#fff",color,1.7);
    }
    marks = [[197,255],[260,234],[319,183],[320,110]];
    line = "M"+start+" C149 231 166 257 197 255 S233 246 260 234 "+
      "C285 223 311 215 319 183 S310 137 320 110 C333 77 295 72 "+goal;
    svg.setAttribute("aria-label","Illustrative search over measured goal angles from the four validation sets. LeShell expands candidates from the equator toward the goal at the north pole.");
  }
  path(line,"#ffffffed",mini?11:9);
  path(line,ink,mini?5.5:4.6);
  for (const [i,p] of marks.entries()) {
    const color = p[1]<153?"#008d95":p[1]<210?"#0879ce":"#1550d6";
    if (trace && i===marks.length-1) dot(p,5.1,color,"white",2.1);
    else dot(p,trace?4.9:5.6,"white",color,mini?4:3.1);
  }

  const [sx,sy]=start;
  const [gx,gy]=goal;
  if (!mini) {
    path("M"+(sx-8)+" "+(sy+6)+" l-28 24 h-40","#264678a8",1.25);
    label("Start",sx-80,sy+54);
    path("M"+(gx+14)+" "+gy+" l27 -16 h40","#264678a8",1.25);
    label("Goal",gx+91,gy-10);
  }
  dot(start,16,"#234bbc1e");
  dot(start,8.3,"#101e49","white",3);
  const starScale = trace ? .82 : 1;
  dot(goal,18*starScale,"#fff5dbc9");
  const rays = Array.from({length:10},(_,i)=>{
    const a=(i*36-90)*rad, r=(i%2 ? 6.8 : 15.5)*starScale;
    return [gx+Math.cos(a)*r, gy+Math.sin(a)*r];
  });
  path("M"+rays.join("L")+"Z","white",3.6,{fill:"#f49a16"});
  if (!trace) return null;
  const cursor = tag("g", {class:"shell-position"});
  for (const [r,fill,stroke,width] of [[17,"#0a3baa2b","none",0],[9,"#111f43","#fff",3],[3.4,"#fff","none",0]]) {
    tag("circle",{r,fill,stroke,"stroke-width":width},cursor);
  }
  return step=>{
    const p=points[step];
    const close=Math.hypot(p[0]-gx,p[1]-gy)<23;
    cursor.setAttribute("transform","translate("+p+") scale("+(close ? .65 : 1)+")");
  };
}

function createShellView(examples, traces, open, refresh) {
  const hero=document.querySelector("#hero-shell");
  const strip=document.querySelector(".shell-strip");
  const readout=document.querySelector("#shell-readout");
  const expand=document.querySelector("#shell-open");
  const status=readout.querySelector("output");
  const cover = hero.querySelector("img").src;
  const lineKey = document.querySelector("#line-key");
  const cloudKey = document.querySelector("#cloud-key");
  const clouds = {
    tworoom: {src:"assets/shells/tworoom.webp", count:73423},
    pusht: {src:"assets/shells/pusht.webp", count:187073},
    reacher: {src:"assets/shells/reacher.webp", count:160800},
    cube: {src:"assets/shells/cube.webp", count:160800}
  };
  const total = Object.values(clouds).reduce((n, item)=>n+item.count,0);
  document.querySelector("#case-shell img").src=cover;
  for(const cloud of Object.values(clouds)) {
    const preload = new Image();
    preload.fetchPriority="low";
    preload.src=cloud.src;
    cloud.image=preload;
  }
  const angle=document.querySelector("#angle-now");
  const distance=document.querySelector("#distance-now");
  const figures = [hero.querySelector("svg"),document.querySelector("#case-shell svg")];
  const charts=figures.map(svg=>({svg, index:null, move:null}));
  let selected=-1;
  let onScreen=false;
  function select(i) {
    selected=i;
    const cloud=i<0 ? null : clouds[examples[i].id];
    lineKey.textContent=cloud ? "Recorded rollout" : "Search schematic";
    cloudKey.textContent=(cloud ? cloud.count : total).toLocaleString("en-US")+" validation frames";
    cloudKey.title=cloud ? "Each dot shows the angle of one validation observation to this goal." :
      "All four tasks. Each angle is measured against the corresponding rollout goal.";
    for (const button of strip.children)
      button.setAttribute("aria-pressed",String(Number(button.dataset.trace)===i));
    expand.hidden=readout.hidden=i===-1;
    if(i!==-1) expand.setAttribute("aria-label","Inspect "+examples[i].title+" rollout and its latent trajectory");
  }
  for(const [i,record] of examples.entries()) {
    const button=document.createElement("button");
    button.type="button";
    button.textContent=record.title;
    button.dataset.trace=i;
    button.setAttribute("aria-pressed","false");
    strip.appendChild(button);
  }
  select(-1);
  for(const button of strip.children) button.onclick=()=>{
    select(Number(button.dataset.trace));
    refresh();
  };
  expand.onclick=()=>open(selected);
  new IntersectionObserver(([entry])=>{
    onScreen=entry.isIntersecting;
    refresh();
  }).observe(hero);
  function paint(state, frameAt) {
    const detail=state.active>=0;
    const index=detail?state.active:selected;
    const chart=charts[Number(detail)];
    const record=examples[index];
    const trace=record && traces[record.id];
    if(chart.index!==index){
      chart.index=index;
      const image=chart.svg.parentElement.querySelector("img");
      const src=record ? clouds[record.id].image.src : cover;
      if(image.src!==src) {
        image.style.opacity="0";
        image.src=src;
        image.decode().then(()=>{
          if(chart.index===index) image.style.opacity="1";
        }).catch(()=>{
          if(chart.index===index && image.complete && image.naturalWidth) image.style.opacity="1";
        });
      }
      chart.move=mountShell(chart.svg, trace, record);
    }
    if(!trace) return;
    const step=frameAt(record,state.tick);
    chart.move(step);
    const degrees=trace.degrees[step].toFixed(1)+"°";
    if(detail) {
      angle.textContent="Goal angle "+degrees;
      distance.textContent="ℓ₂ "+trace.distance[step].toFixed(2);
    } else status.textContent="Step "+step+" · "+degrees;
  }
  return {select,paint,visible:()=>selected!==-1 && onScreen};
}
