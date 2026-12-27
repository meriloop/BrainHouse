"use strict";
const $ = id => document.getElementById(id);
const positions = [[220,138],[110,70],[218,34],[333,76],[104,206],[223,246],[338,203]];
let frames = [], cursor = 0, selected = 1, controller, timer;
const labels = {task:"Task", recall:"Recall", propose:"Proposal", critique:"Review",
                revise:"Revision", synthesize:"Decision", saved:"Saved"};

function svg(tag, attrs, parent = $("graph")) {
  const el = document.createElementNS("http://www.w3.org/2000/svg",tag);
  for (const [key,value] of Object.entries(attrs)) el.setAttribute(key,value);
  parent.append(el);
  return el;
}

function draw() {
  $("graph").replaceChildren();
  const name = $("agent").value;
  const history = frames.slice(0,cursor);
  const snapshot = history.findLast(e => e.memory)?.memory[name];
  if (!snapshot) return;
  const hits = history.findLast(e => e.stage === "recall" && e.agent === name)?.hits || [];
  const {nodes,edges} = snapshot;
  if (!nodes.some(n => n.id === selected)) selected = 1;
  for (const edge of edges) {
    const [x1,y1] = positions[edge.src-1], [x2,y2] = positions[edge.dst-1];
    svg("line",{x1,y1,x2,y2,"stroke-width":edge.confidence*3,
                "stroke-dasharray":edge.shadow ? "5 5" : "none"});
  }
  for (const node of nodes) {
    const [x,y] = positions[node.id-1];
    const hit = hits.find(h => h.id === node.id);
    const chosen = node.id === selected;
    const g = svg("g",{role:"button",tabindex:0,"aria-label":node.text,
                       class:(chosen?"chosen ":"")+(hit?"hit":"")});
    const choose = () => { selected=node.id; draw(); };
    g.onclick = choose;
    g.onkeydown = e => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault(); choose(); $("graph").querySelector(".chosen").focus();
      }
    };
    svg("circle",{cx:x,cy:y,r:node.energy*20+4},g);
    svg("text",{x,y:y+5},g).textContent = node.kind === "episode" ? "END" : "#"+node.id;
    if (chosen) {
      const links = edges.filter(e => e.src === selected || e.dst === selected)
        .map(e => "#"+(e.src === selected ? e.dst : e.src)+" ("+e.confidence+")");
      const title = document.createElement("small");
      title.textContent = (frames[0].sources[name][selected] || "Council episode") +
        " · Energy "+node.energy.toFixed(2)+(hit?" · Score "+hit.score:"");
      const text = node.kind === "episode" ? JSON.parse(node.text).synthesis : node.text;
      $("details").replaceChildren(title,document.createElement("br"),text,
        document.createElement("br"),links.length ? "Links to "+links.join(", ") : "No similarity links");
    }
  }
}

function render(n) {
  cursor=n;
  $("count").textContent=n+" / "+frames.length;
  $("seek").max=Math.max(1,frames.length);
  $("seek").value=n;
  const feed=$("feed");
  while(feed.childElementCount>n) feed.lastChild.remove();
  for(const e of frames.slice(feed.childElementCount,n)) {
    const row=document.createElement("div"), title=document.createElement("small");
    row.className="entry";
    title.textContent=[labels[e.stage],e.agent,e.target && "→ "+e.target].filter(Boolean).join("  ").toUpperCase();
    const text=e.stage==="recall" ? "Retrieved "+e.hits.map(h=>"#"+h.id).join(", ") :
      e.stage==="saved" ? "Episode stored in each agent’s memory." : e.text.replace(/ cap=\d+$/, "");
    row.append(title,document.createElement("br"),text);
    feed.append(row);
  }
  feed.scrollTop=feed.scrollHeight;
  draw();
}

function state(message,busy=false) {
  $("status").textContent=message;
  for(const id of ["run","support","servers"]) $(id).disabled=busy;
  $("stop").disabled=!busy;
  for(const id of ["seek","replay","save"]) $(id).disabled=busy || !frames.length;
}

$("controls").onsubmit=async e=>{
  e.preventDefault();
  frames=[]; selected=1;
  $("feed").replaceChildren(); $("details").textContent="";
  render(0); state("Running",true);
  controller=new AbortController();
  try {
    const response=await fetch("/run",{method:"POST",signal:controller.signal,
      headers:{"Content-Type":"application/json"},
      body:JSON.stringify({support:+$("support").value,servers:+$("servers").value})});
    if(!response.ok) return state(response.status===409?"Busy · retry shortly":"Request failed");
    const reader=response.body.pipeThrough(new TextDecoderStream()).getReader();
    let rest="";
    while(true) {
      const {done,value}=await reader.read();
      if(done) break;
      const lines=(rest+value).split("\n");
      rest=lines.pop();
      for(const line of lines) {
        const frame=JSON.parse(line);
        if(frame.stage==="error" || frame.seq!==frames.length+1) throw Error();
        frames.push(frame);
        render(frames.length);
      }
    }
    state(frames.at(-1)?.stage==="saved"?"Complete":"Incomplete");
  } catch(err) { state(err.name==="AbortError"?"Stopped":"Stream interrupted"); }
  finally { controller=null; }
};
$("stop").onclick=()=>{
  if(controller) controller.abort();
  else {clearInterval(timer); state("Paused");}
};
$("seek").oninput=()=>{render(+$("seek").value);state("Review");};
$("replay").onclick=()=>{
  state("Replay",true); render(0);
  timer=setInterval(()=>{
    render(cursor+1);
    if(cursor===frames.length) {clearInterval(timer);state("Replay ended");}
  },850);
};
$("agent").onchange=()=>{selected=1;draw();};
$("theme").onclick=()=>{
  const light=document.documentElement.classList.toggle("light");
  $("theme").textContent=light?"Dark mode":"Light mode";
};
$("save").onclick=()=>{
  const link=document.createElement("a");
  link.href=URL.createObjectURL(new Blob([JSON.stringify(frames,null,2)],{type:"application/json"}));
  link.download="brainhouse-pilot.json"; link.click();
  setTimeout(()=>URL.revokeObjectURL(link.href),1000);
};
