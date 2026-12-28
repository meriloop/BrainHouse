"use strict";
const $ = id => document.getElementById(id);
const mode = document.documentElement.dataset.mode;
const runPath = mode === "offline" ? "/run" : "/run/"+mode;
if (mode !== "offline") {
  const cloud = mode === "cloud";
  $("mode").textContent = cloud ? "Server · Cloud model" : "Server · Local model";
  $("run").textContent = cloud ? "Run in cloud" : "Run local model";
  $("model-note").hidden = false;
  $("model-note").textContent = (cloud ?
    "Seven requests send synthetic pilot data to the configured cloud provider. Fees may apply. " :
    "Seven requests use the local model. ") +
    "The model chooses the numbers. Wording uses templates. Stop prevents subsequent requests.";
}
const positions = [[220,133],[87,65],[220,32],[352,65],[87,198],[220,226],[352,198]];
let frames = [], cursor = 0, selected = 1, controller, timer;
const labels = {task:"Task", recall:"Recall", propose:"Proposal", critique:"Review",
                revise:"Revision", synthesize:"Decision", saved:"Saved"};

function svg(tag, attrs, parent = $("graph")) {
  const el = document.createElementNS("http://www.w3.org/2000/svg",tag);
  for (const [key,value] of Object.entries(attrs)) el.setAttribute(key,value);
  parent.append(el);
  return el;
}

function sourceButton(agent, id, label = "#"+id) {
  const button = document.createElement("button");
  button.textContent = label;
  const source = frames[0].sources[agent][id];
  button.setAttribute("aria-label", source ? label+" · "+agent+" · "+source : label+" · Council episode");
  button.onclick = () => {
    $("agent").value = agent;
    selected = id;
    draw();
    $("graph").querySelector(".chosen").focus({preventScroll:true});
    $("details").scrollIntoView({block:"nearest"});
  };
  return button;
}

function draw(animate = false) {
  const focused = document.activeElement.closest("#graph g")?.dataset.id;
  const linked = document.activeElement.closest("#details button")?.dataset.neighbor;
  $("graph").replaceChildren();
  const name = $("agent").value;
  const history = frames.slice(0,cursor);
  const snapshot = history.findLast(e => e.memory)?.memory[name];
  if (!snapshot) {
    $("details").textContent = "Run a council or open a saved pilot.";
    return;
  }
  const recall = history.findLast(e => e.stage === "recall" && e.agent === name);
  const hits = recall?.hits || [];
  const saved = history.at(-1).stage === "saved" ? history.at(-1).episodes : null;
  const {nodes,edges} = snapshot;
  $("graph").setAttribute("aria-label",name+" memory graph");
  const recalledNow = animate && history.at(-1).stage==="recall" && history.at(-1).agent===name;
  $("graph").classList.toggle("recalled",recalledNow);
  if (!nodes.some(n => n.id === selected)) selected = 1;
  const adjacentLines = new Map();
  for (const edge of edges) {
    const [x1,y1] = positions[edge.src-1], [x2,y2] = positions[edge.dst-1];
    const adjacent = edge.src===selected || edge.dst===selected;
    const line = svg("line",{x1,y1,x2,y2,class:adjacent?"adjacent":"", "stroke-width":edge.confidence*3,
                "stroke-dasharray":edge.shadow ? "5 5" : "none"});
    if (adjacent) adjacentLines.set(edge.src === selected ? edge.dst : edge.src,line);
  }
  if (nodes.find(node => node.id===selected)?.kind==="episode") {
    const [x1,y1] = positions[selected-1];
    for (const hit of hits) {
      const [x2,y2] = positions[hit.id-1];
      svg("line",{x1,y1,x2,y2,class:"trace","stroke-dasharray":"2 5"});
    }
  }
  const captions = ["Capacity", "Budget", "Verified", name==="support" ? "Roster" : "Test",
                    "Reserve", "Excluded", "Decision"];
  for (const node of nodes) {
    const [x,y] = positions[node.id-1];
    const hit = hits.find(h => h.id === node.id);
    const chosen = node.id === selected;
    const caption = captions[node.id-1];
    const label = node.kind==="episode" ? "Decision · Council episode" :
      "#"+node.id+" "+caption+" · "+node.text+(hit?" · Recalled":"");
    const g = svg("g",{"data-id":node.id,role:"button",tabindex:0,"aria-pressed":chosen,
                       "aria-label":label,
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
    svg("text",{x,y:y+43,class:"caption"},g).textContent = caption;
    if (chosen) {
      g.setAttribute("aria-describedby","details");
      const title = document.createElement("small");
      const source = frames[0].sources[name][selected] || "Council episode";
      const energy = node.energy.toFixed(2);
      if (hit) {
        const initial = frames[0].memory[name].nodes.find(n => n.id === selected);
        title.textContent = source+" · Energy "+initial.energy.toFixed(2)+" → "+energy;
        title.append(document.createElement("br"),
          "Recalled "+(hits.indexOf(hit)+1)+" of "+hits.length+" · Score\u00a0"+hit.score);
      } else {
        title.textContent = source+" · Energy "+energy+
          (recall && node.kind === "fact" ? " · Not recalled" : "");
      }
      const episode = node.kind === "episode" ? JSON.parse(node.text) : null;
      $("details").replaceChildren(title,document.createElement("br"),episode?.synthesis ?? node.text);
      if (episode) {
        const savedLine = (label, message) => {
          const line = document.createElement("div"), heading = document.createElement("b");
          heading.textContent = label+" · ";
          line.append(heading,message.replace(/ cap=\d+$/, ""));
          $("details").append(line);
        };
        for (const review of episode.critiques_received) {
          const split = review.indexOf(": ");
          const peer = review.slice(0,split);
          savedLine("Review from "+(peer === "support" ? "Support" : "Servers"),review.slice(split+2));
        }
        savedLine((name === "support" ? "Support" : "Servers")+" revision",episode.my_final);
        const trace = document.createElement("div");
        trace.setAttribute("role","group");
        trace.setAttribute("aria-label","Recalled records in rank order");
        trace.append("Dotted · recalled before proposal: ");
        for (const source of hits) {
          trace.append(sourceButton(name,source.id));
        }
        $("details").append(trace);
        if (saved) {
          const peer = name === "support" ? "servers" : "support";
          const label = peer === "servers" ? "Compare Servers copy" : "Compare Support copy";
          $("details").append(sourceButton(peer,saved[peer],label));
        }
      } else {
        const links = edges.filter(e => e.src === selected || e.dst === selected)
          .sort((a,b) => b.confidence - a.confidence);
        const related = document.createElement("div");
        related.className = "similarity";
        related.append(links.length ? "Similarity" : "No similarity links");
        for (const edge of links) {
          const id = edge.src === selected ? edge.dst : edge.src;
          const score = edge.confidence.toFixed(3);
          const button = sourceButton(name,id,"#"+id+" · "+score);
          button.dataset.neighbor = id;
          button.classList.toggle("tentative",edge.shadow);
          const hint = "#"+id+" "+captions[id-1]+" · "+
            (edge.shadow ? "Tentative similarity " : "Similarity ")+score;
          button.title = hint;
          button.setAttribute("aria-label",hint);
          const highlight = () => {
            const active = button.matches(":hover, :focus-visible");
            adjacentLines.get(id).classList.toggle("preview",active);
            $("graph").querySelector(`[data-id="${id}"]`)?.classList.toggle("preview",active);
          };
          button.onmouseenter = button.onmouseleave = button.onfocus = button.onblur = highlight;
          related.append(button);
        }
        $("details").append(related);
        if (hit && saved) {
          const team = name === "support" ? "Support" : "Servers";
          $("details").append(sourceButton(name,saved[name],"View "+team+" decision"));
        }
      }
    }
  }
  if (focused) $("graph").querySelector(`[data-id="${focused}"]`)?.focus({preventScroll:true});
  if (linked) $("details").querySelector(`[data-neighbor="${linked}"]`)?.focus({preventScroll:true});
}

function eventCount(event) {
  const value = event?.text.match(/cap=(\d+)$/)?.[1] ?? event?.text.match(/\d+/)?.[0];
  return value === undefined ? null : Number(value);
}

function compareEvidence(history) {
  const panel = $("checks");
  const limits = history[0].limits;
  let exceeded = false, shown = 0;
  for (const event of history) {
    if (!["propose","critique","revise"].includes(event.stage)) continue;
    const {agent, stage, seq} = event;
    const value = eventCount(event);
    const delta = value - limits[agent];
    // A lower initial offer is feasible. A lower revision can reflect peer review.
    if (stage === "propose" && delta === 0) continue;
    if (stage !== "propose" && (delta <= 0 || exceeded)) continue;
    const firstExcess = delta > 0 && !exceeded;
    if (firstExcess) exceeded = true;
    // A timeline only grows or shrinks by a suffix. Keep focused buttons in place.
    shown++;
    if (panel.childElementCount >= shown) continue;
    const team = agent === "support" ? "Support" : "Servers";
    const label = (firstExcess ? "First excess · " : "")+
      "Step "+seq+" · "+team+" "+labels[stage].toLowerCase()+" · "+value+
      " vs "+limits[agent]+" ("+Math.abs(delta)+(delta > 0 ? " over" : " below")+")";
    const button = sourceButton(agent, 1, label);
    button.title = "Show the reply and "+team+" measurement";
    button.classList.toggle("excess", firstExcess);
    button.addEventListener("click", () => {
      const feed = $("feed"), row = feed.children[seq-1];
      feed.scrollTop += row.getBoundingClientRect().top - feed.getBoundingClientRect().top;
      feed.querySelector(".inspected")?.classList.remove("inspected");
      row.classList.add("inspected");
    });
    panel.append(button);
  }
  while (panel.childElementCount > shown) panel.lastChild.remove();
}

function comparePositions(history) {
  $("positions").hidden = !history.length;
  if (!history.length) return;
  compareEvidence(history);
  const count = (stage, agent) => eventCount(history.find(e => e.stage===stage && e.agent===agent));
  const teams = ["support","servers"];
  const proposals = teams.map(team => count("propose",team));
  const revisions = teams.map(team => count("revise",team));
  teams.forEach((team,i) => {
    const first = proposals[i] ?? "—";
    $(team+"-vote").textContent = revisions[i] === null ? first : first+" → "+revisions[i];
  });
  const decision = count("synthesize");
  $("decision").textContent = decision ?? "—";
  const diff = $("difference");
  const [a,b] = proposals;
  const [x,y] = revisions;
  const limit = Math.min(history[0].limits.support,history[0].limits.servers);
  const capacity = $("capacity");
  capacity.classList.toggle("warning",decision !== null && decision > limit);
  capacity.textContent = decision === null || decision === limit ? "" :
    decision > limit ? "Exceeds measured capacity by "+(decision-limit)+"." :
    (limit-decision)+" unused.";
  const check = $("revision-check");
  let comparison = "";
  if (x !== null && y !== null) {
    const delta = Math.abs(a-b);
    const before = Math.min(a,b), after = Math.min(x,y);
    if (before !== after || after !== limit) {
      const distance = after === limit ? "at" :
        Math.abs(after-limit)+(after > limit ? " over" : " below");
      comparison = "Gap "+delta+" → "+Math.abs(x-y)+
        " · Lower count "+before+" → "+after+" ("+distance+" the limit of "+limit+").";
    }
    if (x === y) {
      diff.textContent = decision !== null && decision !== x ?
        "Agents agreed on "+x+". The decision differs by "+Math.abs(decision-x)+"." :
        x !== limit ? "Both agents agreed on "+x+"." :
        delta ? "Initial gap of "+delta+" resolved in review." : "Both agents agree.";
    } else {
      diff.textContent = "Revised positions differ by "+Math.abs(x-y)+".";
      if (decision !== null) {
        const match = decision === x ? "Support" : decision === y ? "Servers" : "neither agent";
        diff.textContent += " Decision matches "+match+".";
      }
    }
  } else if (a !== null && b !== null) {
    diff.textContent = a===b ? "Initial proposals agree." : "Initial gap of "+Math.abs(a-b)+" invitations.";
  } else {
    diff.textContent = "Waiting for independent proposals…";
  }
  check.classList.toggle("warning",x !== null && y !== null && Math.min(x,y) > limit);
  if (check.textContent !== comparison) check.textContent = comparison;
}

function render(n) {
  cursor=n;
  comparePositions(frames.slice(0,n));
  $("count").textContent=n+" / "+frames.length;
  $("seek").max=Math.max(1,frames.length);
  $("seek").value=n;
  const current = frames[n-1];
  $("seek").setAttribute("aria-valuetext",
    [n+" of "+frames.length, labels[current.stage], current.agent].filter(Boolean).join(" · "));
  $("guide").hidden = n > 0;
  const feed=$("feed");
  while(feed.childElementCount>n) feed.lastChild.remove();
  for(const e of frames.slice(feed.childElementCount,n)) {
    const row=document.createElement("div"), title=document.createElement("small");
    row.className="entry";
    title.textContent=[labels[e.stage],e.agent,e.target && "→ "+e.target].filter(Boolean).join("  ").toUpperCase();
    row.append(title,document.createElement("br"));
    if (e.stage==="recall") {
      row.append("Retrieved ", ...e.hits.map(hit => sourceButton(e.agent,hit.id)));
    } else if (frames[0].mode !== "offline" &&
               ["propose","critique","revise","synthesize"].includes(e.stage)) {
      const [before, number, after] = e.text.split(/(\d+)/);
      const count = document.createElement("b");
      count.className = "model-count";
      count.textContent = number;
      row.append(before, count, after);
    } else {
      row.append(e.stage==="saved" ? "Both agents recorded the decision in temporary memory. Export JSON to keep it." :
        e.text.replace(/ cap=\d+$/, ""));
    }
    if (e.stage==="synthesize") {
      // In pilot schema 1, each agent's first node is its measured capacity.
      const limits = frames[0].limits;
      row.append(document.createElement("br"), "Measured limits ",
        sourceButton("support",1,"Support "+limits.support),
        sourceButton("servers",1,"Servers "+limits.servers));
      if (frames[0].mode !== "offline") {
        row.append(document.createElement("br"), e.arbiter_measurements ?
          "Both limits included in the arbiter request." : "Arbiter inputs not recorded.");
      }
    }
    if (e.stage==="saved") {
      row.append(document.createElement("br"),
        sourceButton("support",e.episodes.support,"Support copy"),
        sourceButton("servers",e.episodes.servers,"Servers copy"));
    }
    feed.append(row);
  }
  if(!feed.contains(document.activeElement) && follow) {
    feed.scrollTop=feed.scrollHeight;
  }
  draw(true);
}

// Keep the newest stage in view across layout changes unless reading earlier entries.
let follow = true;
$("feed").onscroll = () => {
  const feed = $("feed");
  follow = feed.scrollHeight - feed.clientHeight - feed.scrollTop < 3;
};
new ResizeObserver(() => {
  if (follow && !$("feed").contains(document.activeElement)) $("feed").scrollTop = $("feed").scrollHeight;
}).observe($("feed"));

function startTimeline(events, origin = "session") {
  const {mode:source, limits} = events[0];
  const label = {offline:"Offline rules", local:"Local model", cloud:"Cloud model"}[source];
  $("origin").textContent = origin==="example" ? "Example · Recorded local model" : origin==="file" ?
    "JSON · "+label+(source==="offline" ? "" : " · Unverified origin") :
    "This session · "+label;
  const wording = $("wording");
  wording.hidden = source==="offline";
  wording.textContent = wording.hidden ? "" :
    (origin==="session" ? "The model supplies" : "The recording supplies")+
    " the bold counts. Studio writes the sentences.";
  $("limits").textContent = "Support "+limits.support+" · Servers "+limits.servers;
  frames = events;
  if (origin==="file") restoreLimits();
  else updateDraft();
  selected = 1;
  follow = true;
  $("feed").replaceChildren();
  $("checks").replaceChildren();
}

function updateDraft() {
  const limits = frames[0]?.limits;
  const changed = limits && ["support","servers"].some(id => $(id).valueAsNumber !== limits[id]);
  $("draft").hidden = !changed;
  const note = changed ? "Inputs changed. Graph and export still use Support\u00a0"+
    limits.support+" · Servers\u00a0"+limits.servers+"." : "";
  if ($("draft-note").textContent !== note) $("draft-note").textContent = note;
}

function restoreLimits() {
  const {support, servers} = frames[0].limits;
  $("support").value = support;
  $("servers").value = servers;
  updateDraft();
}

$("controls").oninput = updateDraft;
$("restore").onclick = () => {
  restoreLimits();
  $("support").focus();
};

let returnFocus;
function state(message,busy=false) {
  const active = document.activeElement;
  const replaying = message==="Replay";
  if (message==="Loading example") returnFocus = $("example");
  else if (message==="Connecting" || message==="Checking" || replaying) {
    returnFocus = replaying ? $("replay") : message==="Checking" ? $("open") : $("run");
  }
  $("status").textContent=message;
  const last = frames.at(-1)?.stage;
  $("partial").hidden = !last || last === "saved" || message === "Running";
  $("partial").textContent = last === "synthesize" ?
    " · Partial · Save unconfirmed" : " · Partial";
  for(const id of ["run","support","servers","open","file","restore","example"]) $(id).disabled=busy;
  $("stop").disabled=!busy;
  $("stop").textContent=replaying ? "Pause" : "Stop";
  $("replay").textContent=replaying ? "Pause" : !busy && cursor<frames.length ? "Resume" : "Replay";
  $("replay").disabled=(busy && !replaying) || !frames.length;
  for(const id of ["seek","save"]) $(id).disabled=busy || !frames.length;
  if ((message==="Connecting" || message==="Loading example") && $("controls").contains(active)) $("stop").focus();
  if (!busy && active===$("stop")) returnFocus.focus();
}

$("controls").onsubmit=async e=>{
  e.preventDefault();
  const limits={support:+$("support").value,servers:+$("servers").value};
  const headers={"Content-Type":"application/json"};
  if (mode==="cloud") {
    const summary="Support "+limits.support+" · Servers "+limits.servers;
    if (!confirm("Start a new cloud run?\n\n"+summary+
      "\nThe provider receives synthetic pilot records and public counts. "+
      "Up to seven requests may incur charges.")) return;
    headers["X-BrainHouse-Cloud"]="confirmed";
  }
  $("notice").textContent="";
  state("Connecting",true);
  controller=new AbortController();
  try {
    const response=await fetch(runPath,{method:"POST",signal:controller.signal,
      headers,body:JSON.stringify(limits)});
    if(!response.ok) return state(response.status===409?"Busy · retry shortly":"Request failed");
    const reader=response.body.pipeThrough(new TextDecoderStream()).getReader();
    let rest="", started=false;
    while(true) {
      const {done,value}=await reader.read();
      if(done) break;
      const lines=(rest+value).split("\n");
      rest=lines.pop();
      for(const line of lines) {
        const frame=JSON.parse(line);
        if(frame.code==="cleanup") {
          $("notice").textContent="The save was verified, but temporary files may remain. Export JSON keeps the full timeline.";
          return state("Cleanup warning");
        }
        const warning = frame.cleanup_failed === true ? " Temporary files may remain." : "";
        if(frame.code==="storage") {
          $("notice").textContent="Temporary memory failed."+
            (started ? " Export JSON keeps the events received so far." : " No new timeline was created.")+warning;
          return state("Storage error");
        }
        if(frame.code==="measurement") {
          $("notice").textContent="The proposal needs one measured limit. Export JSON keeps the events received so far."+warning;
          return state("Missing or ambiguous limit");
        }
        if(frame.code==="sources") {
          $("notice").textContent="The sources or saved decision could not be verified. "+
            (started ? "Export JSON keeps the events received so far." :
              frames.length ? "No new timeline was created. Export JSON keeps the previous timeline." :
                "No new timeline was created.")+warning;
          return state("Source mismatch");
        }
        if(frame.code==="provider") {
          const reason = frame.reason==="invalid" ? "Model returned an invalid count." :
            frame.reason==="rejected" ? "Provider rejected the request." : "Model unavailable.";
          const stage = labels[frame.operation] || "Model";
          $("notice").textContent=stage+" · "+reason+
            (started ? " Export JSON saves the events received before the error." : "")+warning;
          return state("Model error");
        }
        if(!started) {
          if(frame.seq!==1 || frame.stage!=="task" || frame.mode!==mode) throw Error();
          startTimeline([frame]);
          started=true;
          state("Running",true);
        } else {
          if(frame.stage==="error" || frame.seq!==frames.length+1) throw Error();
          frames.push(frame);
        }
        render(frames.length);
      }
    }
    if (!started) throw Error();
    if (mode !== "offline") $("notice").textContent="Export captures the public counts. Replay never calls the model.";
    state(frames.at(-1)?.stage==="saved"?"Complete":"Incomplete");
  } catch(err) { state(err.name==="AbortError"?"Stopped":"Stream interrupted"); }
  finally { controller=null; }
};
function endReplay(message) {
  clearInterval(timer);
  timer = null;
  state(message);
}
$("stop").onclick=()=>{
  if(controller) controller.abort();
  else endReplay("Paused");
};
$("seek").oninput=()=>{
  follow=true;
  render(+$("seek").value);
  state("Review");
};
function playTimeline(restart = cursor===frames.length) {
  if(restart) {
    follow=true;
    render(1);
  }
  state("Replay",true);
  if(frames.length===1) return state("Replay ended");
  timer=setInterval(()=>{
    render(cursor+1);
    if(cursor===frames.length) endReplay("Replay ended");
  },850);
}
$("replay").onclick=()=>timer ? endReplay("Paused") : playTimeline();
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

// Compare against the bounded, regenerated structure. Never render untrusted JSON.
function matches(candidate, expected) {
  if (expected === null || typeof expected !== "object") return candidate === expected;
  if (!candidate || typeof candidate !== "object" ||
      Array.isArray(candidate) !== Array.isArray(expected)) return false;
  const keys = Object.keys(expected);
  return Object.keys(candidate).length === keys.length &&
    keys.every(k => Object.hasOwn(candidate,k) && matches(candidate[k],expected[k]));
}

class RecordingNumberError extends Error {}
// Schema 1 stores energy to four decimal places and scores to three.
// Inspect the original token before accepting JSON.parse's rounded result.
function checkRecordingNumber(token) {
  const [mantissa, exponent = "0"] = token.split(/[eE]/);
  const fraction = mantissa.split(".")[1] || "";
  const digits = mantissa.replace("-", "").replace(".", "");
  let end = digits.length;
  while (end && digits[end - 1] === "0") end--;
  if (!end) return;
  const places = fraction.length - Number(exponent) - (digits.length - end);
  if (places > 4 || Number(token) < 0 || Number(token) > 999) throw new RecordingNumberError();
}

// In valid JSON every colon outside a string introduces one object member.
// JSON.parse merges duplicate names, including equivalent Unicode escapes.
function parseRecording(text) {
  let members = 0;
  const log = JSON.parse(text, (key, value) => {
    if (value && typeof value === "object" && !Array.isArray(value)) {
      members += Object.keys(value).length;
    }
    return value;
  });
  let quoted = false;
  for (let i = 0; i < text.length; i++) {
    if (quoted && text[i] === "\\") i++;
    else if (text[i] === '"') quoted = !quoted;
    else if (!quoted && text[i] === ":") members--;
    else if (!quoted && /[-0-9]/.test(text[i])) {
      const start = i;
      while (i + 1 < text.length && /[0-9eE.+-]/.test(text[i + 1])) i++;
      checkRecordingNumber(text.slice(start, i + 1));
    }
  }
  if (members !== 0) throw Error();
  return log;
}

// Check the public schema locally before even the numeric replay request.
// Rebuilding the timeline still verifies the values and their provenance.
function checkRecordingFields(log) {
  const stages = ["task","recall","propose","recall","propose","critique","critique",
                  "revise","revise","synthesize","saved"];
  const string = value => typeof value === "string";
  const integer = Number.isInteger;
  const number = Number.isFinite;
  const record = value => value !== null && typeof value === "object" && !Array.isArray(value);
  const list = Array.isArray;
  const teams = {support:record, servers:record};
  const pair = {support:integer, servers:integer};
  const fields = {
    task:{text:string, schema:integer, mode:string, sources:record, limits:record, memory:record},
    recall:{agent:string, hits:list, memory:record}, propose:{agent:string, text:string},
    critique:{agent:string, target:string, text:string}, revise:{agent:string, text:string},
    synthesize:{text:string}, saved:{episodes:record, memory:record}
  };
  function check(value, schema) {
    if (!record(value) || Object.keys(value).length !== Object.keys(schema).length ||
        Object.entries(schema).some(([k,valid]) => !Object.hasOwn(value,k) || !valid(value[k]))) throw Error();
  }
  for (const [i,event] of log.entries()) {
    const stage = stages[i];
    if (event?.stage !== stage || event.seq !== i+1) throw Error();
    if (stage === "synthesize" && Object.hasOwn(event,"arbiter_measurements")) {
      const values = event.arbiter_measurements;
      check(values,pair);
      if (log[0].mode === "offline" || values.support !== log[0].limits.support ||
          values.servers !== log[0].limits.servers) throw Error();
      fields.synthesize.arbiter_measurements = record;
    }
    check(event,{seq:integer, stage:string, ...fields[stage]});
    if (stage === "task") {
      check(event.limits,pair);
      check(event.sources,teams);
      for (const source of Object.values(event.sources)) {
        check(source,{1:string,2:string,3:string,4:string,5:string,6:string});
      }
    }
    if (stage === "recall") {
      for (const hit of event.hits) check(hit,{id:integer, score:number});
    }
    if (stage === "saved") check(event.episodes,pair);
    if (!Object.hasOwn(event,"memory")) continue;
    check(event.memory,teams);
    for (const graph of Object.values(event.memory)) {
      check(graph,{nodes:list, edges:list});
      for (const edge of graph.edges) {
        check(edge,{src:integer, dst:integer, confidence:number, shadow:v => typeof v === "boolean"});
      }
      for (const node of graph.nodes) {
        check(node,{id:integer, kind:string, text:string, energy:number});
        if (node.kind !== "episode") continue;
        const episode = parseRecording(node.text);
        check(episode,{task:string, my_final:string, critiques_received:list, synthesis:string});
        if (!episode.critiques_received.every(string)) throw Error();
      }
    }
  }
}

function recordedCounts(log) {
  const counts = [];
  for (const index of [2,4,5,6,7,8,9]) {
    if (index >= log.length) break;
    const text = log[index]?.text;
    if (typeof text !== "string") throw Error();
    const answer = text.match(/^(?:I propose |My recommended upper bound is |My revised position is |Invite )(\d{1,3}) (?:invitations|users)\.$/);
    if (!answer) throw Error();
    counts.push(Number(answer[1]));
  }
  return counts;
}

class CleanupFailure extends Error {}
async function reconstruct(payload, signal) {
  const response = await fetch("/reference", {
    method:"POST", signal, headers:{"Content-Type":"application/json"},
    body:JSON.stringify(payload)
  });
  if (response.headers.get("X-BrainHouse-Cleanup")==="failed") throw new CleanupFailure();
  if (!response.ok) throw Error();
  const reference = await response.json();
  signal.throwIfAborted();
  return reference;
}
const cleanupNotice = "Temporary files may remain after verification. Previous view preserved.";

$("example").onclick = async () => {
  state("Loading example",true);
  $("notice").textContent = "";
  controller = new AbortController();
  const signal = controller.signal;
  try {
    // The public counts in docs/pilot-over-capacity.json, in council order.
    const payload = {support:12, servers:25, mode:"local", length:11, counts:[12,20,14,16,14,17,14]};
    const events = await reconstruct(payload, signal);
    if (!Array.isArray(events) || events.length!==payload.length || events.at(-1)?.stage!=="saved" ||
        events[0]?.schema!==1 || events[0].mode!==payload.mode ||
        !matches(events[0].limits,{support:payload.support,servers:payload.servers}) ||
        !matches(recordedCounts(events),payload.counts)) throw Error();
    startTimeline(events,"example");
    $("notice").textContent = "Recorded example. No model contacted. Select a step under the votes to check its source.";
    playTimeline(true);
  } catch (err) {
    state(signal.aborted ? "Stopped" : "Example unavailable");
    if (!signal.aborted) $("notice").textContent = err instanceof CleanupFailure ? cleanupNotice :
      "Could not rebuild the example. Previous view preserved.";
  } finally {
    controller = null;
  }
};

$("open").onclick = () => $("file").click();
$("file").onchange = async () => {
  const file = $("file").files[0];
  $("file").value = "";
  if (!file) return;
  state("Checking",true);
  $("notice").textContent = "";
  controller = new AbortController();
  const signal = controller.signal;
  let failure = "This file exceeds the 256 KiB limit.";
  try {
    if (file.size > 262144) throw Error();
    failure = "Choose valid JSON with no duplicate field names.";
    const bytes = await file.arrayBuffer();
    const log = parseRecording(new TextDecoder("utf-8", {fatal:true}).decode(bytes));
    signal.throwIfAborted();
    failure = "Choose a BrainHouse pilot export using schema 1.";
    if (!Array.isArray(log) || log.length < 1 || log.length > 11 ||
        log[0]?.schema !== 1 || !["offline","local","cloud"].includes(log[0]?.mode)) throw Error();
    failure = "Unexpected or missing recording fields. Previous view preserved.";
    checkRecordingFields(log);
    const {support, servers} = log[0].limits;
    if (![support,servers].every(n => Number.isInteger(n) && n >= 0 && n <= 999)) throw Error();
    const payload = {support,servers,length:log.length};
    const recorded = log[0].mode !== "offline";
    if (recorded) {
      payload.mode = log[0].mode;
      payload.counts = recordedCounts(log);
      if (log[9]?.arbiter_measurements) payload.handoff = true;
    }
    failure = "Cannot verify this run. Check the local studio and retry.";
    const reference = await reconstruct(payload, signal);
    const prefix = reference.slice(0,log.length);
    failure = "Events differ from the reconstructed pilot. Previous view preserved.";
    if (!matches(log,prefix)) throw Error();
    startTimeline(prefix,"file");
    render(frames.length);
    const label = recorded ? "Reconstructed" : "Verified";
    state(frames.at(-1).stage==="saved" ? label : label+" · partial");
    $("notice").textContent = recorded ?
      "Rebuilt from recorded "+payload.mode+" counts. No model contacted. File origin is unverified." :
      "Viewing verified offline rules with these limits. Replay to inspect each step.";
  } catch (err) {
    state(signal.aborted ? "Stopped" : "Import failed");
    if (!signal.aborted) $("notice").textContent = err instanceof CleanupFailure ? cleanupNotice :
      err instanceof RecordingNumberError ? "Check the range and precision of the recorded numbers." : failure;
  } finally {
    controller = null;
  }
};
