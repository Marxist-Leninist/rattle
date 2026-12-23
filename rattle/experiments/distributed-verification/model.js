/* SPDX-License-Identifier: Apache-2.0
 * Bounded stop-and-wait refinement model. No external packages. */
"use strict";
function assert(p, msg) { if (!p) throw new Error(msg); }
const bit = k => 1 << (k - 1);
const has = (mask, k) => (mask & bit(k)) !== 0;
const key = x => [x.c,x.s,x.data,x.acks,...x.writes].join(",");
const initial = N => ({c:0,s:0,data:0,acks:0,writes:Array(N).fill(0)});
const rank = (x,N) => 2*N-x.c-x.s;
// "send <= c+1" and "ACK <= s" are channel provenance assumptions,
// maintained by all correct protocol actions. Presence overapproximates
// a multiset: delivery may consume all copies or retain a copy.
function invariant(x,N) {
  if (!Number.isInteger(x.c) || !Number.isInteger(x.s) ||
      x.c<0 || x.c>x.s || x.s>x.c+1 || x.s>N) return "prefix_counters";
  if (x.writes.length!==N ||
      x.writes.some((v,i)=>v!==(i<x.s?1:0))) return "exactly_once_prefix";
  for(let k=1;k<=N;k++) {
    if (has(x.data,k) && k>x.c+1) return "data_provenance";
    if (has(x.acks,k) && k>x.s) return "ack_provenance";
  }
  let full=(1<<N)-1;
  if ((x.data&~full)||(x.acks&~full)) return "sequence_domain";
  return null;
}
// Mirrors the guarded call to advance.rt: caller must establish current < N
// and observed == current + 1, then accepted sequence advances one step.
function advance(current,observed,N) {
  assert(0 <= current && current < N && observed === current+1, "advance caller precondition");
  return current+1;
}
function successors(x,N,mutant="none") {
  let out=[];
  const go=(action,delta)=>out.push([action,{...x,...delta}]);
  if (x.c<N) go("send_data_"+(x.c+1),{data:x.data|bit(x.c+1)});
  for (let k=1;k<=N;k++) {
    if (has(x.data,k)) {
      go("drop_data_"+k,{data:x.data&~bit(k)});
      for(let keep of [false,true]) {
        let y={data:keep?x.data:x.data&~bit(k),s:x.s,acks:x.acks,writes:x.writes};
        if(k===x.s+1 && x.s<N) {
          y.s=advance(x.s,k,N);
          y.writes=x.writes.slice();
          y.writes[k-1]++;
        } else if(mutant==="repeat_effect" && k<=x.s) {
          y.writes=x.writes.slice();
          y.writes[k-1]++;
        }
        // ACK only after durable apply or replay of an already-applied ID.
        if(k<=y.s) y.acks |= bit(k);
        go("recv_data_"+k+(keep?"_retain":"_consume"),y);
      }
    }
    if(has(x.acks,k)) {
      go("drop_ack_"+k,{acks:x.acks&~bit(k)});
      for(let keep of [false,true]) {
        let c=(k===x.c+1 && x.c<N)?advance(x.c,k,N):x.c;
        go("recv_ack_"+k+(keep?"_retain":"_consume"),{c,acks:keep?x.acks:x.acks&~bit(k)});
      }
    }
  }
  // Durability: crash/restart preserves both persisted counters and effects.
  go("restart_client",{});
  go("restart_server",mutant==="lose_server_counter"?{s:0}:{});
  if(mutant==="forged_ack" && x.c<N) go("forge_ack_"+(x.c+1),{acks:x.acks|bit(x.c+1)});
  return out;
}
function trace(parents,k) {
  let t=[];
  for(let p=parents.get(k);p;p=parents.get(p.parent)) t.push(p.action);
  return t.reverse();
}
function reachable(N,mutant="none") {
  let q=[initial(N)], seen=new Set([key(q[0])]), parents=new Map();
  let transitions=0,terminalStates=0,reorderedOrDuplicate=0;
  for(let i=0;i<q.length;i++) {
    let x=q[i];
    if(x.c===N) terminalStates++;
    for(let [a,y] of successors(x,N,mutant)) {
      transitions++;
      if(/_retain$/.test(a)) reorderedOrDuplicate++;
      let why=invariant(y,N);
      if(why) return {violation:why,trace:[...trace(parents,key(x)),a],before:x,after:y};
      assert(rank(y,N)<=rank(x,N),"progress rank increased");
      let k=key(y);
      if(!seen.has(k)) { seen.add(k); parents.set(k,{parent:key(x),action:a});q.push(y); }
    }
  }
  assert(terminalStates>0,"completion unreachable");
  return {states:seen.size,transitions,terminalStates,retainedDeliveries:reorderedOrDuplicate};
}
// Independent inductive-step check over every state satisfying I:
 // no reliance on the reachable-state BFS. Only possible message masks are
 // subsets of 1..min(c+1,N) (data) or 1..s (acks).
function induction(N) {
  let states=0,transitions=0,progressEdges=0,progressWitnesses=0,maxWitness=0;
  for(let c=0;c<=N;c++) for(let s=c;s<=Math.min(c+1,N);s++) {
    for(let data=0;data<1<<Math.min(c+1,N);data++)
      for(let acks=0;acks<1<<s;acks++) {
        let x={c,s,data,acks,writes:Array.from({length:N},(_,i)=>i<s?1:0)};
        assert(!invariant(x,N),"enumerator violated invariant");
        states++;
        if(c<N) {
          let y=x;
          let actions=["send_data_"+(c+1),"recv_data_"+(c+1)+"_consume"];
          if(s>c) actions.push("recv_ack_"+(c+1)+"_consume");
          for(let a of actions) {y=successors(y,N).find(([label])=>label===a)[1];}
          assert(rank(y,N)<rank(x,N),"progress witness failed");
          progressWitnesses++;maxWitness=Math.max(maxWitness,actions.length);
        }
        for(let [a,y] of successors(x,N)) {
          transitions++;
          assert(!invariant(y,N),"induction failed "+a+" "+JSON.stringify(x));
          let r=rank(x,N)-rank(y,N);
          assert(r===0 || r===1,"rank change");
          if(r===1) progressEdges++;
          if(y.c===N) assert(y.s===N && y.writes.every(w=>w===1),"terminal incorrect");
        }
      }
  }
  return {states,transitions,progressEdges,progressWitnesses,maxWitness};
}
// Two independent sessions: channel IDs are part of routing, and effects
// belong to disjoint keys. A step sees and updates only its own session.
// Cross-session channel misrouting or shared writes are outside this rule.
function product(N) {
  let root=[initial(N),initial(N)], q=[root], seen=new Set([root.map(key).join("|")]);
  let transitions=0, terminalStates=0;
  for(let i=0;i<q.length;i++){
    const x=q[i];
    if(x.every(z=>z.c===N)) terminalStates++;
    for(let route=0;route<2;route++) for(let [a,z] of successors(x[route],N)){
      let y=x.slice();y[route]=z;
      assert(y[1-route]===x[1-route],"cross-session write");
      assert(y.every(w=>!invariant(w,N)),"product safety");
      assert(y.reduce((n,w)=>n+rank(w,N),0)<=x.reduce((n,w)=>n+rank(w,N),0),"product rank");
      transitions++;const k=y.map(key).join("|");
      if(!seen.has(k)){seen.add(k);q.push(y);}
    }
  }
  return {sessions:2,N,states:seen.size,transitions,terminalStates};
}
function selfTest() {
  let bounds=[];
  for(let N=1;N<=5;N++) {
    bounds.push({N,reachable:reachable(N),induction:induction(N)});
  }
  const mutants={};
  for(let name of ["repeat_effect","forged_ack","lose_server_counter"]) {
    let result=reachable(3,name);
    assert(result.violation,"negative control survived "+name);
    mutants[name]=result;
  }
  // Admissible infinite-loss stuttering cycle: send/destroy forever.
  let x=initial(3);
  let sent=successors(x,3).find(([a])=>a==="send_data_1")[1];
  let dropped=successors(sent,3).find(([a])=>a==="drop_data_1")[1];
  assert(key(x)===key(dropped) && rank(x,3)>0,"loss cycle absent");
  // Witness for out-of-order delivery: preserve data 1 and ACK 1,
  // finish first command, send data 2, deliver 2 before stale data 1.
  const actions=["send_data_1","recv_data_1_retain","recv_ack_1_retain",
    "send_data_2","recv_data_2_consume","recv_data_1_retain","recv_ack_2_consume"];
  let y=initial(2);
  for(let a of actions) {let tr=successors(y,2).find(([label])=>label===a);assert(tr,"missing reorder action "+a);y=tr[1];assert(!invariant(y,2),"reorder violated");}
  assert(y.c===2 && y.s===2 && y.writes.join(",")==="1,1","reorder failed terminal");
  // A forged ACK is not merely a bookkeeping violation: if delivered,
  // the client reports success before the server applies the command.
  let forged=successors(initial(3),3,"forged_ack").find(([a])=>a==="forge_ack_1")[1];
  let falseSuccess=successors(forged,3).find(([a])=>a==="recv_ack_1_consume")[1];
  assert(invariant(falseSuccess,3)==="prefix_counters" && falseSuccess.c===1 && falseSuccess.s===0,"forged ACK witness");
  const p=product(2);assert(p.states===46**2 && p.transitions===2*365*46 && p.terminalStates===16**2,"product factorization");
  return {bounds,product:p,negativeControls:mutants,forgedAckDelivered:{trace:["forge_ack_1","recv_ack_1_consume"],state:falseSuccess,violation:invariant(falseSuccess,3)},unfairCycle:["send_data_1","drop_data_1"],reorderWitness:actions};
}
const result=selfTest();
console.log(JSON.stringify(result,null,2));
