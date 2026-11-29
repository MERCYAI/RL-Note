// Small, deterministic numerical models used by the teaching experiments.
export const GRID = Object.freeze({rows:4,cols:5,walls:[6,11],terminals:{4:1,14:-1},stepReward:-0.04});
export const ACTIONS = Object.freeze([{name:'上',dr:-1,dc:0,symbol:'↑'},{name:'右',dr:0,dc:1,symbol:'→'},{name:'下',dr:1,dc:0,symbol:'↓'},{name:'左',dr:0,dc:-1,symbol:'←'}]);
export function gridTransition(state,action,grid=GRID){
  if (Object.hasOwn(grid.terminals,state)) return {next:state,reward:0,terminal:true};
  const a=ACTIONS[action],r=Math.floor(state/grid.cols)+a.dr,c=state%grid.cols+a.dc;
  let next=r<0||r>=grid.rows||c<0||c>=grid.cols?state:r*grid.cols+c;
  if(grid.walls.includes(next)) next=state;
  const terminal=Object.hasOwn(grid.terminals,next);
  return {next,reward:terminal?grid.terminals[next]:grid.stepReward,terminal};
}
export function actionValues(state,values,gamma,grid=GRID){
  return ACTIONS.map((_,a)=>{const t=gridTransition(state,a,grid);return t.reward+(t.terminal?0:gamma*values[t.next]);});
}
export function valueIterationStep(values,gamma,grid=GRID){
  const next=values.map((_,s)=>grid.walls.includes(s)||Object.hasOwn(grid.terminals,s)?0:Math.max(...actionValues(s,values,gamma,grid)));
  return {values:next,delta:Math.max(...next.map((v,i)=>Math.abs(v-values[i])))};
}
export function discountedReturn(rewards,gamma){return rewards.reduce((sum,r,i)=>sum+Math.pow(gamma,i)*r,0);}
export function nStepTarget(rewards,gamma,n,bootstrap){
  const count=Math.min(n,rewards.length);
  return discountedReturn(rewards.slice(0,count),gamma)+(count<rewards.length?Math.pow(gamma,count)*bootstrap:0);
}
export function controlTargets({reward,gamma,nextValues,nextAction,terminal=false}){
  return {sarsa:reward+(terminal?0:gamma*nextValues[nextAction]),qLearning:reward+(terminal?0:gamma*Math.max(...nextValues))};
}
export function dqnTargets({reward,gamma,online,target,terminal=false}){
  const selected=online.indexOf(Math.max(...online)),targetBest=target.indexOf(Math.max(...target));
  return {selected,targetBest,dqn:reward+(terminal?0:gamma*target[targetBest]),double:reward+(terminal?0:gamma*target[selected])};
}
export function duelingValues(value,advantages){const mean=advantages.reduce((a,b)=>a+b,0)/advantages.length;return advantages.map(a=>value+a-mean);}
