'use strict';

const $ = id => document.getElementById(id);
const state = { catalog: {}, slide: null, view: null, points: [], tab: 'source', results: [], record: null };
const lights = {ppl:'单偏光',xpl:'正交偏光',reflected:'反射光',reference:'校验照'};
const marks = {mineral:'矿物区域',void:'孔隙',rim:'接触边',opaque:'不透明粒',damage:'原图缺区',control:'比对参照'};
const reviews = {confirmed:'确认','needs-work':'待复查',discarded:'作废'};
const classes = {undecided:'未判',counted:'归类',invalid:'图像不可读',excluded:'排除'};
let hideStatus;
let dialogAction;
let editedParams = false;

function el(tag, text, props = {}) {
  const node = document.createElement(tag);
  if (text !== null && text !== undefined) node.textContent = text;
  Object.assign(node, props);
  return node;
}
function show(node, value) {
  node.textContent = JSON.stringify(value, null, 2);
  node.hidden = false;
}
function notice(message, error = false) {
  const status = $('status');
  status.textContent = message;
  status.classList.toggle('error', error);
  clearTimeout(hideStatus);
  hideStatus = setTimeout(() => { status.textContent = ''; }, error ? 8500 : 3500);
}
async function request(path, options = {}) {
  if (options.body && !(options.body instanceof FormData)) {
    options.headers = {'Content-Type':'application/json'};
    options.body = JSON.stringify(options.body);
  }
  const response = await fetch(path, options);
  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    throw new Error(error.error || `请求失败（${response.status}）`);
  }
  return response;
}
async function json(path, method = 'GET', body) {
  return (await request(path, {method,body})).json();
}
function run(action) {
  return async event => {
    try { await action(event); }
    catch (error) { notice(error.message, true); }
  };
}
function field(label, name, options = {}) {
  const { values, textArea, ...props } = options;
  const control = el(values ? 'select' : textArea ? 'textarea' : 'input', null, {name,...props});
  if (values) for (const [value, title] of Object.entries(values)) control.append(el('option',title,{value}));
  const box = el('label',label);
  box.append(control);
  return box;
}
function dialog(title, fields, action, submit = '保存') {
  $('dialog-title').textContent = title;
  $('dialog-fields').replaceChildren(...fields);
  $('dialog-submit').textContent = submit;
  dialogAction = action;
  $('dialog').showModal();
}
function itemButton(title, sub, current, pick) {
  const button = el('button',null,{type:'button',className:current?'current':''});
  button.append(el('strong',title),el('span',sub,{className:'item-id'}));
  button.addEventListener('click',run(pick));
  return button;
}
function viewPath(view = state.view?.scan) { return `/api/views/${view.id}`; }
function slidePath() { return `/api/slides/${state.slide.slide.id}`; }
function recordPath(id = state.record?.result.id) { return `/api/results/${id}`; }
function renderCollection() {
  const slide = state.slide?.slide;
  $('inventory').textContent = slide?.inventory || '馆藏工作区';
  $('slide-title').textContent = slide?.title || '打开一张岩片';
  $('slide-info').textContent = slide ? [slide.material,slide.thickness ? `厚 ${slide.thickness} μm` : '',slide.description].filter(Boolean).join(' · ') : '登记岩片，或打开带有单偏与正交偏光练习图的合成训练片。';
  $('photos-panel').hidden = !slide;
  $('empty-action').textContent = slide ? '导入显微原照' : '打开合成训练片';
  const list = state.slide?.views || [];
  $('thumbnails').replaceChildren(...list.map(view => {
    const button = el('button',null,{type:'button',className:state.view?.scan.id===view.id?'current':''});
    const thumbnail = el('img',null,{src:`${viewPath(view)}/image/thumb`,alt:''});
    const words = el('span');
    words.append(el('strong',view.title),el('span',`${view.field} · ${lights[view.lighting]} ${view.lighting==='xpl'?`${view.angle}°`:''}`,{className:'view-detail'}));
    button.append(thumbnail,words);
    button.addEventListener('click',run(async () => { await pickView(view.id); setTab('source'); }));
    return button;
  }));
}
async function listSlides() {
  const query = new URLSearchParams({query:$('find').value});
  const response = await json(`/api/slides?${query}`);
  $('shelves').replaceChildren(...response.rows.map(slide => itemButton(slide.title,slide.inventory,state.slide?.slide.id===slide.id,() => pickSlide(slide.id))));
}
async function pickSlide(id, preferred) {
  state.slide = await json(`/api/slides/${id}`);
  state.view = null;
  state.record = null;
  $('record').hidden = true;
  setTab('source');
  const scan = state.slide.views.find(row => row.id === preferred) || state.slide.views[0];
  if (scan) await pickView(scan.id);
  else { $('bench').hidden = true; $('source-empty').hidden = false; renderCollection(); }
  await listSlides();
}
async function pickView(id) {
  state.view = await json(`/api/views/${id}`);
  state.points = [];
  renderCollection();
  const scan = state.view.scan;
  $('bench').hidden = false;
  $('source-empty').hidden = true;
  $('quick').hidden = true;
  $('preview').hidden = true;
  $('photo-title').textContent = scan.title;
  $('photo-info').textContent = [scan.field,lights[scan.lighting],`${scan.objective}×`,`${scan.width} × ${scan.height} px`,state.view.settings.some(s=>s.kind==='scale')?'已登记标尺':'未登记标尺'].join(' · ');
  $('photo').src = `${viewPath()}/image/raster`;
  $('original').href = `${viewPath()}/image/original?download=1`;
  renderPoints();
  configureTool();
}
function pointFrom(event) {
  const bounds = event.currentTarget.getBoundingClientRect();
  return [Math.min(event.currentTarget.naturalWidth - 1, Math.max(0, Math.round((event.clientX-bounds.left)*event.currentTarget.naturalWidth/bounds.width))),
    Math.min(event.currentTarget.naturalHeight - 1, Math.max(0, Math.round((event.clientY-bounds.top)*event.currentTarget.naturalHeight/bounds.height)))];
}
function boxFromPoints() {
  if (state.points.length < 2) return null;
  const [a,b] = state.points;
  return [Math.min(a[0],b[0]),Math.min(a[1],b[1]),Math.max(a[0],b[0])+1,Math.max(a[1],b[1])+1];
}
function renderPoints() {
  const scan = state.view.scan;
  const [w,h] = [scan.width,scan.height];
  const displays = state.points.map(([x,y]) => {
    const mark = el('span',null,{className:'point'});
    mark.style.left=`${x/w*100}%`;
    mark.style.top=`${y/h*100}%`;
    return mark;
  });
  const box = boxFromPoints();
  if (box) {
    const frame = el('span',null,{className:'selection-box'});
    Object.assign(frame.style,{left:`${box[0]/w*100}%`,top:`${box[1]/h*100}%`,width:`${(box[2]-box[0])/w*100}%`,height:`${(box[3]-box[1])/h*100}%`});
    displays.unshift(frame);
  }
  $('overlay').replaceChildren(...displays);
  $('selection').textContent = state.points.length ? state.points.map(p=>`(${p.join(', ')})`).join(' · ') : '点击照片记录像点，第二点可圈出窗口';
}
function openSlideForm() {
  dialog('登记岩片',[
    field('岩片编号','inventory',{required:true,maxLength:36}),field('岩片名称','title',{required:true,maxLength:88}),
    field('岩性','material',{maxLength:56}),field('厚度 μm','thickness',{type:'number',min:2,max:1500,step:1}),
    field('说明','description',{textArea:true,rows:3,maxLength:600})
  ],async data => { const created = await json('/api/slides','POST',Object.fromEntries(data)); await pickSlide(created.id); });
}
function uploadPhoto() {
  if (!state.slide) return openSlideForm();
  dialog('导入显微原照',[
    field('原照文件','photo',{type:'file',accept:'image/*,.tif,.tiff',required:true}),field('视野名称','title',{maxLength:90}),
    field('光路','lighting',{values:lights}),field('拍摄场号','field',{value:'A1',required:true}),
    field('转台角度 °','angle',{type:'number',value:0,step:'any',required:true}),field('物镜倍率','objective',{type:'number',value:10,min:1,max:200,step:'any',required:true}),
    field('TIFF 页号','page',{type:'number',value:0,min:0,max:80}),field('备注','note',{maxLength:450})
  ],async data => { const result=await json(`${slidePath()}/views`,'POST',data); await pickSlide(state.slide.slide.id,result.id); },'导入');
}
async function openDemo() {
  notice('正在准备合成训练片');
  const entry = await json('/api/demo','POST');
  await pickSlide(entry.slide.id);
  notice('合成训练片已打开');
}
function requirePoints(n) {
  if (state.points.length < n) throw new Error(`请先在原照工作台选择 ${n} 个像点`);
  return state.points.slice(0,n);
}
function saveScale() {
  const points = requirePoints(2);
  dialog('登记实拍标尺',[field('实际长度 μm','length',{type:'number',min:0.01,step:'any',required:true})],async data => {
    await json(`${viewPath()}/settings/scale`,'PUT',{data:{kind:'bar',points,length:Number(data.get('length'))}});
    const scan = state.view.scan.id;
    await pickView(scan);
    notice('标尺已登记');
  });
}
function saveMark() {
  requirePoints(2);
  const points = state.points.slice();
  dialog('标注窗口',[
    field('标注名称','label',{required:true,maxLength:70}),field('标注类别','material',{values:marks}),
    field('备注','remark',{maxLength:280})
  ],async data => {
    await json(`${viewPath()}/marks`,'POST',{...Object.fromEntries(data),geometry:points.length>2?{polygon:points}:{rect:boxFromPoints()}});
    await pickView(state.view.scan.id);
    notice('标注已保存');
  });
}
function regionFor(scan, radius = 172) {
  const x=Math.floor(scan.width/2), y=Math.floor(scan.height/2);
  return [Math.max(0,x-radius),Math.max(0,y-radius),Math.min(scan.width,x+radius),Math.min(scan.height,y+radius)];
}
const editable = {
  illumination:[['rows','行数',6],['columns','列数',8]], histogram:[['bins','分箱',64]], focus:[['cells','分格数',5]],
  profile:[['step','采样间距 px',4],['width','平行采样宽 px',1]],
  grain:[['minimum','最小颗粒像素',12]], porosity:[['minimum','最小孔隙像素',18]],
  count:[['step','格距 px',35]], extinction:[['radius','点读半径 px',4],['dark_limit','近暗判断值',0.2]],
  'rim-survey':[['width','分析边带宽 px',8]], 'focus-sweep':[['cells','分格数',5]],
  board:[['paper','纸张',null,'select',{a4:'A4',a5:'A5',letter:'Letter'}],
    ['orientation','纸向',null,'select',{landscape:'横向',portrait:'纵向'}],
    ['objective','选版目标',null,'select',{magnification:'共同倍率最大',order:'反序对最少'}],
    ['gap','图间间隔 mm',3.5],['type_width','版心宽 mm',null],['type_height','版心高 mm',null],
    ['proof','印样量尺 mm',20],['margin','页边 mm',11],['dpi','目标 DPI',144]]
};
function configureTool() {
  const operation=$('tool').value;
  const tool=state.catalog[operation];
  if (!tool || !state.view) return;
  editedParams=false;
  $('tool-help').textContent=tool.help;
  const scan=state.view.scan;
  const others=state.slide.views.filter(row=>row.id!==scan.id);
  const fields=(editable[operation]||[]).map(([key,label,value,kind,choices]) => choices
    ? field(label,key,{values:choices,className:'tool-choice'})
    : field(label,key,{type:'number',value:value??'',step:'any',className:'tool-number'}));
  if (tool.input==='pair') fields.unshift(field('对照原照','other',{values:Object.fromEntries(others.map(row=>[row.id,row.title])),className:'pair-select'}));
  if (tool.input==='frames') {
    const available = state.slide.views.filter(row=>!['extinction','polar-contrast'].includes(operation)||row.lighting==='xpl');
    const element=el('div',null,{className:'checks frame-picks'});
    for (const row of available) {
      const input=el('input',null,{type:'checkbox',name:'frame',value:row.id,checked:operation==='focus-sweep'||row.field===scan.field});
      const label=el('label',row.title);
      label.prepend(input);
      element.append(label);
    }
    fields.unshift(element);
  }
  if (operation==='rim-survey') fields.unshift(field('颗粒标注','mark',{values:Object.fromEntries(state.view.marks.map(mark=>[mark.id,mark.label]))}));
  $('tool-fields').replaceChildren(...fields);
  refreshParameters();
}
function refreshParameters() {
  if (editedParams || !state.view || !state.catalog[$('tool').value]) return;
  const operation=$('tool').value;
  const mode=state.catalog[operation].input;
  const scan=state.view.scan;
  const box=boxFromPoints() || regionFor(scan);
  const [left,top,right,bottom]=box;
  const middle=[Math.floor((left+right)/2),Math.floor((top+bottom)/2)];
  const defaults={region:box};
  if (['profile','intercepts','contact'].includes(operation)) {
    const suggested=[[left+3,top+3],middle,[right-4,bottom-4]];
    defaults.points=state.points.length>=(operation==='contact'?3:2)?state.points:suggested;
  }
  if (operation==='radial') defaults.center=state.points[0] || middle;
  if (mode==='pair') {
    defaults.other=$('tool-fields').querySelector('[name=other]')?.value || '';
    if (operation==='alignment') defaults.ties=[{reference:middle,repeat:middle}];
  }
  if (mode==='frames') {
    const selection=[...$('tool-fields').querySelectorAll('input[name=frame]:checked')];
    defaults.frames=selection.map((input,i)=>operation==='focus-sweep'?{scan:input.value,depth:i*4}:{scan:input.value});
  }
  if (mode==='panes'||mode==='photos') {
    defaults[mode]=state.slide.views.slice(0,3).map((record,i)=>({scan:record.id,region:regionFor(record,130),...(mode==='photos'?{offset:[i*185,0]}:{})}));
  }
  if (operation==='board') {
    defaults.mode='physical';
    const sameField=new Map();
    for (const record of state.slide.views) {
      const group=sameField.get(record.field)||[];
      group.push(record); sameField.set(record.field,group);
    }
    for (const group of sameField.values()) {
      if (group.length>=2 && new Set(group.map(r=>r.lighting)).size>=2) {
        defaults.pair=[group[0].id,group.find(r=>r.lighting!==group[0].lighting).id];
        break;
      }
    }
  }
  if (operation==='references') defaults.patches=[{name:'参比一',box:[left,top,middle[0],middle[1]]},{name:'参比二',box:[middle[0],middle[1],right,bottom]}];
  if (operation==='rim-survey') defaults.mark=$('tool-fields').querySelector('[name=mark]')?.value || '';
  for (const input of document.querySelectorAll('input.tool-number')) if (input.value !== '') defaults[input.name]=Number(input.value);
  for (const choice of document.querySelectorAll('select.tool-choice')) if (choice.value !== '') defaults[choice.name]=choice.value;
  $('params').value=JSON.stringify(defaults,null,2);
}
function installTools() {
  const groups=new Map();
  for (const [key,tool] of Object.entries(state.catalog)) {
    if (!groups.has(tool.category)) groups.set(tool.category,el('optgroup',null,{label:tool.category}));
    groups.get(tool.category).append(el('option',tool.label,{value:key}));
  }
  $('tool').replaceChildren(...groups.values());
}
async function makeMeasurement(event) {
  event.preventDefault();
  const submit=event.submitter;
  const save=submit.dataset.save==='true';
  const args=JSON.parse($('params').value);
  if (!args || Array.isArray(args) || typeof args!=='object') throw new Error('测量参数需为一个 JSON 对象');
  if ($('result-title').value) args.title=$('result-title').value;
  const result=await json(`${viewPath()}/analysis/${$('tool').value}`,'POST',{...args,save});
  if (save) {
    setTab('results');
    await Promise.all([openResult(result.result.id),listResults()]);
    notice('测量成果已保存');
  } else {
    const preview=$('preview');
    renderReading(preview,'测量预览',result.report,result.temp_assets);
    preview.hidden=false;
    preview.scrollIntoView({behavior:'smooth',block:'nearest'});
  }
}
function renderReading(container,title,payload,assets,resultId=null,resultProbe=false) {
  container.replaceChildren(el('h2',title));
  const links=el('div',null,{className:'links'});
  const images=el('div',null,{className:'images'});
  const observed=el('output',null,{hidden:true});
  const salients=el('div',null,{className:'measure-meta'});
  for (const key of ['evidence','used','pixels','observed','region_px','coverage','available_fraction','mode','total']) {
    if (typeof payload[key] === 'number' || typeof payload[key] === 'string') salients.append(el('span',`${key}  ${payload[key]}`));
  }
  if (salients.children.length) container.append(salients);
  for (const [kind,file] of Object.entries(assets)) {
    const path=resultId?`${recordPath(resultId)}/assets/${kind}`:`/api/temp/${file.digest}`;
    if (file.mime==='image/png') {
      const figure=el('figure');
      const image=el('img',null,{src:path,alt:file.purpose || file.name});
      if (resultProbe) image.addEventListener('click',run(async event => {
        const pt=pointFrom(event);
        show(observed,await json(`${recordPath(resultId)}/point`,'POST',{point:pt}));
      }));
      figure.append(image,el('figcaption',file.purpose || file.name));
      images.append(figure);
    }
    if (resultId) links.append(el('a',file.name,{className:'button small',href:`${path}?download=1`}));
  }
  if (images.children.length) container.append(images);
  if (links.children.length) container.append(links);
  if (resultProbe) {
    const button=el('button','输入坐标回查原照',{type:'button',className:'button'});
    button.addEventListener('click',()=>{
      const probeFields=[field('像点 X','x',{type:'number',step:'any',required:true}),
        field('像点 Y','y',{type:'number',step:'any',required:true})];
      if (state.record?.result.operation==='board')
        probeFields.push(field('测光纸点直径 mm（留空只回查单点）','diameter_mm',{type:'number',min:0.1,max:100,step:'any'}));
      dialog('成果像点回查',probeFields,async data=>{
        const payload={point:[Number(data.get('x')),Number(data.get('y'))]};
        const diameter=data.get('diameter_mm');
        if (diameter!=='' && diameter!==null) payload.diameter_mm=Number(diameter);
        show(observed,await json(`${recordPath(resultId)}/point`,'POST',payload));
      },'读取');
    });
    container.append(button);
  }
  container.append(observed);
  const details=el('details');
  details.append(el('summary','测量数据'),el('pre',JSON.stringify(payload,null,2)));
  container.append(details);
}
async function listResults() {
  if (!state.slide) { $('result-list').replaceChildren(el('p','请先打开岩片与视野。')); return; }
  const rows=await json(`${slidePath()}/results?limit=80`);
  state.results=rows.rows;
  $('result-list').replaceChildren(...(rows.rows.length?rows.rows.map(row=>itemButton(row.title,`${state.catalog[row.operation]?.label||row.operation} · ${row.created}`,state.record?.result.id===row.id,()=>openResult(row.id))):[el('p','这张岩片还没有已保存测量。')]));
  drawPackageControls();
}
async function openResult(id) {
  state.record=await json(recordPath(id));
  const {result,current,reviews:history,notes}=state.record;
  const record=$('record');
  renderReading(record,result.title,result.payload,result.assets,id,Boolean(state.catalog[result.operation]?.probe));
  record.hidden=false;
  const line=el('div',null,{className:'setting-line'});
  const output=el('output',null,{hidden:true});
  const replay=el('button','重算保存的测量',{type:'button',className:'button'});
  replay.addEventListener('click',run(async ()=>show(output,await json(`${recordPath(id)}/replay`,'POST',{}))));
  const check=el('button','登记复核意见',{type:'button',className:'button'});
  check.addEventListener('click',()=>dialog('登记成果复核',[field('复核人','assessor',{required:true}),field('复核结果','decision',{values:reviews}),field('意见','reason',{textArea:true,rows:3,required:true})],async data=>{
    await json(`${recordPath(id)}/reviews`,'POST',{...Object.fromEntries(data),revision:result.revision});
    await openResult(id);
  }));
  const note=el('button','添加复核便笺',{type:'button',className:'button'});
  note.addEventListener('click',()=>dialog('添加复核便笺',[field('便笺名','label',{required:true}),field('内容','body',{textArea:true,rows:3,required:true})],async data=>{
    await json(`${recordPath(id)}/notes`,'POST',Object.fromEntries(data));
    await openResult(id);
  }));
  line.append(replay,check,note);
  record.append(el('p',current.current?'原照与保存时一致':'原照或设置已有更新，可按存档重算',{className:'subtle'}),line,output);
  if (history.length||notes.length) {
    const historyDetails=el('details');
    historyDetails.append(el('summary','复核历程'),el('pre',JSON.stringify({reviews:history,notes},null,2)));
    record.append(historyDetails);
  }
  if (result.operation==='count') await countReview(record,id);
  document.querySelectorAll('#result-list button').forEach(button=>button.classList.toggle('current',button.firstChild.textContent===result.title));
}
async function countReview(parent,id) {
  const data=await json(`${recordPath(id)}/samples`);
  const details=el('details');
  details.append(el('summary','核对点计数分类'),el('a','下载点计数表',{className:'button small',href:`${recordPath(id)}/table`}),el('pre',JSON.stringify(data.summary,null,2)));
  for (const sample of data.points) {
    const form=el('form',null,{className:'sample-row'});
    form.append(el('span',`#${sample.ordinal}`),field('判读','decision',{values:classes}),field('矿物类别','material',{value:sample.material||''}),el('button','保存',{type:'submit',className:'button small'}));
    form.querySelector('select').value=sample.decision;
    form.addEventListener('submit',run(async event=>{
      event.preventDefault();
      await json(`/api/samples/${sample.id}`,'PATCH',{...Object.fromEntries(new FormData(form)),revision:sample.revision});
      await openResult(id);
      notice('已更新判读');
    }));
    details.append(form);
  }
  parent.append(details);
}
function drawPackageControls() {
  $('pack-results').replaceChildren(...state.results.map(row=>{
    const label=el('label',row.title);
    label.prepend(el('input',null,{name:'result',type:'checkbox',value:row.id}));
    return label;
  }));
}
function setTab(tab) {
  state.tab=tab;
  for (const candidate of document.querySelectorAll('.tab')) candidate.hidden=candidate.id!==tab;
  for (const button of document.querySelectorAll('.nav')) button.classList.toggle('active',button.dataset.tab===tab);
}
async function packResults(event) {
  event.preventDefault();
  if (!state.slide) throw new Error('请先打开要交接的岩片');
  const fields=new FormData(event.currentTarget);
  const response=await request(`${slidePath()}/package`,{method:'POST',body:{results:fields.getAll('result'),source_mode:fields.has('originals')?'both':'normalized'}});
  const url=URL.createObjectURL(await response.blob());
  el('a',null,{href:url,download:`${state.slide.slide.inventory}-evidence.zip`}).click();
  setTimeout(()=>URL.revokeObjectURL(url),1000);
  notice('交接包已生成');
}
function connect() {
  $('training').addEventListener('click',run(openDemo));
  $('empty-action').addEventListener('click',run(()=>state.slide?uploadPhoto():openDemo()));
  $('create').addEventListener('click',openSlideForm);
  $('add-photo').addEventListener('click',uploadPhoto);
  $('find').addEventListener('input',run(listSlides));
  $('close-dialog').addEventListener('click',()=>$('dialog').close());
  $('dialog-form').addEventListener('submit',run(async event=>{
    event.preventDefault();
    await dialogAction(new FormData(event.currentTarget));
    $('dialog').close();
  }));
  for (const button of document.querySelectorAll('.nav')) button.addEventListener('click',run(async ()=>{
    setTab(button.dataset.tab);
    if (state.tab!=='source') await listResults();
  }));
  $('photo').addEventListener('click',run(event=>{
    if (state.points.length>=8) state.points=[];
    state.points.push(pointFrom(event));
    renderPoints();
    refreshParameters();
  }));
  $('clear-points').addEventListener('click',()=>{state.points=[];renderPoints();refreshParameters();});
  $('probe').addEventListener('click',run(async ()=>show($('quick'),await json(`${viewPath()}/probe`,'POST',{point:requirePoints(1)[0]}))));
  $('audit').addEventListener('click',run(async ()=>show($('quick'),await json(`${viewPath()}/check`,'POST',{}))));
  $('scale').addEventListener('click',run(saveScale));
  $('mark').addEventListener('click',run(saveMark));
  $('tool').addEventListener('change',configureTool);
  $('tool-fields').addEventListener('change',()=>{editedParams=false;refreshParameters();});
  $('params').addEventListener('input',()=>{editedParams=true;});
  $('measurement').addEventListener('submit',run(makeMeasurement));
  $('pack').addEventListener('submit',run(packResults));
  $('verify').addEventListener('submit',run(async event=>{
    event.preventDefault();
    show($('receipt'),await json('/api/package/verify','POST',new FormData(event.currentTarget)));
  }));
}
run(async ()=>{
  state.catalog=(await json('/api/catalog')).tools;
  connect();
  installTools();
  await listSlides();
})();
