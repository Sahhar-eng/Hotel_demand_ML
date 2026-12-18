const $ = id => document.getElementById(id);
const el = (tag, text) => Object.assign(document.createElement(tag), {textContent: text ?? ''});
const form = $('form');
const fields = [
  ['stay','booked_on','Booking date','date',0], ['stay','arrival','Arrival','date',7],
  ['stay','departure','Departure','date',9], ['stay','adults','Adults','number',2,1,20],
  ['stay','children','Children','number',0,0,20], ['stay','babies','Babies','number',0,0,20],
  ['stay','room','Room type','ReservedRoomType','A'],
  ['reservation','meal','Meal plan','Meal','Breakfast'], ['reservation','country','Country of origin','country','PRT'],
  ['reservation','customer','Customer type','CustomerType','Transient'], ['reservation','deposit','Deposit','DepositType','No Deposit'],
  ['reservation','channel','Channel','DistributionChannel','Direct'], ['reservation','market','Market segment','MarketSegment','Direct'],
  ['reservation','parking_spaces','Car parking spaces','number',0,0,10],
  ['reservation','special_requests','Special requests','number',0,0,10],
  ['guest','repeated','Returning guest','boolean','No'], ['guest','previous_canceled','Prior cancellations','number',0,0,1000],
  ['guest','previous_completed','Prior uncanceled stays','number',0,0,1000],
  ['guest','agent','Agency ID (0 for none)','agent','0'], ['guest','company','Company ID (NONE for none)','company','NONE']
];
const idle = $('result').cloneNode(true);
let requestId;
function newId() {
  const data = crypto.getRandomValues(new Uint8Array(16));
  data[6] = (data[6] & 15) | 64;
  data[8] = (data[8] & 63) | 128;
  const hex = Array.from(data, n => n.toString(16).padStart(2,'0')).join('');
  return [hex.slice(0,8),hex.slice(8,12),hex.slice(12,16),hex.slice(16,20),hex.slice(20)].join('-');
}
async function api(url, options) {
  const response = await fetch('/api/' + url, options);
  if (!response.ok) {
    const body = await response.json();
    throw new Error(Array.isArray(body.detail) ? body.detail.map(e => e.msg).join(' ') : body.detail || 'Request failed.');
  }
  return response.json();
}
function showError(error) {
  $('error').textContent = error.message;
  $('error').hidden = false;
}
function createFields(choices) {
  for (const [group,name,title,type,initial,min,max] of fields) {
    const label = el('label', title);
    const options = type === 'boolean' ? ['No','Yes'] : choices[type];
    const input = el(options ? 'select' : 'input');
    input.name = name;
    input.required = true;
    if (options) options.forEach(v => input.add(new Option(v,v)));
    else input.type = ['date','number'].includes(type) ? type : 'text';
    if (type === 'agent') input.pattern = '[0-9]{1,6}';
    if (type === 'company') { input.pattern = '(NONE|[0-9]{1,6})'; input.title = 'NONE or numeric company ID'; }
    if (type === 'country') { input.pattern = '[A-Z]{3}'; input.title = 'Three-letter country code, e.g. PRT'; }
    if (min !== undefined) {input.min = min; input.max = max;}
    if (type === 'date') {
      const d = new Date();
      d.setDate(d.getDate() + initial);
      input.value = [d.getFullYear(),String(d.getMonth()+1).padStart(2,'0'),String(d.getDate()).padStart(2,'0')].join('-');
    } else input.value = initial;
    label.append(input);
    $(group).append(label);
  }
}
function sync() {
  const f = form.elements;
  const nights = (f.departure.valueAsNumber - f.arrival.valueAsNumber) / 86400000;
  const guests = Number(f.adults.value) + Number(f.children.value) + Number(f.babies ? f.babies.value : 0);
  $('summary').textContent = nights > 0 ? nights + (nights === 1 ? ' night' : ' nights') + ' · ' + guests + (guests === 1 ? ' guest' : ' guests') : 'Your stay';
  $('dates').textContent = [f.arrival.value,f.departure.value].filter(Boolean).join(' → ');
  $('result').replaceChildren(...idle.cloneNode(true).childNodes);
  $('submit').disabled = false;
  requestId = newId();
}
function facts(pairs) {
  const list = el('dl');
  pairs.forEach(([k,v]) => list.append(el('dt',k),el('dd',v)));
  return list;
}
function predictionPairs(p) {
  const segText = p.cluster_label ? `Segment ${p.cluster} · ${p.cluster_label}` : `Segment ${p.cluster}`;
  return [
    ['Cancellation forecast', p.canceled ? 'Likely to cancel' : 'Likely to stay'],
    ['Cancellation probability', (100 * p.cancellation_probability).toFixed(1) + '%'],
    ['Estimated daily rate (ADR)', p.adr.toFixed(2)],
    ['Booking cluster', segText]
  ];
}
form.addEventListener('input',sync);
form.addEventListener('submit',async e => {
  e.preventDefault();
  const payload = Object.fromEntries(new FormData(form));
  fields.filter(f => f[3] === 'number').forEach(f => payload[f[1]] = Number(payload[f[1]]));
  payload.repeated = payload.repeated === 'Yes';
  payload.request_id = requestId;
  $('submit').disabled = true;
  let saved = false;
  $('error').hidden = true;
  try {
    const r = await api('bookings',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});
    if (requestId === payload.request_id) {
      $('result').replaceChildren(el('h3','Booking #'+r.id+' saved'),facts(predictionPairs(r.predictions)));
      const next = el('button','Start another booking');
      next.type = 'button';
      next.addEventListener('click',()=>{sync();form.elements.arrival.focus();});
      $('result').append(next);
      saved = true;
      $('result').scrollIntoView({block:'nearest'});
    }
  } catch (err) {showError(err);}
  finally {$('submit').disabled = saved;}
});
function historyView(records) {
  $('history-list').replaceChildren();
  if (!records.length) $('history-list').append(el('p','No bookings yet. Book a stay at the booking desk to see it here.'));
  for (const r of records) {
    const b = r.booking, p = r.predictions;
    const detail = el('details'), title = el('summary','Booking #'+r.id+' · '+b.arrival+' → '+b.departure);
    title.append(el('span',[p.canceled?'Likely to cancel':'Likely to stay','Daily rate '+p.adr.toFixed(2),'Segment '+p.cluster].join('  ·  ')));
    detail.append(title,facts([...predictionPairs(p),...fields.map(f => [f[2],f[1]==='repeated'?(b.repeated?'Yes':'No'):(b[f[1]] ?? '—')])]));
    $('history-list').append(detail);
  }
}
function table(headers, rows) {
  const t = el('table'), head = t.createTHead().insertRow(), body = t.createTBody();
  headers.forEach(h => head.append(el('th',h)));
  rows.forEach(row => {const tr = body.insertRow(); row.forEach(v => tr.insertCell().textContent = v);});
  return t;
}
function panel(title, ...contents) {
  const div = el('article'); div.className = 'panel'; div.append(el('h2',title),...contents); return div;
}
function analysisView(r) {
  const pcaNote = r.pca_summary
    ? `PCA retains ${r.pca_summary.retained_components} of ${r.pca_summary.original_encoded_dim} encoded dimensions (${(100 * r.pca_summary.retained_variance).toFixed(1)}% explained variance). LDA projects onto 1 discriminant axis for binary cancellation.`
    : '';
  const panels = [
    panel('Dataset & chronological splits', facts([
      ['Cleaned H2 bookings', r.cleaned_rows],
      ['Classification train / val / test', `${r.training_rows} / ${r.validation_rows} / ${r.test_rows}`],
      ['Clustering PCA variance (2D)', r.clustering_pca_variance ? r.clustering_pca_variance.map(v => (100 * v).toFixed(1) + '%').join(' + ') : '—']
    ])),
    panel('Deployed models & saved pipelines',
      table(
        ['Task', 'Selected Model', 'Pipeline', 'Held-out Test Evaluation'],
        Object.values(r.selected).map(m => [m.task, m.model, m.feature_mode, m.score])
      )
    ),
    panel('Task B · Classification (Baseline vs. Tuned)',
      el('p', 'Models are tuned via 3-fold expanding chronological CV on training rows and selected by validation PR-AUC (AveragePrecision), then scored once on the held-out chronological test split.'),
      table(
        ['Model', 'Config', 'Val PR-AUC', 'Val ROC-AUC', 'Test PR-AUC', 'Test ROC-AUC', 'Test F1', 'Test Acc', 'Time (s)', 'Deployed'],
        (r.classification_comparison || []).map(m => [
          m.model, m.configuration, m.val_pr_auc, m.val_roc_auc, m.test_pr_auc, m.test_roc_auc, m.test_f1, m.test_accuracy, m.fit_seconds, m.selected ? 'Yes' : ''
        ])
      )
    ),
    panel('Section 9 · PCA & LDA dimensionality reduction comparison',
      el('p', pcaNote),
      table(
        ['Model', 'Feature Space', 'Dim', 'Val PR-AUC', 'Val ROC-AUC', 'Val F1', 'Val Acc', 'Time (s)'],
        (r.pca_lda_comparison || []).map(m => [
          m.model, m.representation, m.transformed_dim, m.AveragePrecision, m.ROC_AUC, m.F1, m.Accuracy, m.fit_seconds
        ])
      )
    ),
    panel('Task A · ADR Regression (ADR_Regression pipeline)',
      el('p', 'Loaded directly from ADR_Regression/artifacts/regression/best_model.joblib (36 derived booking-time features, temporal grouped split).'),
      table(
        ['Model', 'Config', 'Val MAE', 'Val RMSE', 'Val R²', 'Test MAE', 'Test RMSE', 'Test R²', 'Time (s)', 'Deployed'],
        (r.regression_comparison || []).map(m => [
          m.model, m.configuration, m.val_mae, m.val_rmse, m.val_r2, m.test_mae, m.test_rmse, m.test_r2, m.train_time_s, m.selected ? 'Yes' : ''
        ])
      )
    ),
    panel('Task C · Booking segmentation (Clustering pipeline)',
      el('p', 'K-Means (k=2) on log1p-scaled LeadTime & TotalNights, standardized PartySize, and 1/√2-weighted one-hot categories (Meal, MarketSegment, CustomerType).'),
      table(
        ['Family', 'Config', 'Clusters', 'Val Sil.', 'Val DB', 'Test Sil.', 'Test DB', 'Deployed'],
        (r.cluster_comparison || []).map(c => [
          c.family, c.configuration, c.clusters, c.val_silhouette, c.val_db, c.test_silhouette, c.test_db, c.deployed ? 'Yes' : ''
        ])
      ),
      el('h3', 'Held-out test segment profiles'),
      table(
        ['Segment', 'Profile', 'Bookings', 'Share', 'Median Lead', 'Median Nights', 'Median Guests', 'Top Segment', 'Top Meal'],
        (r.clusters || []).map(c => [
          c.segment, c.label, c.bookings, (100 * c.share).toFixed(1) + '%', c.LeadTime_median, c.TotalNights_median, c.PartySize_median, c.MarketSegment_mode, c.Meal_mode
        ])
      )
    )
  ];
  $('report').replaceChildren(...panels);
}
async function route() {
  const active = ['history','analysis'].includes(location.hash.slice(1)) ? location.hash.slice(1) : 'book';
  for (const id of ['book','analysis','history']) $(id).hidden = id !== active;
  document.querySelectorAll('nav a').forEach(a=>a.toggleAttribute('aria-current',a.hash==='#'+active));
  $('error').hidden = true;
  try {
    if (active==='history') historyView(await api('bookings'));
    if (active==='analysis') analysisView(await api('analysis'));
  } catch(err) {showError(err);}
}
window.addEventListener('hashchange',route);
route();
api('options').then(choices=>{createFields(choices);sync();$('submit').disabled=false;}).catch(showError);
