// Project 3 and cross-project test evaluation.
const pct = n => (100 * n).toFixed(2) + '%';
let torchRequest;

function table(headers, rows, selected = -1) {
  const head = headers.map(label => '<th scope="col">' + label + '</th>').join('');
  const body = rows.map((row, i) => {
    const cells = row.map((value, j) => j ? '<td>' + value + '</td>' : '<th scope="row">' + value + '</th>').join('');
    return '<tr class="' + (i === selected ? 'winner' : '') + '">' + cells + '</tr>';
  }).join('');
  return '<div class="scroll-table"><table><thead><tr>' + head + '</tr></thead><tbody>' + body + '</tbody></table></div>';
}

function renderTorch(d) {
  const {best, test, sizes, history} = d;
  const [[tn, fp], [fn, tp]] = d.matrix;
  const cards = [
    ['Accuracy', pct((tn + tp) / sizes.test), 'Correct predictions'],
    ['Precision', pct(test.precision), 'True alerts'],
    ['Recall', pct(test.recall), 'Attacks detected'],
    ['F1 score', pct(test.f1), 'Attack class'],
    ['False alarms', fmt(fp), 'Benign flagged'],
    ['Missed attacks', fmt(fn), 'Attacks overlooked']
  ];
  el('torchScores').innerHTML = cards.map(([label, value, note], i) =>
    '<article class="bento-card"><span class="kpi-label">' + label +
    '</span><div class="kpi-metric-standard ' + (i < 4 ? 'emerald' : 'rose') + '">' +
    value + '</div><div class="kpi-compact-footer">' + note + '</div></article>').join('');
  el('epoch').textContent = 'Best epoch ' + best.epoch;
  el('winnerId').textContent = best.run_id;
  const ranked = [...d.runs].sort((a, b) => b.val_f1 - a.val_f1 || a.val_loss - b.val_loss);
  el('gridTable').innerHTML = table(['Width', 'Rate', 'Batch', 'Dropout', 'Epoch', 'Val. F1'],
    ranked.map(r => [r.width, r.lr, r.batch ?? 256, (100 * (r.dropout ?? 0.2)) + '%', r.epoch, pct(r.val_f1)]),
    ranked.findIndex(r => r.run_id === best.run_id));
  el('gridCount').textContent = ranked.length + ' trials';
  el('torchMatrix').innerHTML = table(['Actual', 'Pred. benign', 'Pred. attack'],
    [['Benign', fmt(tn), fmt(fp)], ['Attack', fmt(fn), fmt(tp)]]);
  el('matrixSummary').textContent = fmt(tp) + ' of ' + fmt(tp + fn) + ' attacks detected at a 0.5 threshold.';
  el('architecture').textContent = d.features + ' inputs → ' + best.width + ' neurons → 32 neurons → 1 attack score';
  el('splits').textContent = fmt(sizes.train) + ' training · ' + fmt(sizes.validation) + ' validation · ' + fmt(sizes.test) + ' test flows';
  el('lossNote').textContent = 'Epoch ' + best.epoch + ' achieved the highest validation F1 (' + pct(best.val_f1) + ') across ' + history.length + ' epochs.';
  if (!window.Plotly) {
    el('lossPlot').textContent = 'Chart unavailable. Check your connection and refresh.';
    return;
  }
  const traces = [['Training','train_loss','#22d3ee'],['Validation','val_loss','#fbbf24']].map(([name,key,color]) => ({
    name, x: history.map(r => r.epoch), y: history.map(r => r[key]), mode:'lines+markers',
    line:{color, width:2}, marker:{size:4}, hovertemplate:'%{y:.4f}<extra>' + name + '</extra>'
  }));
  Plotly.react('lossPlot', traces, {
    ...DARK_LAYOUT, height:285, margin:{l:54,r:12,t:36,b:42}, hovermode:'x unified',
    legend:{orientation:'h', y:1.2}, xaxis:{title:'Epoch', gridcolor:GRID_COLOR},
    yaxis:{title:'Weighted loss', gridcolor:GRID_COLOR},
    shapes:[{type:'line', x0:best.epoch, x1:best.epoch, yref:'paper', y0:0, y1:1,
             line:{color:'#34d399', dash:'dot', width:1.5}}]
  }, PLOTLY_CONFIG);
}

function compareModels(d, ml) {
  const [[tn,fp],[fn,tp]] = d.matrix;
  const cm = ml?.confusion_matrix;
  if (!ml?.ready || !cm || ml.n_test !== d.sizes.test || cm.tp + cm.fn !== tp + fn ||
      cm.tn + cm.fp !== tn + fp || ml.num_features !== d.features) {
    el('takeaway').textContent = 'Comparable test reports are unavailable. Check the split and class counts.';
    el('comparison').replaceChildren();
    el('errors').replaceChildren();
    return;
  }
  el('testSize').textContent = fmt(ml.n_test) + ' test flows';
  const scores = {...d.test, accuracy:(tn+tp)/d.sizes.test};
  const names = ['Random Forest', 'PyTorch MLP'];
  const gap = ml.metrics.f1 - scores.f1;
  el('takeaway').textContent = (gap === 0 ? 'Both models tied on test F1.' :
    names[gap > 0 ? 0 : 1] + ' led by ' + (100*Math.abs(gap)).toFixed(2) + ' percentage points on test F1.') +
    ' The test set contained ' + fmt(tp+fn) + ' attacks and ' + fmt(tn+fp) + ' benign flows.';
  const rows = [['Test F1','f1'],['Test precision','precision'],['Test recall','recall'],['Test accuracy','accuracy']].map(([label,key]) => {
    const a = ml.metrics[key], b = scores[key];
    const score = (value,other) => '<span class="' + (value > other ? 'higher' : '') + '">' + pct(value) + '</span>';
    return [label,score(a,b),score(b,a)];
  });
  // Different validation methods, so only highlight winners for held-out test metrics.
  const selectionScore = (value, method) => Number.isFinite(value)
    ? pct(value) + '<br><small>' + method + '</small>' : 'Unavailable';
  rows.unshift(['Best validation F1',
    selectionScore(ml.best_cv_f1, 'Cross-validation mean'),
    selectionScore(d.best?.val_f1, 'Single validation split')]);
  el('comparison').innerHTML = table(['Metric','P2 · Random Forest','P3 · PyTorch MLP'],rows);
  el('errors').innerHTML = [['False alarms',cm.fp,fp],['Missed attacks',cm.fn,fn]].map(([label,a,b]) =>
    '<article class="bento-card"><h2>' + label + '<span class="pill pill-neutral">Lower is better</span></h2>' +
    [a,b].map((n,i) => '<div class="error-row">' + names[i] + '<strong>' + fmt(n) +
      '</strong></div><div class="error-track"><div style="width:' + 100*n/Math.max(a,b,1) +
      '%;background:' + (i ? '#a78bfa' : '#22d3ee') + '"></div></div>').join('') + '</article>').join('');
}

async function loadResults(tab) {
  const d = await (torchRequest ??= fetchJSON('/static/project3.json'));
  if (!d) {
    torchRequest = null;
    el(tab === 'compare' ? 'takeaway' : 'torchScores').textContent = 'PyTorch report unavailable. Refresh to retry.';
    return;
  }
  if (tab === 'compare') compareModels(d, await getMlReport());
  else renderTorch(d);
}
