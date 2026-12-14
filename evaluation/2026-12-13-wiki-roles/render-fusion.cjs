const fs = require('node:fs')
const path = require('node:path')

const root = __dirname
const read = (file) => JSON.parse(fs.readFileSync(path.join(root, file), 'utf8'))
const esc = (value) => String(value).replaceAll('&', '&amp;').replaceAll('<', '&lt;')
  .replaceAll('>', '&gt;').replaceAll('"', '&quot;')
const para = (value) => '<p class="answer">' + esc(value) + '</p>'
const labels = {pass: '对', partial: '部分正确', fail: '错', review: '待复核'}
const routes = ['wiki', 'traditional', 'fusion', 'checked']
const groups = {
  'wiki-win': '原先事项 Wiki 更好',
  'rag-over-item': '原先 RAG 胜过事项 Wiki',
  'rag-over-source': '原先 RAG 胜过政策原文 Wiki',
}
const folder = 'fusion-run'
const plan = read('fusion-cases.json')
const reviewPath = path.join(root, 'fusion-review.json')
const review = fs.existsSync(reviewPath) ? read('fusion-review.json') : {}
const results = Object.entries(plan).flatMap(([id, entry]) => {
  const file = folder + '/' + id + '.json'
  if (!fs.existsSync(path.join(root, file))) return []
  const row = read(file)
  const checkedFile = 'fusion-checked/' + id + '.json'
  if (fs.existsSync(path.join(root, checkedFile))) {
    const checked = read(checkedFile)
    row.answers.checked = checked.answers.checked
    row.grades.checked = checked.grades.checked
    row.evidence.checked = row.evidence.fusion
  }
  return [{id, entry, file, checkedFile, ...row}]
})
const grade = (row, route) => review[row.id]?.[route] || row.grades[route]

function panel(row, route) {
  if (!row.answers[route]) return '未复跑'
  const judgment = grade(row, route)
  const style = judgment.grade === 'review' ? 'partial' : judgment.grade
  const cited = new Set(row.answers[route].citations)
  const evidence = row.evidence[route].filter((passage) => cited.has(passage.编号))
  const reasoning = review[row.id]?.[route] ? '原答复核' : '自动判分理由'
  return '<details data-route="' + route + '"><summary><span class="badge ' + style + '">'
    + labels[judgment.grade] + '</span><span class="action">查看</span></summary><div class="panel">'
    + '<h3>原始答复</h3>' + para(row.answers[route].answer)
    + '<h3>' + reasoning + '</h3>' + para(judgment.reason)
    + (evidence.length ? '<details class="reference"><summary>作答引用的证据</summary>'
      + evidence.map((passage) => para('证据 ' + passage.编号 + '\n' + passage.text)).join('') + '</details>' : '')
    + '<p class="sources"><a href="' + row.file + '">全部入模证据</a>'
    + (route === 'checked' ? ' · <a href="' + row.checkedFile + '">完整性复跑</a>' : ' · <a href="' + esc(row.entry.replay) + '">历史对照</a>')
    + '</p></div></details>'
}

const sections = Object.entries(groups).map(([group, title]) => {
  const rows = results.filter((row) => row.entry.category === group)
  const wiki = group === 'rag-over-source' ? '政策原文 Wiki' : '事项 Wiki'
  const counts = routes.map((route) => rows.filter((row) => grade(row, route)?.grade === 'pass').length)
  const body = rows.map((row) => '<tr><th scope="row"><span class="topic">' + esc(row.id) + '</span>'
    + row.case.rounds.map(para).join('')
    + '<details class="reference"><summary>参考答案</summary>' + para(row.case.gold) + '</details></th>'
    + routes.map((route) => '<td>' + panel(row, route) + '</td>').join('') + '</tr>').join('\n')
  return '<section><h2>' + title + '</h2><p class="intro">本轮完整正确：' + wiki + ' ' + counts[0] + '/' + rows.length
    + ' · 传统 RAG ' + counts[1] + '/' + rows.length + ' · 融合 ' + counts[2] + '/' + rows.length
    + ' · 融合并核对完整性 ' + counts[3] + '/' + rows.length + '</p>'
    + '<div class="frame" role="region" aria-label="' + title + '" tabindex="0"><table><colgroup>'
    + '<col style="width:30%"><col style="width:17.5%"><col style="width:17.5%"><col style="width:17.5%"><col style="width:17.5%"></colgroup>'
    + '<thead><tr><th scope="col">题目</th><th scope="col">' + wiki
    + '</th><th scope="col">传统 RAG</th><th scope="col">Wiki + RAG</th>'
    + '<th scope="col">融合 + 完整性核对</th></tr></thead><tbody>'
    + body + '</tbody></table></div></section>'
}).join('')

const style = fs.readFileSync(path.join(root, '十题对照判分表.html'), 'utf8').match(/<style>[\s\S]+?<\/style>/)[0]
const title = 'Wiki 与传统 RAG 融合 · 回归判分表'
const total = results.filter((row) => grade(row, 'fusion').grade === 'pass').length
const checkedTotal = results.filter((row) => grade(row, 'checked')?.grade === 'pass').length
const html = '<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">'
  + '<meta name="viewport" content="width=device-width, initial-scale=1"><title>' + title + '</title>'
  + style + '<style>section{margin-top:24px}h2{font-size:21px;margin:0 0 4px}section .intro{margin-bottom:10px}</style>'
  + '</head><body><main><h1>' + title + '</h1><p class="intro">历史判分表的 '
  + Object.keys(plan).length + ' 条对照记录中，已复跑 ' + results.length + ' 条，融合完整答对 ' + total
  + ' 条，加入完整性核对后完整答对 ' + checkedTotal
  + ' 条。点击判分可以核对原答、理由和入模证据。各组的 Wiki 和 RAG 判分来自本轮复跑。</p>'
  + sections + '</main></body></html>'
fs.writeFileSync(path.join(root, 'Wiki和RAG融合回归判分表.html'), html, 'utf8')
