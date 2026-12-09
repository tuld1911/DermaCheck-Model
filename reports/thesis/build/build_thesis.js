// Dựng luận văn .docx từ các chương Markdown (reports/thesis/0*.md), theo khuôn bài mẫu FPT MSE.
//   node build_thesis.js            → ../Thesis_DermaCheck.docx
// Cú pháp Markdown hỗ trợ: # / ## / ### / #### tiêu đề; đoạn văn; - và 1. danh sách; bảng |…|;
// **đậm**, *nghiêng*, `code`, $toán inline$, $$toán hiển thị \quad (3.1)$$;
// **Table {#tab:id}: caption** (tiêu đề bảng, đặt trên bảng); <!-- FIGURE: file.png | {#fig:id} caption -->;
// tham chiếu {@tab:id} / {@fig:id} được thay bằng số tự đánh theo thứ tự xuất hiện.
const fs = require('fs')
const path = require('path')
const {
  AlignmentType, BorderStyle, Document, ExternalHyperlink, Footer, HeadingLevel, ImageRun, LevelFormat, Math: MathBlock,
  NumberFormat, Packer, PageBreak, PageNumber, Paragraph, SectionType, Tab, ShadingType, StyleLevel,
  Table, TableCell, TableOfContents, TableRow, TabStopType, TextRun, WidthType, VerticalAlign,
} = require('docx')
const { latexToMath } = require('docx/math')
const { estimatePageNumbers } = require('docx/layout')

const THESIS = path.resolve(__dirname, '..')
const FIG_DIR = path.join(THESIS, 'figures')
const META = JSON.parse(fs.readFileSync(path.join(THESIS, 'meta.json'), 'utf8'))

// ---------------------------------------------------------------- page geometry (A4)
const PAGE_W = 11906, PAGE_H = 16838
const MARGIN = { top: 1134, bottom: 1134, left: 1701, right: 1134 } // 2 / 2 / 3 / 2 cm
const TEXT_W = PAGE_W - MARGIN.left - MARGIN.right // 9071 twips ≈ 16 cm
const TEXT_W_PX = Math.floor((TEXT_W / 1440) * 96) // ≈ 604 px
const BODY_FONT = 'Times New Roman', HEAD_FONT = 'Arial'

// ---------------------------------------------------------------- numbering of tables / figures
const chapterFiles = fs.readdirSync(THESIS).filter((f) => /^0[1-9]_.*\.md$/.test(f)).sort()
const sources = chapterFiles.map((f) => fs.readFileSync(path.join(THESIS, f), 'utf8'))
const labelNo = {}
const counters = { tab: 0, fig: 0 }
for (const src of sources) {
  for (const m of src.matchAll(/\{#(tab|fig):([\w-]+)\}/g)) {
    const key = `${m[1]}:${m[2]}`
    if (!(key in labelNo)) labelNo[key] = ++counters[m[1]]
  }
}
const resolveRefs = (s) =>
  s.replace(/\{@(tab|fig):([\w-]+)\}/g, (_, t, id) => {
    const n = labelNo[`${t}:${id}`]
    if (!n) console.warn(`  ⚠ tham chiếu không có nhãn: ${t}:${id}`)
    return String(n ?? '??')
  })

// ---------------------------------------------------------------- inline parsing
function mathOrText(latex) {
  try {
    return new MathBlock({ children: latexToMath(latex) })
  } catch (e) {
    console.warn(`  ⚠ LaTeX không chuyển được (giữ dạng chữ): ${latex.slice(0, 60)} — ${e.message}`)
    return new TextRun({ text: latex, italics: true })
  }
}

const ESC = '\u0001' // giữ chỗ cho "\\*" (dấu * thật, không phải in nghiêng)
const unesc = (s) => s.replaceAll(ESC, '*')
function inline(text, base = {}) {
  text = resolveRefs(text).replace(/\\\*/g, ESC)
  const out = []
  const re = /(\$[^$]+\$|\*\*[^*]+\*\*|\*[^*\s][^*]*\*|`[^`]+`)/g
  let last = 0
  for (const m of text.matchAll(re)) {
    if (m.index > last) out.push(new TextRun({ text: unesc(text.slice(last, m.index)), ...base }))
    const tok = m[0]
    if (tok.startsWith('$')) out.push(mathOrText(tok.slice(1, -1)))
    else if (tok.startsWith('**')) out.push(...inline(tok.slice(2, -2), { ...base, bold: true }))
    else if (tok.startsWith('`')) out.push(new TextRun({ text: unesc(tok.slice(1, -1)), font: 'Consolas', size: 22, ...base }))
    else out.push(...inline(tok.slice(1, -1), { ...base, italics: true }))
    last = m.index + tok.length
  }
  if (last < text.length) out.push(new TextRun({ text: unesc(text.slice(last)), ...base }))
  return out
}

// ---------------------------------------------------------------- block builders
function pngSize(file) {
  const b = fs.readFileSync(file)
  return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) }
}

function figure(file, captionRaw, out) {
  const full = path.join(FIG_DIR, file)
  const m = captionRaw.match(/\{#fig:([\w-]+)\}\s*(.*)/)
  const n = labelNo[`fig:${m[1]}`]
  if (!fs.existsSync(full)) {
    console.warn(`  ⚠ thiếu hình ${file} → để khung chờ`)
    out.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 120, after: 60 },
      children: [new TextRun({ text: `[Hình ${file} — sẽ chèn]`, italics: true, color: '888888' })] }))
  } else {
    const { w, h } = pngSize(full)
    const width = Math.min(TEXT_W_PX, Math.round(w / 2.2))
    out.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 120, after: 60 }, keepNext: true,
      children: [new ImageRun({ type: 'png', data: fs.readFileSync(full),
        transformation: { width, height: Math.round((h / w) * width) },
        altText: { title: m[2].split('||')[0].trim(), description: m[2].replace('||', '—'), name: file } })] }))
  }
  // "Tiêu đề ngắn || ghi chú": chỉ tiêu đề vào List of Figures; ghi chú in nghiêng, nhỏ, ngay dưới.
  const [title, note] = m[2].split(/\s*\|\|\s*/)
  out.push(new Paragraph({ style: 'FigureCaption', ...(note ? { keepNext: true, spacing: { before: 60, after: 40 } } : {}),
    children: inline(`Figure ${n}: ${title}`) }))
  if (note) out.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 240 },
    children: inline(note, { italics: true, size: 22 }) }))
}

function tableBlock(lines, out) {
  const rows = lines.filter((l) => !/^\|\s*:?-{2,}/.test(l))
    .map((l) => l.trim().replace(/^\||\|$/g, '').split('|').map((c) => c.trim()))
  const ncol = rows[0].length
  // Độ rộng cột: tối thiểu = từ dài nhất (không bẻ chữ/số), phần dư chia theo lượng nội dung.
  const clean = (s) => (s ?? '').replace(/\*|\$|\\[a-z]+|[{}]/g, '')
  const segs = (s) => clean(s).split(/<br>/) // ô bảng có thể xuống dòng bằng <br>
  const wide = ncol >= 8 // bảng nhiều cột → chữ 9pt
  const CH = wide ? 104 : 128 // twips / ký tự (ước lượng) + lề ô
  const minW = Array.from({ length: ncol }, (_, j) =>
    Math.max(...rows.map((r) => Math.max(...segs(r[j]).join(' ').split(/\s+/).map((w) => w.length)))) * CH + (wide ? 140 : 260))
  const pref = Array.from({ length: ncol }, (_, j) =>
    Math.min(45, Math.max(...rows.map((r) => Math.max(...segs(r[j]).map((x) => x.length))))) * CH + (wide ? 140 : 260))
  let widths = minW.slice()
  const spare = TEXT_W - minW.reduce((a, b) => a + b, 0)
  if (spare > 0) {
    const extra = pref.map((p, j) => Math.max(0, p - minW[j]))
    const es = extra.reduce((a, b) => a + b, 0) || 1
    widths = minW.map((w, j) => w + Math.floor((extra[j] / es) * spare))
  } else {
    widths = minW.map((w) => Math.floor((w / (TEXT_W - spare)) * TEXT_W)) // quá rộng → co đều
  }
  widths = widths.map((w) => Math.max(500, w))
  widths[ncol - 1] += TEXT_W - widths.reduce((a, b) => a + b, 0)
  const border = { style: BorderStyle.SINGLE, size: 4, color: '000000' }
  const borders = { top: border, bottom: border, left: border, right: border }
  out.push(new Table({
    width: { size: TEXT_W, type: WidthType.DXA }, columnWidths: widths,
    rows: rows.map((r, i) => {
      // Dòng tiêu đề và dòng tên nhóm (chỉ có ô đầu) luôn đi cùng dòng dữ liệu kế tiếp.
      const keepNext = i < rows.length - 1 && (i === 0 || r.slice(1).every((c) => !c))
      return new TableRow({
      tableHeader: i === 0, cantSplit: true,
      children: widths.map((wd, j) => new TableCell({
        width: { size: wd, type: WidthType.DXA }, borders, verticalAlign: VerticalAlign.TOP,
        margins: { top: 50, bottom: 50, left: wide ? 50 : 90, right: wide ? 50 : 90 },
        shading: i === 0 ? { type: ShadingType.CLEAR, fill: 'F2F2F2', color: 'auto' } : undefined,
        children: (r[j] ?? '').split(/<br>/).map((seg) => new Paragraph({ style: 'TableText', ...(keepNext ? { keepNext } : {}), children: inline(seg, { ...(i === 0 ? { bold: true } : {}), ...(wide ? { size: 18 } : {}) }) })),
      })),
    })}),
  }))
  out.push(new Paragraph({ spacing: { after: 60 }, children: [] }))
}

function equation(latex, out) {
  let num = null
  const m = latex.match(/\\quad\s*\((\d+\.\d+)\)\s*$/)
  if (m) { num = m[1]; latex = latex.slice(0, m.index).trim() }
  out.push(new Paragraph({
    style: 'Equation',
    tabStops: [{ type: TabStopType.CENTER, position: Math.round(TEXT_W / 2) },
      { type: TabStopType.RIGHT, position: TEXT_W }],
    children: [new TextRun({ text: '\t' }), mathOrText(latex), ...(num ? [new TextRun({ text: `\t(${num})` })] : [])],
  }))
}

let listInstance = 0
// Mục tài liệu tham khảo: biến "doi: 10.x" và URL thành link bấm được (chữ giữ nguyên, màu xanh).
function refInline(text) {
  const m = text.match(/^(.*?)((?:10\.\d{4,9}\/|https?:\/\/)\S+?)(\.?)$/)
  if (!m) return inline(text)
  return [...inline(m[1]),
    new ExternalHyperlink({ link: m[2].startsWith('10.') ? `https://doi.org/${m[2]}` : m[2],
      children: [new TextRun({ text: m[2], color: '0563C1' })] }),
    ...(m[3] ? inline(m[3]) : [])]
}

function parseMarkdown(src) {
  const out = []
  const lines = src.split('\n')
  let i = 0
  let para = []
  const flush = () => {
    if (para.length) {
      const text = para.join(' ')
      // mục tài liệu tham khảo "[n] ...": căn trái, thụt treo (kiểu IEEE) thay vì căn đều
      const ref = /^\[\d+\] /.test(text)
      out.push(new Paragraph({ style: 'BodyText', children: ref ? refInline(text) : inline(text),
        ...(ref ? { alignment: AlignmentType.LEFT, indent: { left: 567, hanging: 567 } } : {}) }))
    }
    para = []
  }
  while (i < lines.length) {
    const line = lines[i]
    const t = line.trim()
    let m
    if (!t) { flush(); i++; continue }
    if ((m = t.match(/^<!--\s*FIGURE:\s*([^|]+?)\s*\|\s*(.+?)\s*-->$/))) { flush(); figure(m[1], m[2], out); i++; continue }
    if ((m = t.match(/^<!--\s*RESULTS:\s*(\S+)\s*-->$/))) { flush(); console.warn(`  ⚠ còn chỗ trống kết quả: ${m[1]}`); i++; continue }
    if (t.startsWith('<!--')) { flush(); i++; continue }
    if ((m = t.match(/^(#{1,4})\s+(.*)$/))) {
      flush()
      const lvl = m[1].length
      const heading = [HeadingLevel.HEADING_1, HeadingLevel.HEADING_2, HeadingLevel.HEADING_3, HeadingLevel.HEADING_4][lvl - 1]
      out.push(new Paragraph({ heading, children: inline(m[2]) }))
      i++; continue
    }
    if (t.startsWith('$$')) {
      flush()
      let buf = t.slice(2)
      while (!buf.trim().endsWith('$$') && i + 1 < lines.length) { i++; buf += ' ' + lines[i].trim() }
      equation(buf.trim().replace(/\$\$$/, '').trim(), out)
      i++; continue
    }
    if ((m = t.match(/^\*\*Table \{#tab:([\w-]+)\}:\s*(.*)\*\*$/))) {
      flush()
      out.push(new Paragraph({ style: 'TableCaption', children: inline(`Table ${labelNo[`tab:${m[1]}`]}: ${m[2]}`) }))
      i++; continue
    }
    if (t.startsWith('|')) {
      flush()
      const tl = []
      while (i < lines.length && lines[i].trim().startsWith('|')) tl.push(lines[i++])
      tableBlock(tl, out); continue
    }
    if (/^(- |\d+\. )/.test(t)) {
      flush()
      const numbered = /^\d+\. /.test(t)
      listInstance++
      while (i < lines.length && /^(- |\d+\. )/.test(lines[i].trim())) {
        let item = lines[i].trim().replace(/^(- |\d+\. )/, '')
        i++
        while (i < lines.length && lines[i].trim() && /^\s{2,}\S/.test(lines[i]) && !/^\s*(- |\d+\. )/.test(lines[i])) {
          item += ' ' + lines[i].trim(); i++
        }
        out.push(new Paragraph({ style: 'ListText',
          numbering: { reference: numbered ? 'num' : 'bullet', level: 0, ...(numbered ? { instance: listInstance } : {}) },
          children: inline(item) }))
      }
      continue
    }
    para.push(t); i++
  }
  flush()
  return out
}

// ---------------------------------------------------------------- front matter
const center = (text, opts = {}) => new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: opts.after ?? 0, before: opts.before ?? 0 },
  children: [new TextRun({ text, font: HEAD_FONT, size: opts.size ?? 24, bold: opts.bold, allCaps: opts.caps })] })

// Trang bìa theo khuôn FPT MSE (bài mẫu v18): khung viền dày bao cả trang, logo FPT, MASTER'S THESIS, Topic, khối thông tin.
const COVER_BORDER = {
  top: { style: BorderStyle.SINGLE, size: 24, space: 18, color: '000000' },
  left: { style: BorderStyle.SINGLE, size: 24, space: 4, color: '000000' },
  bottom: { style: BorderStyle.SINGLE, size: 24, space: 28, color: '000000' },
  right: { style: BorderStyle.SINGLE, size: 24, space: 0, color: '000000' },
}
function coverLine(text, { size = 28, bold = true, align = AlignmentType.CENTER, underline = false, tab = false, line = 360 } = {}) {
  const run = { font: BODY_FONT, size, bold, ...(underline ? { underline: {} } : {}) }
  const children = text === '' ? [] : [tab ? new TextRun({ ...run, children: [new Tab(), text] }) : new TextRun({ ...run, text })]
  return new Paragraph({ border: COVER_BORDER, alignment: align, spacing: { line, before: 0, after: 0 },
    ...(tab ? { tabStops: [{ type: TabStopType.LEFT, position: 4395 }] } : {}), children })
}
function titlePage() {
  const logo = path.join(FIG_DIR, 'fpt_logo.jpg')
  return [
    coverLine('MINISTRY OF EDUCATION AND TRAINING', { size: 28, line: 240 }),
    coverLine('FPT UNIVERSITY', { size: 32, line: 240 }),
    coverLine('---------------', { size: 32, line: 240 }),
    new Paragraph({ border: COVER_BORDER, alignment: AlignmentType.CENTER, spacing: { line: 360 },
      children: fs.existsSync(logo) ? [new ImageRun({ type: 'jpg', data: fs.readFileSync(logo),
        transformation: { width: 226, height: 67 }, altText: { title: 'FPT University logo', description: 'FPT University logo', name: 'fpt_logo' } })] : [] }),
    coverLine('MASTER\u2019S THESIS', { size: 36 }),
    coverLine(`Major: ${META.major}`, { size: 32 }),
    coverLine('', { size: 32 }), coverLine('', { size: 32 }),
    coverLine('Topic:', { size: 32, align: AlignmentType.LEFT, underline: true }),
    coverLine(META.title.toUpperCase(), { size: 40 }),
    coverLine('', { size: 30 }), coverLine('', { size: 30 }),
    coverLine(`Supervisor: ${META.supervisor}`, { size: 28, align: AlignmentType.JUSTIFIED, tab: true }),
    coverLine(`Name: ${META.author}`, { size: 28, align: AlignmentType.JUSTIFIED, tab: true }),
    coverLine(`Student ID: ${META.studentId}`, { size: 28, align: AlignmentType.JUSTIFIED, tab: true }),
    coverLine(`Class: ${META.className}`, { size: 28, align: AlignmentType.JUSTIFIED, tab: true }),
    coverLine('', { size: 28 }), coverLine('', { size: 28 }), coverLine('', { size: 28 }),
    coverLine(`${META.place}, ${META.date}`, { size: 28, bold: false }),
  ]
}

const fillMeta = (t) => t.replace(/\{(title|supervisor|author|studentId|className)\}/g, (_, k) => META[k])

function frontText(file, heading, extra = []) {
  const p = path.join(THESIS, file)
  if (!fs.existsSync(p)) return []
  const body = fillMeta(fs.readFileSync(p, 'utf8').replace(/^#.*\n/, ''))
  return [new Paragraph({ style: 'FrontHeading', pageBreakBefore: true, children: [new TextRun(heading)] }), ...parseMarkdown(body), ...extra]
}

// Lời cam đoan (theo bài mẫu): đoạn cam đoan, rồi dòng ký tên và mã học viên — lớp.
const declarationPage = () => frontText('00_declaration.md', 'DECLARATION OF ORIGINALITY', [
  new Paragraph({ spacing: { before: 400, after: 120 }, children: [new TextRun(`Signed: ${META.author}`)] }),
  new Paragraph({ children: [new TextRun(`Student ID: ${META.studentId} \u2014 Class: ${META.className} \u2014 FPT University`)] }),
])
const abstractPage = () => frontText('00_abstract.md', 'ABSTRACT')

const listOf = (title, style) => [
  new Paragraph({ style: 'FrontHeading', children: [new TextRun(title)] }),
  new TableOfContents(title, { hyperlink: true, stylesWithLevels: [new StyleLevel(style, 1)] }),
  new Paragraph({ children: [new PageBreak()] }),
]

// ---------------------------------------------------------------- styles
const styles = {
  default: { document: { run: { font: BODY_FONT, size: 26 } } },
  paragraphStyles: [
    { id: 'Heading1', name: 'Heading 1', basedOn: 'Normal', next: 'BodyText', quickFormat: true,
      run: { font: HEAD_FONT, size: 36, bold: true, color: '000000' },
      paragraph: { pageBreakBefore: true, spacing: { before: 0, after: 240, line: 360 }, outlineLevel: 0, keepNext: true } },
    { id: 'Heading2', name: 'Heading 2', basedOn: 'Normal', next: 'BodyText', quickFormat: true,
      run: { font: HEAD_FONT, size: 32, color: '000000' },
      paragraph: { spacing: { before: 240, after: 160 }, outlineLevel: 1, keepNext: true } },
    { id: 'Heading3', name: 'Heading 3', basedOn: 'Normal', next: 'BodyText', quickFormat: true,
      run: { font: HEAD_FONT, size: 27, bold: true, color: '000000' },
      paragraph: { spacing: { before: 240, after: 120 }, outlineLevel: 2, keepNext: true } },
    { id: 'Heading4', name: 'Heading 4', basedOn: 'Normal', next: 'BodyText', quickFormat: true,
      run: { font: HEAD_FONT, size: 24, bold: true, color: '000000' },
      paragraph: { spacing: { before: 200, after: 80 }, outlineLevel: 3, keepNext: true } },
    { id: 'BodyText', name: 'Body Text', basedOn: 'Normal', quickFormat: true,
      paragraph: { alignment: AlignmentType.JUSTIFIED, spacing: { after: 120, line: 360 } } },
    { id: 'ListText', name: 'List Text', basedOn: 'BodyText', paragraph: { spacing: { after: 60, line: 340 } } },
    { id: 'TableText', name: 'Table Text', basedOn: 'Normal', run: { size: 22 }, paragraph: { spacing: { after: 0, line: 276 } } },
    { id: 'TableCaption', name: 'TableCaption', basedOn: 'Normal', run: { bold: true, size: 24 },
      paragraph: { alignment: AlignmentType.CENTER, spacing: { before: 200, after: 100 }, keepNext: true } },
    { id: 'FigureCaption', name: 'FigureCaption', basedOn: 'Normal', run: { bold: true, size: 24 },
      paragraph: { alignment: AlignmentType.CENTER, spacing: { before: 60, after: 240 } } },
    { id: 'Equation', name: 'Equation', basedOn: 'Normal', paragraph: { spacing: { before: 120, after: 120 } } },
    { id: 'FrontHeading', name: 'Front Heading', basedOn: 'Normal', run: { font: BODY_FONT, size: 32, bold: true },
      paragraph: { alignment: AlignmentType.CENTER, spacing: { after: 300 } } },
  ],
}

const numbering = { config: [
  { reference: 'bullet', levels: [{ level: 0, format: LevelFormat.BULLET, text: '•', alignment: AlignmentType.LEFT,
    style: { paragraph: { indent: { left: 720, hanging: 360 } } } }] },
  { reference: 'num', levels: [{ level: 0, format: LevelFormat.DECIMAL, text: '%1.', alignment: AlignmentType.LEFT,
    style: { paragraph: { indent: { left: 720, hanging: 360 } } } }] },
] }

// Số trang như luận văn mẫu: 1, 2, 3… liên tục từ trang bìa, góc dưới bên phải, Times New Roman 12pt.
const pageFooter = new Footer({ children: [new Paragraph({ alignment: AlignmentType.RIGHT,
  spacing: { before: 0, after: 0, line: 240 },
  children: [new TextRun({ children: [PageNumber.CURRENT], font: BODY_FONT, size: 24 })] })] })
const pageProps = (start) => ({ page: { size: { width: PAGE_W, height: PAGE_H }, margin: MARGIN,
  pageNumbers: { ...(start ? { start } : {}), formatType: NumberFormat.DECIMAL } } })

// ---------------------------------------------------------------- assemble
console.log(`Chương: ${chapterFiles.join(', ')}`)
console.log(`Nhãn: ${counters.tab} bảng, ${counters.fig} hình`)
const body = sources.flatMap((s) => parseMarkdown(s))

const doc = new Document({
  creator: META.author, title: META.title, description: 'Master thesis — FPT University',
  styles, numbering, pageNumbers: estimatePageNumbers,
  sections: [
    { properties: { ...pageProps(1) }, footers: { default: pageFooter }, children: [
      ...titlePage(), ...declarationPage(), ...abstractPage(),
      ...frontText('00_acknowledgments.md', 'ACKNOWLEDGEMENTS', [
        new Paragraph({ alignment: AlignmentType.RIGHT, spacing: { before: 360 }, children: [new TextRun({ text: META.author, font: BODY_FONT, size: 26, bold: true })] }),
      ]),
      new Paragraph({ children: [new PageBreak()] }),
      new Paragraph({ style: 'FrontHeading', children: [new TextRun('TABLE OF CONTENTS')] }),
      new TableOfContents('Table of Contents', { hyperlink: true, headingStyleRange: '1-3' }),
      ...frontText('00_abbreviations.md', 'LIST OF ABBREVIATIONS'),
      new Paragraph({ children: [new PageBreak()] }),
      ...listOf('LIST OF TABLES', 'TableCaption'),
      ...listOf('LIST OF FIGURES', 'FigureCaption').slice(0, 2),
    ] },
    { properties: { type: SectionType.NEXT_PAGE, ...pageProps() }, footers: { default: pageFooter },
      children: body },
  ],
})

const outFile = path.join(THESIS, META.outFile)
Packer.toBuffer(doc).then((buf) => {
  fs.writeFileSync(outFile, buf)
  console.log(`✓ ${outFile} (${(buf.length / 1024).toFixed(0)} KB)`)
})
