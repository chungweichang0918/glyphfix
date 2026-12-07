// 把 docs/submission.md 轉成 Word（.docx），圖片插入位置的標記會換成實際圖片。
// 用法：NODE_PATH=<含 docx 套件的 node_modules> node scripts/md2docx.js <md 檔> <專案根目錄> <輸出 docx>
// 支援：# / ## / ### 標題、段落、**粗體**、- 與 1. 清單（含兩格縮排的第二層）、表格、> 引言、
//       【插入圖…路徑】與【插入截圖…路徑】、$…$ 行內公式與 $$…$$ 獨立公式。
//       公式輸出為 Word 原生方程式（OMML），可在 Word 中直接點選編輯。
//       只支援下方 INLINE／DISPLAY 表中列出的公式；遇到未登錄、含反斜線的公式會直接報錯，避免漏轉。
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, AlignmentType, Table, TableRow, TableCell,
  WidthType, ShadingType, ImageRun, LevelFormat, BorderStyle, Footer, PageNumber,
  Math: OMath, MathRun, MathSubScript, MathFraction, MathSum,
} = require("docx");

const [MD, ROOT, OUT] = process.argv.slice(2);
const FONT = { ascii: "Calibri", hAnsi: "Calibri", eastAsia: "Microsoft JhengHei", cs: "Calibri" };
const TEXT_W = 9026;

// ---------- 公式：LaTeX 原文 → Word 方程式 ----------
const R = (t) => new MathRun(t);
const sub = (base, s) => new MathSubScript({ children: [R(base)], subScript: [R(s)] });
const INLINE = {
  "$\\hat\\epsilon = \\epsilon_{u} + w(\\epsilon_{c} - \\epsilon_{u})$": () =>
    [R("ε̂ = "), sub("ε", "u"), R(" + w("), sub("ε", "c"), R(" − "), sub("ε", "u"), R(")")],
  "$w=0$": () => [R("w = 0")],
  "$w \\in \\{0, 2, 4\\}$": () => [R("w ∈ {0, 2, 4}")],
  "$W' = W + BA$": () => [R("W′ = W + BA")],
  "$|C_k|$": () => [R("|"), sub("C", "k"), R("|")],
  "$m_k$": () => [sub("m", "k")],
};
const DISPLAY = {
  "$$\\mathrm{CER} = \\frac{S + D + I}{N}$$": () =>
    [R("CER = "), new MathFraction({ numerator: [R("S + D + I")], denominator: [R("N")] })],
  "$$\\mathrm{STCR} = \\frac{\\sum_k m_k}{\\sum_k |C_k|}$$": () =>
    [R("STCR = "), new MathFraction({
      numerator: [new MathSum({ children: [sub("m", "k")], subScript: [R("k")] })],
      denominator: [new MathSum({ children: [R("|"), sub("C", "k"), R("|")], subScript: [R("k")] })],
    })],
};

function runs(text, opts = {}) {
  let t = text.replace(/`([^`]+)`/g, "$1");
  const found = [];
  for (const key of Object.keys(INLINE)) {
    while (t.includes(key)) { t = t.replace(key, `\u0000${found.length}\u0000`); found.push(key); }
  }
  // 金額（如 $0.44）也含 $，所以只把含反斜線的 $…$ 視為未登錄的公式
  if (/\$[^$]*\\[^$]*\$/.test(t)) throw new Error("未登錄的公式：" + t);
  const out = [];
  for (const part of t.split(/(\*\*[^*]+\*\*)/g).filter(Boolean)) {
    const bold = part.startsWith("**");
    const body = bold ? part.slice(2, -2) : part;
    for (const seg of body.split(/(\u0000\d+\u0000)/g).filter(Boolean)) {
      const m = seg.match(/^\u0000(\d+)\u0000$/);
      if (m) out.push(new OMath({ children: INLINE[found[+m[1]]]() }));
      else out.push(new TextRun({ text: seg, font: FONT, bold: bold || undefined, ...opts }));
    }
  }
  return out;
}

const numbering = [{
  reference: "bullets",
  levels: [
    { level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 480, hanging: 300 } } } },
    { level: 1, format: LevelFormat.BULLET, text: "◦", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 960, hanging: 300 } } } },
  ],
}];
let numId = 0;
function newNumbered() {
  const ref = `num${++numId}`;
  numbering.push({ reference: ref, levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT,
    style: { paragraph: { indent: { left: 480, hanging: 360 } } } }] });
  return ref;
}

const border = { style: BorderStyle.SINGLE, size: 4, color: "A6A6A6" };
const borders = { top: border, bottom: border, left: border, right: border };
function table(rows) {
  const n = rows[0].length;
  const weights = rows[0].map((_, i) => Math.max(...rows.map((r) => [...(r[i] || "")].length)));
  // 每欄先保留能放下「最長內容，至多 6 個字」的寬度（約 200 DXA／字 + 邊界），其餘依內容長度比例分配
  const mins = weights.map((w) => Math.min(Math.max(w, 2), 6) * 200 + 220);
  const extra = Math.max(0, TEXT_W - mins.reduce((a, b) => a + b, 0));
  const capped = weights.map((w) => Math.min(Math.max(w - 6, 0), 60));
  const sum = capped.reduce((a, b) => a + b, 0) || 1;
  const widths = mins.map((m, i) => m + Math.floor((capped[i] / sum) * extra));
  widths[n - 1] += TEXT_W - widths.reduce((a, b) => a + b, 0);
  const cell = (t, w, head) => new TableCell({
    borders, width: { size: w, type: WidthType.DXA },
    shading: head ? { fill: "DCE6F1", type: ShadingType.CLEAR, color: "auto" } : undefined,
    margins: { top: 60, bottom: 60, left: 100, right: 100 },
    children: [new Paragraph({ children: runs(t, { size: 19, bold: head || undefined }), spacing: { after: 0, line: 264 } })],
  });
  return new Table({
    width: { size: TEXT_W, type: WidthType.DXA }, columnWidths: widths,
    rows: rows.map((r, ri) => new TableRow({ tableHeader: ri === 0, children: r.map((c, i) => cell(c, widths[i], ri === 0)) })),
  });
}

function figure(file, caption) {
  const buf = fs.readFileSync(path.join(ROOT, file));
  const w = buf.readUInt32BE(16), h = buf.readUInt32BE(20);
  const width = 600, height = Math.round((h / w) * width);
  return [
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 120, after: 60 }, keepNext: true,
      children: [new ImageRun({ type: "png", data: buf, transformation: { width, height },
        altText: { title: caption, description: caption, name: path.basename(file) } })] }),
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 200 },
      children: [new TextRun({ text: caption, font: FONT, size: 19, color: "555555" })] }),
  ];
}

const lines = fs.readFileSync(MD, "utf-8").replace(/\r/g, "").split("\n");
const children = [];
let i = 0, currentNum = null;
const title = lines[0].trim();
children.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 80 },
  children: [new TextRun({ text: title, font: FONT, size: 22, color: "555555" })] }));
i = 1;
while (i < lines.length) {
  const line = lines[i];
  const t = line.trim();
  if (!t) { currentNum = null; i++; continue; }
  if (t.startsWith("$$")) {
    if (!DISPLAY[t]) throw new Error("未登錄的獨立公式：" + t);
    children.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 120, after: 160 },
      children: [new OMath({ children: DISPLAY[t]() })] }));
    i++; continue;
  }
  const fig = t.match(/^【插入(?:圖 \d+|截圖)：(.+?) ([\w./-]+\.png)】$/);
  if (fig) { children.push(...figure(fig[2], fig[1])); i++; continue; }
  if (t.startsWith("# ")) {
    children.push(new Paragraph({ heading: HeadingLevel.TITLE, alignment: AlignmentType.CENTER, children: [new TextRun({ text: t.slice(2), font: FONT })] }));
    i++; continue;
  }
  if (t.startsWith("## ")) { children.push(new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun({ text: t.slice(3), font: FONT })] })); i++; continue; }
  if (t.startsWith("### ")) { children.push(new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun({ text: t.slice(4), font: FONT })] })); i++; continue; }
  if (t.startsWith("|")) {
    const rows = [];
    while (i < lines.length && lines[i].trim().startsWith("|")) {
      const r = lines[i].trim().replace(/^\||\|$/g, "").split("|").map((c) => c.trim());
      if (!r.every((c) => /^:?-+:?$/.test(c))) rows.push(r);
      i++;
    }
    children.push(table(rows), new Paragraph({ children: [], spacing: { after: 80 } }));
    continue;
  }
  if (t.startsWith("> ")) {
    children.push(new Paragraph({ children: runs(t.slice(2), { italics: true, color: "555555", size: 20 }), spacing: { after: 120, line: 290 },
      border: { left: { style: BorderStyle.SINGLE, size: 12, color: "8EAADB", space: 8 } }, indent: { left: 200 } }));
    i++; continue;
  }
  const bullet = line.match(/^(\s*)- (.*)$/);
  if (bullet) {
    const level = bullet[1].length >= 2 ? 1 : 0;
    children.push(new Paragraph({ numbering: { reference: "bullets", level }, children: runs(bullet[2]), spacing: { after: 60, line: 290 } }));
    i++; continue;
  }
  const num = t.match(/^\d+\. (.*)$/);
  if (num) {
    if (!currentNum) currentNum = newNumbered();
    children.push(new Paragraph({ numbering: { reference: currentNum, level: 0 }, children: runs(num[1]), spacing: { after: 60, line: 290 } }));
    i++; continue;
  }
  currentNum = null;
  children.push(new Paragraph({ children: runs(t), spacing: { after: 120, line: 300 } }));
  i++;
}

const doc = new Document({
  creator: "張鈞崴",
  title: "繁中 GlyphFix 期末專題規劃",
  styles: {
    default: { document: { run: { font: FONT, size: 22 } } },
    paragraphStyles: [
      { id: "Title", name: "Title", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 40, bold: true, color: "1F3864" }, paragraph: { spacing: { before: 0, after: 200 }, keepNext: true } },
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 30, bold: true, color: "1F3864" },
        paragraph: { spacing: { before: 320, after: 140 }, keepNext: true, outlineLevel: 0,
          border: { bottom: { style: BorderStyle.SINGLE, size: 6, color: "8EAADB", space: 4 } } } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 25, bold: true }, paragraph: { spacing: { before: 200, after: 100 }, keepNext: true, outlineLevel: 1 } },
    ],
  },
  numbering: { config: numbering },
  sections: [{
    properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1300, bottom: 1300, left: 1440, right: 1440 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
      children: [new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 18, color: "888888" })] })] }) },
    children,
  }],
});
Packer.toBuffer(doc).then((b) => { fs.writeFileSync(OUT, b); console.log("wrote", OUT, b.length); });
