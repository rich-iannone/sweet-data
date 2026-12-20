#align(left)[#text(size: 16pt, weight: "bold")[Sales by region]]
#align(left)[#text(size: 12pt, fill: luma(100))[First half]]
#v(6pt)
#table(
  columns: (auto, auto, auto, auto,),
  align: (left, right, right, center,),
  stroke: none,
  table.header(
    [],
    table.cell(colspan: 2, align: center)[#text(weight: "bold")[Money]#place(bottom + center, dy: 5pt, line(length: 100%, stroke: 0.5pt))],
    [],
    [],
    [#text(weight: "bold")[Revenue#super[1]]],
    [#text(weight: "bold")[Growth]],
    [#text(weight: "bold")[Units]],
    table.hline(stroke: 0.5pt),
  ),
  table.hline(stroke: 0.5pt),
  table.cell(colspan: 4, fill: luma(240))[#text(weight: "bold")[Q1]],
  table.hline(stroke: 0.5pt),
  [East],
  [#text(weight: "bold")[\$1\,200\.50]],
  [12\.0\%],
  [120],
  [West],
  [\$980\.00],
  [−5\.0\%],
  [98],
  [North],
  [#text(weight: "bold")[\$1\,530\.25]],
  [31\.0\%],
  [153],
  table.hline(stroke: 0.3pt),
  table.hline(stroke: 0.5pt),
  table.cell(colspan: 4, fill: luma(240))[#text(weight: "bold")[Q2]],
  table.hline(stroke: 0.5pt),
  [South],
  [—],
  [2\.0\%],
  [40],
  [East],
  [#text(weight: "bold")[\$1\,410\.00]],
  [18\.0\%],
  [141],
  [West],
  [\$875\.50],
  [−11\.0\%],
  [88],
)

#text(size: 9pt)[#super[1] Before tax]

#text(size: 9pt, fill: luma(100))[Source\: the sales team]
