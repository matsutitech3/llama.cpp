-- code may break after \ / - _ . = , so that long paths fit into table cells
local esc = { ['\\']='\\textbackslash{}', ['{']='\\{', ['}']='\\}', ['$']='\\$', ['&']='\\&', ['#']='\\#', ['%']='\\%', ['_']='\\_', ['^']='\\textasciicircum{}', ['~']='\\textasciitilde{}', ['-']='-{}', ['"']='\\textquotedbl{}', ["'"]='\\textquotesingle{}', ['`']='\\textasciigrave{}', ['<']='\\textless{}', ['>']='\\textgreater{}' }
local brk = { ['\\']=true, ['/']=true, ['-']=true, ['_']=true, ['.']=true, ['=']=true, [',']=true }
function Code(el)
  local t = {}
  for _, c in utf8.codes(el.text) do local ch = utf8.char(c); t[#t+1] = (esc[ch] or ch) .. (brk[ch] and '\\allowbreak{}' or '') end
  return pandoc.RawInline('latex', '{\\codefont ' .. table.concat(t):gsub(' ', '\\ \\allowbreak{}') .. '}')
end
function CodeBlock(el) return pandoc.RawBlock('latex', '\\begin{Verbatim}[breaklines=true,breakanywhere=true,fontsize=\\footnotesize,frame=single,rulecolor=\\color{rulegray}]\n' .. el.text .. '\n\\end{Verbatim}') end
