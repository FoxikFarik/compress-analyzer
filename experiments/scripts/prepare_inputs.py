from pathlib import Path
import re
headings={'назначение','назначение dfs','обход по уровням','алгоритм','структуры данных и корректность','структуры данных','корректность','корректность и оптимальность','порядок работы','порядок обхода','принцип работы','условия корректности','сложность','примеры задач'}
for folder in sorted(Path('experiments').glob('lecture_*')):
 for variant in ['M3a','M3b']:
  raw=(folder/f'{variant}.txt').read_text(encoding='utf8')
  lines=[]
  for line in raw.splitlines():
   line=line.strip()
   if not line:continue
   if re.search(r':codex-file-citation\{',line): continue
   line=re.sub(r'^#{1,6}\s*','',line); line=re.sub(r'^\d+\.\s*','',line)
   if line.lower().strip(':') in headings or not line:continue
   line=re.sub(r'^[-*]\s+','',line).replace('**','').replace('`','')
   lines.append(line)
  clean=re.sub(r'\s+',' ',' '.join(lines)).strip()+'\n'
  (folder/'results'/f'input_{variant}.txt').write_text(clean,encoding='utf8')
 print(folder.name,'identical:',(folder/'results/input_M3a.txt').read_text()==(folder/'results/input_M3b.txt').read_text())
