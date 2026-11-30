from pathlib import Path
from document_loader import load_document
from claims_loader import load_claims
from metrics.reference import ReferenceMetricsEvaluator
from retrieval.claim_matcher import ClaimMatcher
import json,re
# Selected source sentences: important definitions, steps, conditions and examples.
selection={
'lecture_01':[3,5,6,14,15,16,18,19,20,21,26,27,28,29,33,40,42,47,48,49,50,52,53,55,57,61,62,64,71,78,79,82,84,85,88,91,92,93,95,96,97],
'lecture_02':[3,4,9,10,19,22,23,24,25,28,31,35,37,38,48,51,52,58,63,66,67,68,70,72,75,77,79,80,82,86,91,95,97,101,103,105,106,107,109,112,114,115,119,120,123,124,127,128,129],
'lecture_03':[2,4,6,7,12,13,14,17,18,19,20,21,24,25,27,28,29,30,31,39,40,42,43,45,46,47,48,49,54,57,58,61,62,63,64,65,68,69,70,74,78,80,82,83,84,87,88,89,92,93,98,100,101,103,105,106,108,110,111,112,114,115,116,117,118,119,121,122,123,124,126,127,128,133,134,135,136,137,138,141,142,143,144,146,147,148],
'lecture_04':[2,3,4,5,6,7,8,10,11,12,14,16,17,18,19,20,22,23,24,25,29,31,32,33,34,35,36,39,40,41,43,44,46,47,48,52,53,55,56,57,59,61,62,63,66,67,69,70,71,72,73,75,78,79,80,83,84,85,87,88,90,91]}
headings={'назначение','назначение dfs','алгоритм','структуры данных и корректность','структуры данных','корректность','корректность и оптимальность','порядок работы','порядок обхода','принцип работы','условия корректности','сложность','примеры задач'}
for folder in sorted(Path('experiments').glob('lecture_*')):
 doc=load_document(str(next(folder.glob('*.docx')))); source={s.index:s for p in doc.paragraphs for s in p.sentences}; picks=selection[folder.name]
 assert len(picks)==len(set(picks))
 refs=[]; refmeta=[]
 for i in picks:
  s=source[i]; text=re.sub(r'\s*\[\d+(?:\s*,\s*\d+)*\]\.?\s*$','',s.text).strip()
  text=re.sub(r'^\d+\.\s+', '',text)
  refs.append({'text':text,'sentence_index':s.index,'paragraph_index':s.paragraph_index})
  refmeta.append({'id':f'R{i:03}', 'source_sentence_index':s.index,'source_paragraph_index':s.paragraph_index,'source_text':s.text,'reference_text':text})
 (folder/'reference_selected.json').write_text(json.dumps({'source':doc.name,'selection_method':'Предварительный отбор важных предложений источника после получения конспектов; не независимый и не атомарный эталон.','items':refmeta},ensure_ascii=False,indent=2)+'\n',encoding='utf8')
 for v in ['M3a','M3b']:
  path=folder/'results'/f'input_{v}.txt'; summary=load_document(str(path)); sc=[]
  for par in summary.paragraphs:
   for sent in par.sentences:
    text=sent.text.strip()
    if '\n' in text:
     first,rest=text.split('\n',1)
     if first.strip().lstrip('#').strip().lower() in headings: text=rest.strip()
    text=re.sub(r'^#{1,6}\s*','',text);text=re.sub(r'^\d+\.\s+','',text)
    text=re.sub(r'^\s*[-*]\s+','',text).replace('**','').replace('`','').strip()
    if not text or re.fullmatch(r'[\d.\s#]+',text) or text.lower().strip(':') in headings: continue
    sc.append({'text':text,'sentence_index':sent.index,'paragraph_index':sent.paragraph_index})
  dest=folder/f'claims_{v.lower()}.json';dest.write_text(json.dumps({'summary_claims':sc,'reference_claims':refs},ensure_ascii=False,indent=2)+'\n',encoding='utf8')
  a,b=load_claims(str(dest)); r=ReferenceMetricsEvaluator(ClaimMatcher(threshold=.5)).evaluate(a,b)
  tp=sum(x.matched for x in r.matches); lines=[f'Только диагностика; порог TF-IDF 0.5; единица: предложение; эталон выбран после просмотра ответов.',f'Утверждений: {len(a)}; эталонных предложений: {len(b)}; совпадений: {tp}',f'Precision: {r.precision:.2%}; Recall: {r.recall:.2%}; F1: {r.f1:.2%}','']
  for m in r.matches:lines.append(f'[{m.summary_claim.sentence_index}] {m.summary_claim.text}\nЭТАЛОН: {m.reference_claim.text if m.reference_claim else "не найден"}\nСХОДСТВО: {m.similarity:.2%}\n')
  (folder/'results'/f'reference_{v}.txt').write_text('\n'.join(lines),encoding='utf8')
  print(folder.name,v,'summary',len(a),'reference',len(b),'TP',tp,'P/R/F1',round(r.precision,4),round(r.recall,4),round(r.f1,4),flush=True)
