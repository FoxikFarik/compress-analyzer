from pathlib import Path
import json,re
from document_loader import load_document
from retrieval.search import FragmentSearch
for folder in sorted(Path('experiments').glob('lecture_*')):
 doc=load_document(str(next(folder.glob('*.docx')))); search=FragmentSearch(context_window=1);search.fit(doc)
 for variant in ('M3a','M3b'):
  report=(folder/'results'/f'automatic_{variant}.txt').read_text(encoding='utf8')
  scores=[float(x) for x in re.findall(r'^\s*Entailment:\s*([0-9.]+)%',report,flags=re.M)]
  summary=load_document(str(folder/'results'/f'input_{variant}.txt'))
  sentences=[s for p in summary.paragraphs for s in p.sentences]
  assert len(sentences)==len(scores),(folder,variant,len(sentences),len(scores))
  entries=[]
  for sent,score in zip(sentences,scores):
   frags=search.retrieve(sent.text,top_k=3)
   entries.append({'sentence_index':sent.index,'sentence':sent.text,'max_entailment_percent_rounded':score,'source_fragments':[{'text':f.text,'paragraph_index':f.paragraph_index,'start_sentence_index':f.start_sentence_index,'end_sentence_index':f.end_sentence_index,'tfidf_score':f.score} for f in frags]})
  (folder/'results'/f'nli_trace_{variant}.json').write_text(json.dumps({'note':'Контекст поиска восстановлен тем же алгоритмом; общий NLI-score округлён как в CLI. Отдельные оценки по фрагментам программа в текстовом отчёте не сохраняет.','items':entries},ensure_ascii=False,indent=2)+'\n',encoding='utf8')
  print(folder.name,variant,'предложений',len(entries))
