import sys,time,traceback
from pathlib import Path
from contextlib import redirect_stdout
from document_loader import load_document
from metrics.evaluator import DocumentEvaluator
from metrics.faithfulness import FaithfulnessEvaluator
from nli.transformer import TransformerNLIModel
from retrieval.search import FragmentSearch
from main import print_report

class CachedNLI:
 def __init__(self): self.model=TransformerNLIModel(); self.cache={}
 def predict(self,premise,hypothesis):
  key=(premise,hypothesis)
  if key not in self.cache: self.cache[key]=self.model.predict(premise,hypothesis)
  return self.cache[key]
model=CachedNLI()
for folder in sorted(Path('experiments').glob('lecture_*')):
 start=time.monotonic()
 try:
  files=list(folder.glob('*.docx')); assert len(files)==1,(folder,files)
  source=load_document(str(files[0])); search=FragmentSearch(context_window=1);search.fit(source)
  ev=DocumentEvaluator(faithfulness_evaluator=FaithfulnessEvaluator(search,model))
  for variant in ('M3a','M3b'):
   print(f'START {folder.name} {variant}',flush=True)
   summary=load_document(str(folder/'results'/f'input_{variant}.txt')); report=ev.evaluate(source,summary)
   dest=folder/'results'/f'automatic_{variant}.txt'
   with dest.open('w',encoding='utf8') as out:
    with redirect_stdout(out): print_report(report,source,summary)
   print(f'DONE {folder.name} {variant}: Faithfulness={report.faithfulness.score:.5f}, compression={report.compression_ratio:.5f} cache={len(model.cache)} seconds={time.monotonic()-start:.1f}',flush=True)
 except Exception:
  traceback.print_exc(); print('ERROR',folder,flush=True)
