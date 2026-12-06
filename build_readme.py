from pathlib import Path
import sys,importlib.metadata as md
from common import OUT
base=Path('README_template.md').read_text();parts={'A':['A'],'B':['B'],'C':['C'],'D':['D_support','D_rag','D_briefs']}
for part,files in parts.items():
    base=base.replace(f'<!-- PART_{part} -->','\n\n'.join((OUT/f'report_{f}.md').read_text() for f in files))
base=base.replace('<!-- VERSIONS -->',f'Python {sys.version.split()[0]}; '+', '.join(f'{p} {md.version(p)}' for p in ['pandas','numpy','scikit-learn','joblib','pydantic','langchain-core','chromadb']))
Path('README.md').write_text(base,encoding='utf-8')
