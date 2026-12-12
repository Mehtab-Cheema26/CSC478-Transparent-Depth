"""Check report source references and figure assets without claiming TeX compilation."""
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[1]
FOLDER=ROOT/'reports/final_report'


def verify():
    paths=[FOLDER/'main.tex',*sorted((FOLDER/'sections').glob('*.tex'))]
    if len(paths)!=8:
        raise ValueError('Expected main and seven report sections')
    content='\n'.join(p.read_text(encoding='utf-8') for p in paths)
    labels=re.findall(r'\\label\{([^}]+)\}',content)
    refs=re.findall(r'\\ref\{([^}]+)\}',content)
    if len(set(labels))!=len(labels) or not set(refs)<=set(labels):
        raise ValueError('Duplicate labels or unresolved source references')
    bibliography=(FOLDER/'refs.bib').read_text(encoding='utf-8')
    keys=set(re.findall(r'@\w+\{([^,]+),',bibliography))
    cites={key for group in re.findall(r'\\cite\{([^}]+)\}',content) for key in group.split(',')}
    if not cites<=keys:
        raise ValueError(f'Missing bibliography entries: {cites-keys}')
    for p in paths:
        text=p.read_text(encoding='utf-8')
        if text.count('{')!=text.count('}'):
            raise ValueError(f'Unbalanced braces: {p.name}')
        stack=[]
        for match in re.finditer(r'\\(begin|end)\{([^}]+)\}',text):
            if match[1]=='begin':stack.append(match[2])
            elif not stack or stack.pop()!=match[2]:raise ValueError(f'Unbalanced environment: {p.name}')
        if stack:raise ValueError(f'Unclosed environment: {p.name}')
    figures=re.findall(r'\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}',content)
    for name in figures:
        path=(FOLDER/name).resolve()
        if not path.is_relative_to(FOLDER.resolve()) or not path.is_file() or not path.read_bytes().startswith(b'%PDF-'):
            raise ValueError(f'Missing/invalid figure: {name}')
    for old in ('Depth Pro results are not included','Depth Pro comparison remains pending','20.66','16.379'):
        if old in content:raise ValueError(f'Obsolete report claim: {old}')
    print(f'PASS: seven sections, {len(figures)} included PDFs, citations and cross-references')
    print('Source checks only; compile with the original ieeeconf class/preamble and inspect the rebuilt PDF.')


if __name__=='__main__':verify()
