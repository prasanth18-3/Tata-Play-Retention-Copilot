from pathlib import Path
import pandas as pd
OUT=Path('outputs'); OUT.mkdir(exist_ok=True)

def table(df):
    """Render a frame as a Markdown table without optional dependencies."""
    df=df.reset_index(drop=True).fillna('')
    def cell(x):
        return (f'{x:.5f}' if isinstance(x,float) else str(x)).replace('|','\\|').replace('\n',' ')
    return '\n'.join(['| '+' | '.join(map(str,df.columns))+' |','| '+' | '.join(['---']*len(df.columns))+' |']+['| '+' | '.join(map(cell,row))+' |' for row in df.itertuples(index=False,name=None)])

def report(part, sections):
    """Save calculated Markdown for final README assembly."""
    (OUT/f'report_{part}.md').write_text('\n\n'.join(str(s) for s in sections),encoding='utf-8')
