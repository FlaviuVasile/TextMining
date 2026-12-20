from pathlib import Path
import nbformat,os,sys
from nbclient import NotebookClient
os.environ['PATH']=str(Path(sys.executable).parent)+os.pathsep+os.environ['PATH']
nb=nbformat.read('keyphrase_extraction.ipynb',4)
graph_source=nb.cells[11].source.replace("nx.spring_layout(sub,seed=seed,k=.8,iterations=150)","nx.circular_layout(sub)").replace("axis.margins(.18)","axis.margins(.16)\naxis.set_axis_off()").replace("font_size=9","font_size=10").replace("edge_color='#8494ab'","edge_color='#94a8b9'")
check=nbformat.v4.new_notebook()
check.cells=[nb.cells[i] for i in [1,3]]
check.cells.append(nbformat.v4.new_code_cell(nb.cells[5].source.split('for method,options in grid.items():')[0]+"""
best = json.loads((tables/'frozen.json').read_text())
outputs = {'TF-IDF':[{'pairs': json.loads((predictions/'test.jsonl').read_text().splitlines()[0])['predictions']['TF-IDF']}]}
"""))
check.cells.append(nbformat.v4.new_code_cell(graph_source.replace("finish(fig,'graph')","finish(fig,'graph_review')").replace("figures/(name+'.png')","cache/(name+'.png')")))
NotebookClient(check,timeout=240,kernel_name='python3').execute()
check.cells[-1].source=graph_source
nbformat.write(check,'cache/graph_check.ipynb')
