from pathlib import Path
from menu import *
from shape import inputs
import sys
x = read(Path(sys.argv[1])/'screen')
print(x)
for sizes in [(50,75),(75,),(75,100),(33,75)]:
 for roles in ['HH','CC','UU','CU','UC','HU','UH']:
    t = Tree([671,451],apply(x,roles,alternatives=(sizes,sizes)))
    print(sizes,roles,t.nodes,round(t.state/2**30,2),round(t.estimate/2**30,2),t.raises)
